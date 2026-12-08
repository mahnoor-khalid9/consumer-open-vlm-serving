"""Serve one request at a time and measure it: tokens as they are made, layer copies, time and GPU energy.

Requests are served one after another (a lock): the GPU runs one generation at a time, and a request's energy and
PCIe traffic are only attributable to it when nothing else runs.
"""
import threading
import time

import torch
from transformers.generation.streamers import BaseStreamer

from .engines import Engine
from .events import EventBus
from .telemetry import EnergyMeter, GpuTelemetry

MIB = 2 ** 20


class TokenStreamer(BaseStreamer):
    """generate() hands it the prompt first, then each new token; it publishes every token and times them."""

    def __init__(self, bus: EventBus, tokenizer, stats):
        self.bus, self.tokenizer, self.stats = bus, tokenizer, stats
        self.prompt_seen, self.count, self.first_at, self.last_at = False, 0, None, None

    def put(self, value):
        ids = value.reshape(-1).tolist()
        if not self.prompt_seen:
            self.prompt_seen = True
            self.bus.publish("prompt_tokens", n=len(ids))
            return
        now = time.perf_counter()
        self.first_at = self.first_at or now
        self.last_at = now
        for token in ids:
            self.count += 1
            self.bus.publish("tok", text=self.tokenizer.decode([token], skip_special_tokens=False), n=self.count)
        self.stats.step = self.count          # the layer events that follow belong to the next token's pass

    def end(self):
        pass


class Service:
    def __init__(self, engine: Engine, bus: EventBus, telemetry: GpuTelemetry, max_new_tokens: int = 1024):
        self.engine, self.bus, self.telemetry, self.max_new_tokens = engine, bus, telemetry, max_new_tokens
        self.lock, self.requests = threading.Lock(), 0
        engine.stats.observer = self._on_layer

    def _on_layer(self, index, read_s, copy_s, compute_s, allocated, step, nbytes):
        self.bus.publish("layer", i=index, read_ms=round(1000 * read_s, 2), copy_ms=round(1000 * copy_s, 2),
                         compute_ms=round(1000 * compute_s, 2), alloc_mib=round(allocated / MIB), step=step,
                         mb=round(nbytes / 1e6, 1))

    def answer(self, prompt: str, image=None, max_new_tokens: int | None = None, thinking: bool = False) -> dict:
        with self.lock:
            self.requests += 1
            rid, engine = self.requests, self.engine
            self.bus.publish("request", id=rid, prompt=prompt[:2000], image=image is not None, thinking=thinking)
            streamer = TokenStreamer(self.bus, engine.processor.tokenizer, engine.stats)
            engine.stats.reset()
            engine.stats.step = 0
            torch.cuda.reset_peak_memory_stats(engine.device)
            with EnergyMeter(self.telemetry) as meter:
                start = time.perf_counter()
                n_prompt, ids = engine.chat(prompt, image, max_new_tokens or self.max_new_tokens, thinking, streamer)
                torch.cuda.synchronize(engine.device)
            tokens = len(ids)
            decode_s = (streamer.last_at - streamer.first_at) if tokens > 1 else 0.0
            result = {"id": rid, "prompt_tokens": n_prompt, "tokens": tokens, "seconds": round(meter.seconds, 3),
                      "ttft_s": round(streamer.first_at - start, 3) if streamer.first_at else None,
                      "decode_tok_s": round((tokens - 1) / decode_s, 3) if decode_s else None,
                      "peak_gib": round(torch.cuda.max_memory_allocated(engine.device) / 2 ** 30, 2),
                      "energy_j": None if meter.joules is None else round(meter.joules, 1),
                      "j_per_token": round(meter.joules / tokens, 2) if meter.joules and tokens else None,
                      **engine.stats.as_dict(),
                      "text": engine.processor.decode(ids, skip_special_tokens=True)}
            self.bus.publish("request_end", **result)
            return result
