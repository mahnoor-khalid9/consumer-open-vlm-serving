"""Throughput benchmark following FlexGen's procedure (Sheng et al., ICML 2023, Section 6).

    every prompt has the same length (default 512 tokens) and every request generates exactly gen_len tokens
    generation throughput = batch x generated tokens / (prompt processing + generation time)
    the batch is doubled until the GPU runs out of memory

The generation loop is written out (greedy, one pass through all decoder layers per step for the whole batch), so
each streamed layer is copied once per step and shared by every sequence of the batch: larger batches amortize the
copy, which is FlexGen's key observation.
"""
import csv
import time
from pathlib import Path

import torch

from ..engines import GIB, Engine

PROMPT_TEXT = ("An operating system manages memory as a hierarchy: small fast memory close to the processor, "
               "and large slow memory further away. Data that is needed now is brought into fast memory, and "
               "data that is not needed is moved out to make room. ")
FIELDS = ["config", "batch", "repeat", "prompt_len", "gen_len", "status", "seconds", "throughput_tok_s",
          "prefill_seconds", "decode_tok_s", "gpu_weights_gib", "gpu_peak_gib", "gb_copied", "mb_copied_per_token",
          "copy_share", "copy_gb_s", "energy_j", "j_per_token", "output"]


class ThroughputBenchmark:
    def __init__(self, engine: Engine, telemetry=None, prompt_len: int = 512, trace: bool = False):
        self.engine, self.telemetry, self.prompt_len = engine, telemetry, prompt_len
        tokenizer = engine.processor.tokenizer
        text_ids = tokenizer(PROMPT_TEXT * 60, add_special_tokens=False, return_tensors="pt").input_ids
        bos = torch.tensor([[tokenizer.bos_token_id]])                      # Gemma expects BOS first
        self.prompt_ids = torch.cat([bos, text_ids], dim=1)[:, :prompt_len].to(engine.device)
        if trace:
            engine.stats.observer = lambda index, read_s, copy_s, compute_s, allocated, step, nbytes: print(
                f"  step {step:2d}  layer {index:2d}  disk -> CPU {1000 * read_s:6.1f} ms  CPU -> GPU {1000 * copy_s:6.1f} ms  "
                f"compute {1000 * compute_s:6.1f} ms  -> evict   GPU {allocated / GIB:5.2f} GiB")

    @torch.inference_mode()
    def generate(self, prompts, gen_len: int):
        """Greedy decoding. Step 0 reads the whole prompt (prefill); later steps add one token per sequence."""
        engine, cache, ids, out_ids = self.engine, None, prompts, []
        start = time.perf_counter()
        prefill_seconds = 0.0
        for step in range(gen_len):
            engine.stats.step = step
            out = engine.text_model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values                                      # the KV cache stays on the GPU
            ids = engine.lm_head(out.last_hidden_state[:, -1]).argmax(dim=-1, keepdim=True)
            out_ids.append(ids)
            if step == 0:
                torch.cuda.synchronize(engine.device)
                prefill_seconds = time.perf_counter() - start
        return torch.cat(out_ids, dim=1), prefill_seconds

    def run(self, batch: int, gen_len: int) -> dict:
        engine = self.engine
        prompts = self.prompt_ids.repeat(batch, 1)
        engine.stats.reset()
        torch.cuda.reset_peak_memory_stats(engine.device)
        torch.cuda.synchronize(engine.device)
        energy0 = self.telemetry.energy_j() if self.telemetry else None
        start = time.perf_counter()
        tokens, prefill = self.generate(prompts, gen_len)
        torch.cuda.synchronize(engine.device)
        seconds = time.perf_counter() - start
        energy = (self.telemetry.energy_j() - energy0) if energy0 is not None else None
        generated, stats = batch * gen_len, engine.stats
        row = {"status": "ok", "seconds": round(seconds, 3), "throughput_tok_s": round(generated / seconds, 3),
               "prefill_seconds": round(prefill, 3),
               "decode_tok_s": round(batch * (gen_len - 1) / (seconds - prefill), 3) if gen_len > 1 else "",
               "gpu_peak_gib": round(torch.cuda.max_memory_allocated(engine.device) / GIB, 3),
               "energy_j": round(energy, 1) if energy is not None else "",
               "j_per_token": round(energy / generated, 3) if energy is not None else "",
               "output": engine.processor.tokenizer.decode(tokens[0], skip_special_tokens=True).replace("\n", " ")}
        if stats.copy_seconds:
            row.update({"gb_copied": round(stats.bytes_copied / 1e9, 3),
                        "mb_copied_per_token": round(stats.bytes_copied / 1e6 / generated, 2),
                        "copy_share": round(stats.copy_seconds / seconds, 3),
                        "copy_gb_s": round(stats.bytes_copied / 1e9 / stats.copy_seconds, 2)})
        return row

    def sweep(self, batches, gen_lens, repeats: int, out: Path):
        """Every (gen_len, batch, repeat); stops a gen_len at the first out-of-memory batch. Appends to results.csv."""
        out.mkdir(parents=True, exist_ok=True)
        path = out / "results.csv"
        new = not path.exists()
        weights = round(torch.cuda.memory_allocated(self.engine.device) / GIB, 3)
        self.run(1, 2)                                                      # warm-up (CUDA start-up costs)
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            for gen_len in gen_lens:
                for batch in batches:
                    for repeat in range(1, repeats + 1):
                        try:
                            row = self.run(batch, gen_len)
                        except torch.OutOfMemoryError:
                            row = {"status": "oom"}
                            torch.cuda.empty_cache()
                        writer.writerow({"config": self.engine.config.describe(), "batch": batch, "repeat": repeat,
                                         "prompt_len": self.prompt_len, "gen_len": gen_len,
                                         "gpu_weights_gib": weights, **row})
                        f.flush()
                        if row["status"] == "oom":
                            print(f"gen {gen_len:3d}  batch {batch:4d}: out of GPU memory, the batch limit")
                            break
                        print(f"gen {gen_len:3d}  batch {batch:4d}  r{repeat}: {row['throughput_tok_s']:8.2f} tok/s"
                              f"  {row['seconds']:7.1f} s  GPU peak {row['gpu_peak_gib']:5.2f} GiB"
                              + (f"  {row['mb_copied_per_token']:8.1f} MB copied/token, {100 * row['copy_share']:3.0f}%"
                                 f" of the time copying at {row['copy_gb_s']} GB/s" if "copy_share" in row else "")
                              + (f"  {row['j_per_token']} J/token" if row["j_per_token"] != "" else ""), flush=True)
                    else:
                        continue
                    break
        return path
