"""Serving engines: load the model as a ServingConfig says, then answer requests (text, optionally a picture).

    Engine.create(config)   picks the engine for the configuration:
        PlacedEngine        16-bit; a placement policy keeps some decoder layers on the GPU and streams the rest
                            from CPU RAM (memory.StreamedLayer). --stream 0 = everything resident.
        QuantizedEngine     4- or 8-bit weights (bitsandbytes), everything on the GPU
        AccelerateEngine    baseline: Hugging Face Accelerate keeps every module in CPU RAM and copies it in whole
                            whenever it runs (no resident layers, the whole lookup table every step)

The policy (which layers stay, ServingConfig.streamed_layers) is separate from the mechanism (how a streamed layer
runs, memory.StreamedLayer), as in an operating system's virtual memory.
"""
import time
from abc import ABC, abstractmethod

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

from .config import ServingConfig
from .memory import CpuEmbedding, StreamedLayer, TransferStats, cast

GIB = 2 ** 30
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


class Engine(ABC):
    """A loaded model plus its processor; subclasses decide where the weights live."""

    def __init__(self, config: ServingConfig):
        self.config = config.validate()
        self.device = torch.device(config.device)
        self.stats = TransferStats()
        self.model = self.processor = None
        self.streamed: list[int] = []
        self.load_seconds = 0.0

    @staticmethod
    def create(config: ServingConfig) -> "Engine":
        if config.accelerate:
            return AccelerateEngine(config)
        return QuantizedEngine(config) if config.quantized else PlacedEngine(config)

    def load(self) -> "Engine":
        start = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(self.config.model)
        self.model = self._load().eval()
        self.load_seconds = time.perf_counter() - start
        return self

    @abstractmethod
    def _load(self):
        """Return the model with every part where this engine wants it."""

    # ---------------------------------------------------------------- the parts every engine shares
    @property
    def text_model(self):
        return self.model.model.language_model

    @property
    def lm_head(self):
        return self.model.lm_head

    @property
    def n_layers(self) -> int:
        return len(self.text_model.layers)

    def layout(self) -> dict:
        """Where the decoder layers are: for the monitor's layer strip and for reports."""
        per_layer = sum(m.nbytes for m in self.text_model.layers if isinstance(m, StreamedLayer))
        return {"layers": self.n_layers, "streamed": self.streamed, "streamed_gb": round(per_layer / 1e9, 2),
                "gpu_weights_gib": round(torch.cuda.memory_allocated(self.device) / GIB, 2),
                "load_s": round(self.load_seconds, 1), "config": self.config.describe(),
                "from_disk": self.config.from_disk}

    def _serve_inputs_on(self, model):
        """generate() sends inputs to model.device (its first parameter's device): make that the GPU."""
        device = self.device
        model.__class__ = type(model.__class__.__name__, (model.__class__,), {"device": property(lambda _: device)})
        return model

    @torch.inference_mode()
    def chat(self, prompt: str, image=None, max_new_tokens: int = 1024, thinking: bool = False, streamer=None):
        """Greedy answer to one user turn. Returns (prompt token count, generated token ids)."""
        content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": prompt}]
        inputs = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                                    return_dict=True, return_tensors="pt",
                                                    add_generation_prompt=True, enable_thinking=thinking)
        inputs = inputs.to(self.device)
        n = inputs["input_ids"].shape[-1]
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer)
        return n, out[0][n:]


class PlacedEngine(Engine):
    """16-bit weights placed by policy: resident layers on the GPU, streamed layers in (pinned) CPU RAM."""

    UNUSED_ON_CPU = ("model.audio_tower", "model.embed_audio")      # a text-and-picture workload never runs these

    def _load(self):
        # dtype="auto" keeps the checkpoint's own format, so the weights stay memory-mapped from the file (almost no
        # RAM); each part is converted to the serving precision only where it is placed
        model = AutoModelForMultimodalLM.from_pretrained(self.config.model, dtype="auto", device_map="cpu")
        dtype = DTYPES[self.config.precision]
        text = model.model.language_model
        self.streamed = self.config.streamed_layers(len(text.layers))
        keep = {id(t) for name in self.UNUSED_ON_CPU if self._has(model, name) for t in self._tensors(model.get_submodule(name))}
        keep |= {id(t) for i in self.streamed for t in self._tensors(text.layers[i])}
        if self.config.table_on_cpu:
            keep |= {id(t) for t in self._tensors(text.embed_tokens_per_layer)}
        for t in self._tensors(model):                       # policy: everything else lives on the GPU
            if id(t) not in keep:
                t.data = cast(t.data.to(self.device), dtype)
        for i in self.streamed:                              # mechanism: bring in -> compute -> evict
            text.layers[i] = StreamedLayer(text.layers[i], i, self.device, self.stats, self.config.pinned, dtype,
                                          self.config.from_disk)
        if self.config.table_on_cpu:
            text.embed_tokens_per_layer = CpuEmbedding(text.embed_tokens_per_layer, self.device, self.stats, dtype)
        return self._serve_inputs_on(model)

    @staticmethod
    def _tensors(module):
        return list(module.parameters()) + list(module.buffers())

    @staticmethod
    def _has(model, name):
        try:
            model.get_submodule(name)
            return True
        except AttributeError:
            return False


class QuantizedEngine(Engine):
    """Compressed weights (bitsandbytes NF4 / FP4 / INT8), the whole model on the GPU."""

    def _load(self):
        if self.config.precision == "int8":
            quant = BitsAndBytesConfig(load_in_8bit=True)
        else:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=self.config.precision,
                                       bnb_4bit_compute_dtype=torch.bfloat16)
        return AutoModelForMultimodalLM.from_pretrained(self.config.model, quantization_config=quant,
                                                        device_map={"": self.device})


class AccelerateEngine(Engine):
    """Baseline: Accelerate's offloading. Every module waits in CPU RAM and is copied in whole when it runs."""

    def _load(self):
        from accelerate.hooks import attach_align_device_hook
        model = AutoModelForMultimodalLM.from_pretrained(self.config.model, dtype=DTYPES[self.config.precision],
                                                         device_map="cpu")
        attach_align_device_hook(model, execution_device=self.device, offload=True, weights_map=model.state_dict(),
                                 skip_keys=model._skip_keys_device_placement)
        return self._serve_inputs_on(model)
