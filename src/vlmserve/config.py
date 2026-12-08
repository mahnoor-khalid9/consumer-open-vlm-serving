"""One serving configuration: which precision, which layers stay on the GPU, which are streamed from CPU RAM.

Every field can be set from the command line (ServingConfig.add_arguments) or from Python. A preset is only a
starting point; any flag given after it overrides the preset's value:

    vlmserve chat --preset stream42                       # 16-bit, all 42 decoder layers streamed
    vlmserve chat --precision bf16 --stream 30            # 12 layers resident, the last 30 streamed
    vlmserve chat --precision bf16 --stream 10-19,30-41   # exactly these layers streamed
    vlmserve chat --precision nf4                         # 4-bit weights, everything on the GPU
    vlmserve chat --preset stream21 --pageable            # stream from ordinary RAM (no page locking)
"""
import argparse
from dataclasses import asdict, dataclass, fields

QUANTIZED = ("nf4", "fp4", "int8")
PRECISIONS = ("bf16", "fp16") + QUANTIZED


@dataclass
class ServingConfig:
    model: str = "google/gemma-4-E4B-it"
    precision: str = "bf16"           # bf16 | fp16 | nf4 | fp4 | int8
    stream: str = "0"                 # decoder layers streamed from CPU RAM: "21" = the last 21, "0-9,30-41" = these
    table_on_cpu: bool | None = None  # per-layer embedding table (lookup only, 5.6 GB) in CPU RAM; default: 16-bit yes
    pinned: bool = True               # page-locked host memory for streamed layers (DMA straight from RAM)
    from_disk: bool = False           # streamed layers read from the memory-mapped checkpoint (model > CPU RAM)
    accelerate: bool = False          # baseline: Hugging Face Accelerate CPU offloading of every module
    device: str = "cuda:0"

    PRESETS = {
        "resident":   dict(precision="bf16", stream="0"),
        "stream21":   dict(precision="bf16", stream="21"),
        "stream42":   dict(precision="bf16", stream="42"),
        "nf4":        dict(precision="nf4", stream="0"),
        "accelerate": dict(precision="bf16", accelerate=True),
    }

    @property
    def quantized(self) -> bool:
        return self.precision in QUANTIZED

    def streamed_layers(self, n_layers: int) -> list[int]:
        """The decoder-layer indices that live in CPU RAM and are copied in each time they run."""
        spec = self.stream.strip()
        if spec.isdigit():
            k = int(spec)
            if not 0 <= k <= n_layers:
                raise ValueError(f"--stream {k}: the model has {n_layers} decoder layers")
            return list(range(n_layers - k, n_layers))
        chosen = set()
        for part in spec.split(","):
            lo, _, hi = part.partition("-")
            chosen.update(range(int(lo), int(hi or lo) + 1))
        if not chosen <= set(range(n_layers)):
            raise ValueError(f"--stream {spec}: layer indices must be 0..{n_layers - 1}")
        return sorted(chosen)

    def validate(self):
        if self.table_on_cpu is None:
            self.table_on_cpu = not self.quantized
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if self.quantized and (self.stream not in ("0", "") or self.table_on_cpu or self.accelerate):
            # bitsandbytes keeps its packed weights on the GPU; streaming them is not implemented here
            raise ValueError("4/8-bit weights are served fully on the GPU: use --stream 0 --table gpu")
        if self.from_disk and (self.quantized or self.accelerate):
            raise ValueError("--from-disk streams 16-bit layers: use --precision bf16 or fp16 without --accelerate")
        if self.accelerate and self.stream not in ("0", ""):
            raise ValueError("--accelerate offloads every module itself; do not combine it with --stream")
        return self

    def describe(self) -> str:
        if self.accelerate:
            return f"{self.precision}, Accelerate offloading (baseline)"
        if self.quantized:
            return f"{self.precision}, all layers on the GPU"
        where = "CPU RAM" if self.table_on_cpu else "GPU"
        memory = "from disk via the page cache" if self.from_disk else "pinned" if self.pinned else "pageable"
        return f"{self.precision}, layers streamed: {self.stream} ({memory}), per-layer table in {where}"

    def to_dict(self) -> dict:
        return asdict(self)

    # ---------------------------------------------------------------- command line
    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser):
        g = parser.add_argument_group("serving configuration")
        g.add_argument("--preset", choices=cls.PRESETS, help="start from a named configuration")
        g.add_argument("--model", help=f"Hugging Face model id (default {cls.model})")
        g.add_argument("--precision", choices=PRECISIONS)
        g.add_argument("--stream", help='layers streamed from CPU RAM: "21" (the last 21) or "0-9,30-41"')
        g.add_argument("--table", choices=["cpu", "gpu"], help="where the per-layer embedding table lives")
        g.add_argument("--pageable", action="store_true", help="stream from ordinary (pageable) RAM, not pinned")
        g.add_argument("--from-disk", action="store_true",
                       help="stream layers from the checkpoint file through the OS page cache (model larger than RAM)")
        g.add_argument("--accelerate", action="store_true", help="Hugging Face Accelerate offloading baseline")
        g.add_argument("--device", help="CUDA device (default cuda:0)")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ServingConfig":
        values = dict(cls.PRESETS.get(args.preset, {}))
        for f in fields(cls):
            given = getattr(args, f.name, None)
            if given not in (None, False):
                values[f.name] = given
        if args.table:
            values["table_on_cpu"] = args.table == "cpu"
        if args.pageable:
            values["pinned"] = False
        return cls(**values).validate()
