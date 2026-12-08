"""vlmserve: serve and measure an open vision-language model on one consumer GPU.

    vlmserve serve    --preset stream42                   # the monitor page with a prompt box
    vlmserve generate --precision nf4 "Explain paging."   # one answer in the terminal, with its measurements
    vlmserve bench    --preset stream21 --batches 1 2 4 8 # FlexGen-style throughput sweep
    vlmserve accuracy --precision nf4 --limit 100         # LAMBADA + WikiText-2
    vlmserve hardware                                     # the machine and its CPU RAM -> GPU copy speeds
    vlmserve replay   recordings/stream42.jsonl --speed 4 # play a recorded session (no GPU needed)

Every command that loads the model takes the same serving flags (--preset, --precision, --stream, --table,
--pageable, --accelerate, --model, --device); see `vlmserve serve --help`.
"""
import argparse
import sys
import threading
from pathlib import Path

from .config import ServingConfig


def _load(args):
    """The engine for the parsed flags, loaded; prints where the weights went."""
    import torch
    from .engines import Engine
    config = ServingConfig.from_args(args)
    print(f"[vlmserve] loading {config.model}: {config.describe()}", flush=True)
    try:
        engine = Engine.create(config).load()
    except torch.OutOfMemoryError:
        used = torch.cuda.memory_allocated() / 2 ** 30
        sys.exit(f"[vlmserve] out of GPU memory while loading, after {used:.2f} GiB were placed: "
                 "stream more layers (--stream), keep the table on the CPU (--table cpu) or use --precision nf4")
    layout = engine.layout()
    print(f"[vlmserve] loaded in {layout['load_s']} s: {layout['gpu_weights_gib']} GiB on the GPU, "
          f"{len(layout['streamed'])} of {layout['layers']} decoder layers streamed "
          f"({layout['streamed_gb']} GB per pass)", flush=True)
    return engine


def serve(args):
    from .events import EventBus, JsonlRecorder
    from .monitor.server import Hub, MonitorServer
    from .service import Service
    from .telemetry import GpuTelemetry, Sampler

    bus, hub, telemetry = EventBus(), Hub(), GpuTelemetry()
    bus.subscribe(hub)
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        bus.subscribe(JsonlRecorder(args.record))
    Sampler(telemetry, bus.publish).start()
    engine = _load(args)
    bus.publish("loaded", gpu_name=telemetry.name, **engine.layout())
    service = Service(engine, bus, telemetry, args.max_new_tokens)

    def ask(prompt, image, max_new_tokens, thinking):
        import torch
        try:
            result = service.answer(prompt, image, max_new_tokens, thinking)
            print(f"[vlmserve] request {result['id']}: {result['tokens']} tokens in {result['seconds']} s, "
                  f"{result['decode_tok_s']} tok/s, {result['energy_j']} J", flush=True)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            bus.publish("error", message="out of GPU memory for this request: shorter prompt, fewer tokens or more streaming")
        except Exception as error:                                  # shown in the page; the server keeps running
            bus.publish("error", message=f"{type(error).__name__}: {error}")

    for prompt in args.prompt:                                      # optional prompts to run at start (recordings)
        threading.Thread(target=ask, args=(prompt, None, args.max_new_tokens, args.thinking), daemon=True).start()
    MonitorServer(hub, ask, args.host, args.port).serve_forever()


def generate(args):
    from .events import EventBus
    from .service import Service
    from .telemetry import GpuTelemetry

    bus = EventBus()
    bus.subscribe(lambda e: print(e["text"], end="", flush=True) if e["e"] == "tok" else None)
    image = None
    if args.image:
        from PIL import Image
        image = Image.open(args.image).convert("RGB")
    result = Service(_load(args), bus, GpuTelemetry(), args.max_new_tokens).answer(args.text, image, thinking=args.thinking)
    print("\n")
    for key, value in result.items():
        if key != "text":
            print(f"  {key:14s} {value}")


def bench(args):
    from .bench.throughput import ThroughputBenchmark
    from .telemetry import GpuTelemetry
    path = ThroughputBenchmark(_load(args), GpuTelemetry(), args.prompt_len, args.trace).sweep(
        args.batches, args.gen_len, args.repeats, args.out)
    print(f"[vlmserve] results in {path}")


def accuracy(args):
    from .bench.accuracy import AccuracyBenchmark
    print(f"[vlmserve] results in {AccuracyBenchmark(_load(args)).run(args.out, args.limit, args.window)}")


def hardware(_args):
    from .bench.hardware import HardwareProbe
    print(HardwareProbe().report())


def replay(args):
    from .events import read_recording
    from .monitor.server import Hub, MonitorServer, Replayer
    hub = Hub()
    Replayer(hub, read_recording(args.recording), args.speed).start()
    MonitorServer(hub, None, args.host, args.port).serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vlmserve", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, func, help_text, model=True):
        p = commands.add_parser(name, help=help_text, description=help_text)
        if model:
            ServingConfig.add_arguments(p)
        p.set_defaults(func=func)
        return p

    def web(p):
        p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach the page from another machine")
        p.add_argument("--port", type=int, default=8565)

    p = command("serve", serve, "the monitor page with a prompt box, served on http://HOST:PORT/")
    web(p)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--thinking", action="store_true", help="reasoning on for --prompt requests")
    p.add_argument("--record", type=Path, help="also write every event to this .jsonl file (for replay)")
    p.add_argument("--prompt", action="append", default=[], help="a request to run right after loading (repeatable)")

    p = command("generate", generate, "answer one prompt in the terminal and print its measurements")
    p.add_argument("text")
    p.add_argument("--image", type=Path)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--thinking", action="store_true")

    p = command("bench", bench, "FlexGen-style throughput sweep over batch sizes and output lengths")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--gen-len", type=int, nargs="+", default=[32])
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--trace", action="store_true", help="print every streamed layer's copy and compute time")
    p.add_argument("--out", type=Path, default=Path("results"))

    p = command("accuracy", accuracy, "LAMBADA accuracy and WikiText-2 perplexity")
    p.add_argument("--limit", type=int, help="first N LAMBADA passages and N x 1000 WikiText characters")
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--out", type=Path, default=Path("results"))

    command("hardware", hardware, "the machine and its CPU RAM -> GPU copy speeds", model=False)

    p = command("replay", replay, "play a recorded session in the monitor (no GPU or model needed)", model=False)
    p.add_argument("recording", type=Path)
    p.add_argument("--speed", type=float, default=1.0)
    web(p)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
