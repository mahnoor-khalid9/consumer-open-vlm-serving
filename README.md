# Consumer Open VLM Serving

**Run it in your browser:** click the button below to open the notebook in Google
Colab. It installs the package on a free cloud GPU, lets you pick one of five memory
configurations (4-bit on the GPU, 16-bit on the GPU, 21 or 42 layers streamed from
CPU RAM, or 42 layers streamed from disk), and opens the live dashboard. You need
only a Google account; no Hugging Face login is required.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mahnoor-khalid9/consumer-open-vlm-serving/blob/main/notebooks/colab.ipynb)

Serve Gemma 4 E4B locally and observe how weight placement changes GPU memory,
token latency, PCIe transfers, and device energy. The dashboard accepts text and
an optional image, displays generated tokens, and shows decoder layers being
transferred from CPU RAM to GPU memory.

This is the standalone ECE 565 serving demonstration. It does not require ROS 2,
Isaac Sim, or the robot controller. The current placement implementation targets
Gemma's model structure; an arbitrary model ID is not guaranteed to work.

## Try the dashboard without a GPU

Python 3.10 or newer is sufficient to replay the included recordings. No model
download, PyTorch installation, account token, or GPU is needed for replay.

```bash
git clone https://github.com/mahnoor-khalid9/consumer-open-vlm-serving.git
cd consumer-open-vlm-serving
PYTHONPATH=src python -m vlmserve replay recordings/stream42.jsonl --speed 4 --port 8566
```

Open <http://127.0.0.1:8566/>. Stop the process with Ctrl+C and change the file to
`recordings/stream21.jsonl` or `recordings/nf4.jsonl` to inspect another configuration.
Replay displays saved measurements and answers; it performs no new inference.

## Run live inference

Use a machine with a supported NVIDIA GPU and working CUDA drivers. Install the
appropriate PyTorch build for that machine before installing this project. Model
access and download requirements are determined by the model provider.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The ECE 565 full-streaming dashboard was launched with this command, using the
project's prepared Python environment:

```bash
PYTHONPATH=src python -m vlmserve serve \
  --preset stream42 --port 8566 \
  --record recordings/new-stream42.jsonl --max-new-tokens 96 \
  --prompt "Explain in three sentences how an operating system uses virtual memory."
```

Open the local dashboard to submit more prompts or an image. For a cached model,
`HF_HUB_OFFLINE=1` prevents model-hub network requests. Omit that setting when the
checkpoint must first be downloaded.

Compare the other presets in separate runs:

```bash
PYTHONPATH=src python -m vlmserve serve --preset stream21 --port 8566
PYTHONPATH=src python -m vlmserve serve --preset nf4 --port 8566
```

Run one server at a time when comparing configurations. A fresh record filename
is recommended: `--record` appends events if the file already exists.

| Preset | Weight representation and placement |
| --- | --- |
| `resident` | Sixteen-bit bfloat16 decoder on GPU; per-layer lookup table on CPU |
| `stream21` | Last 21 decoder layers streamed from pinned CPU memory |
| `stream42` | All 42 decoder layers streamed from pinned CPU memory |
| `nf4` | Eligible weights quantized to four-bit NormalFloat; model resident on GPU |
| `accelerate` | General CPU offloading through Hugging Face Accelerate |

Pinned memory is host RAM kept resident for Direct Memory Access (DMA) transfers.
Layers cross Peripheral Component Interconnect Express (PCIe), execute on the GPU,
and release their device copies. This implementation synchronizes transfers and
computation; it does not overlap them. The attention cache remains on the GPU.

Full streaming can require approximately 21 GiB of host process memory for the
default checkpoint. Quantization does not shrink every model component to four
bits: the standalone `nf4` preset retains large lookup tables on the GPU. Device
memory also depends on input length, images, output length, and loading peaks.

## Saved example runs

The included recordings contain two text requests per preset from the same laptop
GPU, an NVIDIA RTX 4000 Ada Generation Laptop GPU. They are examples, not a balanced
benchmark study. They should not be confused with the robot's older four-bit setup,
which kept its lookup table on CPU.

| Recording | Streamed layers | First request decoding rate | First request peak tensor memory |
| --- | ---: | ---: | ---: |
| `stream42.jsonl` | 42 | 1.120 tokens/s | 1.84 GiB |
| `stream21.jsonl` | 21 | 1.926 tokens/s | 5.56 GiB |
| `nf4.jsonl` | 0 | 13.505 tokens/s | 8.88 GiB |

Each result is stored in a `request_end` event. Device energy and utilization
counters cover the whole GPU. Counted layer bytes are not a measurement of all
PCIe traffic. Generation stops at the output-token limit or an end token.

## Other commands

```bash
PYTHONPATH=src python -m vlmserve generate --precision nf4 \
  --image /path/to/image.png --max-new-tokens 48 "Describe the image."
PYTHONPATH=src python -m vlmserve bench --preset stream21 \
  --batches 1 2 4 8 --out results/batch
PYTHONPATH=src python -m vlmserve hardware
PYTHONPATH=src python -m vlmserve --help
```

The configuration also exposes FP16, FP4, and INT8. Their availability in the CLI
does not establish that they have been evaluated on every GPU. The optional
language-accuracy command uses `pip install -e '.[accuracy]'`.

## Development and GitHub checks

```bash
python -m pip install pytest
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest -q
```

GitHub Actions runs configuration tests, validates all three recording replays
through the real HTTP/event-stream interface, and checks the installed package.
These checks require no GPU and do not establish live inference performance.

The [Colab notebook](https://colab.research.google.com/github/mahnoor-khalid9/consumer-open-vlm-serving/blob/main/notebooks/colab.ipynb)
shows the GPU check and repository clone/install in separate cells (no Hugging
Face login is needed). A visible list maps **1 to 5** to the full serving commands:
four-bit, 16-bit all on the GPU, 21 and 42 layers streamed from CPU RAM, and 42
layers streamed from disk (`--from-disk`). The selected command is
printed before execution. After the dashboard, an explicit cleanup cell calls
`server.terminate()` and `server.wait()`, then shows `nvidia-smi` to inspect GPU
usage. Run cleanup before switching configurations or leaving the notebook;
closing the browser tab alone does not stop the Colab kernel.
Both 16-bit streaming modes need sufficient host RAM to load the whole checkpoint
before placement; steady-state RAM is not the peak loading requirement.

The model publishes each generated token individually. Local dashboards use
Server-Sent Events (SSE). In Colab, the iframe selects `/?transport=poll`: each
update request completes as soon as an event is available, avoiding buffering
of a continuously open response by a proxy. There is no word/sentence buffer or
artificial typing delay. Network and browser latency still affect display time.
Available GPU and RAM depend on the runtime; live Colab inference is not part of
the CPU test coverage.

## Source organization

- `config.py`: presets, precision flags, and layer-selection policy.
- `memory.py`: streamed-layer mechanism, CPU lookup, and transfer counters.
- `engines.py`: model loading and resident, streamed, or quantized placement.
- `service.py`: serialized requests, token streaming, and request measurements.
- `telemetry.py`: GPU-driver and process-memory measurements.
- `monitor/`: local HTTP dashboard and recording replay.
- `bench/`: throughput, hardware, and language-accuracy experiments.

The local server is intended for a trusted workstation. It is not a multi-user
authenticated inference service.

## Reference

Sheng, Ying, et al. [FlexGen: High-Throughput Generative Inference of Large Language
Models with a Single GPU](https://proceedings.mlr.press/v202/sheng23a.html), ICML 2023.
This project adapts selected mechanisms and does not implement the complete
FlexGen placement optimizer, disk tier, or multi-batch cache schedule.
