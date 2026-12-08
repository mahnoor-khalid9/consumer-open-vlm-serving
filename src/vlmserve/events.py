"""Events from the serving process to the monitor and to a recording, as one JSON object per event.

Kinds (field "e"):
    loaded         configuration and layer layout, once after loading
    sample         telemetry once a second (telemetry.GpuTelemetry.sample)
    request        a user turn arrives: id, prompt, whether it has a picture, thinking on/off
    prompt_tokens  how many tokens the prompt became (text + picture)
    tok            one generated token: its text and count
    layer          one streamed layer ran: index, copy ms, compute ms, GPU memory allocated, generation step
    request_end    the request's measurements (time to first token, tokens/s, GB copied, energy, ...)

No torch import here: the monitor can replay a recording on a machine without a GPU.
"""
import json
import threading
import time


class EventBus:
    """Publish/subscribe inside one process. Subscribers are callables taking one event dict."""

    def __init__(self):
        self.subscribers, self.lock = [], threading.Lock()

    def subscribe(self, subscriber):
        self.subscribers.append(subscriber)
        return subscriber

    def publish(self, kind: str, **fields):
        event = {"t": round(time.time(), 3), "e": kind, **fields}
        with self.lock:
            for subscriber in self.subscribers:
                subscriber(event)


class JsonlRecorder:
    """Appends every event to a file; `vlmserve replay <file>` plays it back."""

    def __init__(self, path):
        self.file = open(path, "a", buffering=1, encoding="utf-8")

    def __call__(self, event: dict):
        self.file.write(json.dumps(event, ensure_ascii=False) + "\n")


def read_recording(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
