"""Verify the notebook's model-process lifecycle without a GPU or Colab."""
import socket
import threading
import time

import pytest

from vlmserve import colab
from vlmserve.monitor.server import Hub


class FakeProcess:
    def __init__(self, command, **_kwargs):
        self.command, self.returncode = command, None
        self.stopped = threading.Event()

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0
        self.stopped.set()

    def wait(self, **_kwargs):
        return self.returncode


@pytest.fixture
def launcher(monkeypatch):
    colab._stop()
    processes = []

    def launch(*args, **kwargs):
        process = FakeProcess(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(colab.subprocess, 'Popen', launch)
    monkeypatch.setattr(colab, '_health', lambda port: {'ready': True, 'busy': False, 'idle_seconds': 0})
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    yield processes, port
    colab._stop()


def test_choices_replace_previous_process_and_stop_releases_it(launcher):
    processes, port = launcher
    for choice, expected in [('1', 'nf4'), ('2', 'stream21'), ('3', 'stream42')]:
        colab.start(choice, port=port, embed=False)
        assert expected in processes[-1].command
        assert all(p.poll() is not None for p in processes[:-1])
    colab.stop()
    assert all(p.poll() is not None for p in processes)
    assert colab._server is None


def test_idle_cleanup_waits_for_active_answer(launcher, monkeypatch):
    processes, port = launcher
    health = {'ready': True, 'busy': True, 'idle_seconds': 100}
    monkeypatch.setattr(colab, '_health', lambda port: health.copy())
    colab.start('1', port=port, idle_minutes=.001, embed=False)
    assert not processes[0].stopped.wait(.15), 'An active answer must be allowed to finish'
    health['busy'] = False
    assert processes[0].stopped.wait(1), 'An abandoned idle model must be stopped'
    assert colab._server is None


def test_old_watchdog_cannot_stop_new_configuration(launcher):
    processes, port = launcher
    colab.start('1', port=port, embed=False)
    colab.start('2', port=port, embed=False)
    colab._stop(expected=processes[0])
    assert processes[1].poll() is None


def test_invalid_choice_preserves_running_model(launcher):
    processes, port = launcher
    colab.start('1', port=port, embed=False)
    with pytest.raises(ValueError, match='Choose 1, 2, or 3'):
        colab.start('4', port=port, embed=False)
    assert processes[0].poll() is None


def test_dashboard_polling_does_not_extend_idle_time():
    hub = Hub()
    hub.last_request_activity = time.monotonic() - 600
    hub({'e': 'sample', 't': 1})
    hub.poll()
    assert hub.health()['idle_seconds'] >= 600
    hub({'e': 'loaded', 't': 2})
    assert hub.health()['idle_seconds'] < 1
    hub({'e': 'request', 't': 3})
    assert hub.health()['busy']
    hub({'e': 'request_end', 't': 4})
    assert not hub.health()['busy']
