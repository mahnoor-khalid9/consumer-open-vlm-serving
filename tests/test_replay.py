"""Exercise recordings through the shipped HTTP dashboard without GPU packages."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

from vlmserve.events import read_recording
from vlmserve.monitor.server import Hub

ROOT = Path(__file__).resolve().parents[1]


def test_late_subscriber_receives_completed_request_once():
    hub = Hub()
    hub({'e': 'request', 't': 1, 'id': 1, 'prompt': 'Hello'})
    hub({'e': 'tok', 't': 2, 'text': 'Hi', 'n': 1})
    hub({'e': 'request_end', 't': 3, 'id': 1, 'tokens': 1})
    client = hub.subscribe()
    events = []
    while not client.empty():
        events.append(client.get_nowait())
    hub.unsubscribe(client)
    assert [e['e'] for e in events] == ['request', 'tok', 'request_end']


@pytest.mark.parametrize('preset', ['stream42', 'stream21', 'nf4'])
def test_recorded_dashboard_http_and_event_stream(preset):
    recording = ROOT / 'recordings' / f'{preset}.jsonl'
    events = read_recording(recording)
    expected = [e for e in events if e['e'] == 'request_end']
    assert len(expected) == 2
    assert all(e['tokens'] > 0 and e['decode_tok_s'] > 0 for e in expected)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = os.environ.copy()
    # Prefer the installed package in CI; source fallback is for local development.
    if os.environ.get('PYTHONPATH'):
        env['PYTHONPATH'] = str(ROOT / 'src')
    process = subprocess.Popen(
        [sys.executable, '-u', '-m', 'vlmserve', 'replay', str(recording),
         '--speed', '10000', '--port', str(port)],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    base = f'http://127.0.0.1:{port}'
    try:
        deadline = time.monotonic() + 10
        while True:
            if process.poll() is not None:
                out, err = process.communicate()
                pytest.fail(f'Replay exited early: {out!r} {err!r}')
            try:
                with urlopen(base, timeout=1) as response:
                    assert response.status == 200
                    assert b'EventSource' in response.read()
                break
            except (URLError, ConnectionError):
                if time.monotonic() > deadline:
                    pytest.fail('Replay HTTP server did not become ready')
                time.sleep(.02)
        completed = {}
        with urlopen(base + '/events', timeout=5) as response:
            assert response.headers['Content-Type'] == 'text/event-stream'
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                event = json.loads(line[6:])
                if event['e'] == 'request_end':
                    completed[event['id']] = event
                    if len(completed) == len(expected):
                        break
        assert completed == {e['id']: e for e in expected}
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + '/ask', data=b'{"prompt":"Hello"}',
                            headers={'Content-Type': 'application/json'}), timeout=2)
        assert error.value.code == 404
    finally:
        process.terminate()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=5)
