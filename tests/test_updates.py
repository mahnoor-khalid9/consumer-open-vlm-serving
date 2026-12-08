"""Incremental updates must reach the client before an answer is complete."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import time

import pytest

from vlmserve.monitor.server import Hub


def test_poll_wakes_for_one_token_and_does_not_repeat_it():
    hub = Hub()
    initial = hub.poll()
    ready, received = threading.Event(), []

    def wait():
        ready.set()
        received.append(hub.poll(initial['cursor'], timeout=5))

    reader = threading.Thread(target=wait)
    reader.start()
    assert ready.wait(1)
    token = {'e': 'tok', 't': 1, 'text': 'Hello', 'n': 1}
    hub(token)
    reader.join(timeout=1)
    assert not reader.is_alive(), 'A single token must wake the waiting reader'
    assert received[0]['events'] == [token]
    assert hub.poll(received[0]['cursor'], timeout=0)['events'] == []


def test_poll_recovers_from_a_cursor_that_fell_out_of_history():
    hub = Hub()
    hub({'e': 'request', 't': 0, 'id': 1})
    cursor = hub.poll()['cursor']
    for i in range(hub.pending.maxlen + 1):
        hub({'e': 'sample', 't': i + 1})
    result = hub.poll(cursor, timeout=0)
    assert result['reset']
    assert result['cursor'] == hub.cursor
    assert result['events'][0]['e'] == 'request'


def test_http_updates_deliver_successive_tokens_before_request_end():
    root = Path(__file__).resolve().parents[1]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    program = '''
import sys
from vlmserve.monitor.server import Hub, MonitorServer
hub = Hub()
def ask(prompt, *_args):
    if prompt == 'first':
        hub({'e': 'request', 't': 1, 'id': 1, 'prompt': 'hello'})
        hub({'e': 'tok', 't': 2, 'n': 1, 'text': 'Hello'})
    elif prompt == 'second':
        hub({'e': 'tok', 't': 3, 'n': 2, 'text': ' world'})
    else:
        hub({'e': 'request_end', 't': 4, 'id': 1})
MonitorServer(hub, ask, port=int(sys.argv[1])).serve_forever()
'''
    env = os.environ.copy()
    if env.get('PYTHONPATH'):
        env['PYTHONPATH'] = str(root / 'src')
    process = subprocess.Popen([sys.executable, '-c', program, str(port)],
                               cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    base = f'http://127.0.0.1:{port}'

    def get(path):
        with urlopen(base + path, timeout=3) as response:
            assert response.headers['Cache-Control'] == 'no-store'
            payload = response.read()
            assert len(payload) == int(response.headers['Content-Length'])
            return json.loads(payload)

    def ask(prompt):
        data = json.dumps({'prompt': prompt}).encode()
        with urlopen(Request(base + '/ask', data=data,
                            headers={'Content-Type': 'application/json'}), timeout=3) as response:
            assert response.status == 202

    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                assert get('/health')['ready']
                break
            except (URLError, ConnectionError):
                assert time.monotonic() < deadline, 'Monitor did not start'
                time.sleep(.02)
        initial = get('/updates')
        ask('first')
        first = get(f"/updates?after={initial['cursor']}")
        # Request and token are separate publications, so allow either split.
        events = first['events']
        while not any(e['e'] == 'tok' for e in events):
            first = get(f"/updates?after={first['cursor']}")
            events += first['events']
        assert [e['text'] for e in events if e['e'] == 'tok'] == ['Hello']
        assert not any(e['e'] == 'request_end' for e in events)
        ask('second')
        second = get(f"/updates?after={first['cursor']}")
        assert [e['text'] for e in second['events']] == [' world']
        ask('finish')
        final = get(f"/updates?after={second['cursor']}")
        assert [e['e'] for e in final['events']] == ['request_end']
        for invalid in ('-1', 'bad'):
            with pytest.raises(HTTPError) as error:
                get('/updates?after=' + invalid)
            assert error.value.code == 400
    finally:
        process.terminate()
        process.communicate(timeout=5)
