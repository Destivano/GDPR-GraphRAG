"""Run the whole app on your computer, no AWS and no Neo4j: the web page + the real Lambda handler.

    .venv/Scripts/python tests/local_server.py            -> http://localhost:9000

- Graph: data/graph.json in memory (same search as the Neo4j vector index).
- LLM: if LLM_API_KEY is set, the real provider is called; otherwise a stand-in LLM answers by quoting the context
  (it adds one invented citation to the first answer, so the citation checker's retry is visible in the log).
"""
import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('GRAPH_JSON', str(ROOT / 'data' / 'graph.json'))
sys.path[:0] = [str(ROOT / 'lambda')]
import app  # noqa: E402

WEB = ROOT / 'web'
PORT = int(os.environ.get('PORT', 9000))


def stand_in_llm(messages):
    ctx = messages[1]['content']
    labels = re.findall(r'^\[([^\]]+)\]', ctx, re.M)
    if len(messages) == 2:                       # first call: one invented label, to show the retry
        return (f'According to the context, this is covered by {labels[0]} [{labels[0]}]. '
                f'A related rule is in [{labels[0].split(" Art.")[0]} Art. 999].', 0)
    return ' '.join(f'See {l} [{l}].' for l in labels[:3]) + ' (stand-in LLM: no LLM_API_KEY set)', 0


if not os.environ.get('LLM_API_KEY'):
    app.call_llm = stand_in_llm


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _lambda(self, method, body=''):
        event = {'requestContext': {'http': {'method': method, 'sourceIp': self.client_address[0]}}, 'body': body}
        res = app.handler(event, None)
        self._send(res['statusCode'], res['body'])

    def do_GET(self):
        if self.path.startswith('/api'):
            return self._lambda('GET')
        if self.path == '/config.js':
            return self._send(200, "window.API_URL = '/api';", 'text/javascript')
        f = WEB / 'index.html'
        self._send(200, f.read_bytes(), 'text/html; charset=utf-8')

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0))).decode()
        self._lambda('POST', body)

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    print(f'http://localhost:{PORT}  (LLM: {"real" if os.environ.get("LLM_API_KEY") else "stand-in"})', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
