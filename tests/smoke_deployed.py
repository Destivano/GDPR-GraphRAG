"""Smoke test against the deployed function URL (run after infra/deploy.ps1).

    .venv/Scripts/python tests/smoke_deployed.py https://xxxx.lambda-url.eu-west-3.on.aws/

Checks: version banner (Neo4j reachable), one real answer with checked citations (embedding + Neo4j + LLM),
off-topic refusal, length cap, and the per-IP limit (the 4th question in a minute gets 429).
Uses 4 LLM calls at most.
"""
import json
import sys
import time
import urllib.error
import urllib.request


def call(url, method='GET', body=None):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={'Content-Type': 'application/json', 'User-Agent': 'graphrag-smoke/1.0'})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}'), time.time() - t


def main(url):
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(('PASS ' if cond else 'FAIL ') + name + (f'  ({detail})' if detail else ''))

    s, b, t = call(url)
    check('GET versions from Neo4j', s == 200 and b.get('versions', {}).get('AI Act') == '2026-07-27', f'{s} {b} {t:.1f}s')

    s, b, t = call(url, 'POST', {'question': 'When is a data protection impact assessment required?'})
    cited = set(__import__('re').findall(r'GDPR Art\. 35(?:\(\w+\))*', b.get('answer', '')))
    check('real answer', s == 200 and b.get('answer') and not b.get('refused'), f'{s}, {t:.1f}s (first call includes cold start)')
    check('cites GDPR Art. 35 and returns its source text', cited and any(k.startswith('GDPR Art. 35') for k in b.get('sources', {})),
          ', '.join(sorted(cited)))
    print('\n' + (b.get('answer') or json.dumps(b))[:800] + '\n')

    s, b, _ = call(url, 'POST', {'question': 'What is the best recipe for chocolate cake?'})
    check('off-topic refused without LLM', s == 200 and b.get('refused'), str(s))

    s, b, _ = call(url, 'POST', {'question': 'x' * 600})
    check('length cap', s == 400, str(s))

    statuses = [call(url, 'POST', {'question': 'What is personal data?'})[0] for _ in range(3)]
    check('rate limit: 429 within the minute', 429 in statuses, str(statuses))
    print('\nALL PASSED' if ok else '\nSOME CHECKS FAILED: see CloudWatch log group /aws/lambda/graphrag-assistant')
    return ok


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(0 if main(sys.argv[1]) else 1)
