"""Lambda: answer one question about the GDPR / AI Act, with every step of best-practices-checklist.md.

    GET  -> {"versions": {...}}                      banner with the date of the texts (item 8)
    POST {"question": "..."} -> {"answer", "sources", "notice", "versions", "refused"}

Steps in this file (numbers = checklist items):
    1  keys read once at cold start from SSM Parameter Store (SecureString) through the Lambda's IAM role
    2  per-IP counter in DynamoDB (3 questions per minute, items expire), max_tokens on every LLM call
    3  length cap, off-topic cutoff (rag/pipeline.py), question wrapped in tags as data
    9, 11, 12  named articles, one hop, each node once (rag/pipeline.py)
    13 strict prompt with inline citations; 14 citation checker with one retry; 15 sources + fixed notice
    17 one log line per request, without the question text

Environment variables:
    PARAM_PREFIX     e.g. /graphrag/  -> reads NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, LLM_API_KEY under it.
                     Not set (local runs and tests): the same four names are read from the environment.
    RATE_TABLE       DynamoDB table for the per-IP counter (not set: no rate limit, for local runs)
    LLM_BASE_URL     default https://api.commandcode.ai/provider/v1   (any OpenAI-compatible API)
    LLM_MODEL        default Qwen/Qwen3.8-27B
    LLM_FALLBACK_MODEL  default Qwen/Qwen3.8-Flash: answers when LLM_MODEL fails (empty: no fallback)
    LLM_REASONING    reasoning_effort sent to reasoning models, default low (empty: not sent)
    MODEL_DIR        embedding model folder; default: model/ next to app.py (put there by scripts/package_lambda.py).
                     Missing locally: falls back to fastembed, which downloads the same model.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]           # rag/ sits next to app.py in the image, one level up locally
from rag.pipeline import (Config, retrieve, build_messages, check_citations, drop_unknown, retry_message,  # noqa: E402
                          OFF_TOPIC_REPLY)

EMBED_MODEL = 'BAAI/bge-small-en-v1.5'     # must be the same model as ingest/build_graph.py
# Thresholds chosen with bench/run.py on 2026-12-13 (see bench/RESULTS.md)
CONFIG = Config(top_k=5, cutoff=0.60, link_limit=4, named_char_cap=6000)
MAX_QUESTION_CHARS = 500
RATE_LIMIT_PER_MINUTE = 3
MAX_TOKENS = 1500   # reasoning tokens count too: Qwen3.8 at effort low uses ~60-100 of them, answers ~200-500


class EmptyAnswer(Exception):
    """The LLM stopped without an answer (e.g. its thinking used the whole token budget)."""
NOTICE = 'This is information about the law texts, not legal advice.'
KEYS = ('NEO4J_URI', 'NEO4J_USERNAME', 'NEO4J_PASSWORD', 'LLM_API_KEY')

_model = _store = _secrets = _dynamo = None


# ------------------------------------------------------------------ item 1: keys from Parameter Store
def secrets():
    global _secrets
    if _secrets is None:
        prefix = os.environ.get('PARAM_PREFIX')
        if prefix:
            import boto3
            names = [prefix + k for k in KEYS]
            res = boto3.client('ssm').get_parameters(Names=names, WithDecryption=True)
            found = {p['Name'][len(prefix):]: p['Value'] for p in res['Parameters']}
            missing = set(KEYS) - set(found)
            if missing:                                # not cached: the next call reports the same error
                raise RuntimeError(f'missing parameters under {prefix}: {sorted(missing)}')
            _secrets = found
        else:
            _secrets = {k: os.environ.get(k, '') for k in KEYS}
    return _secrets


def embed(question):
    global _model
    if _model is None:
        model_dir = os.environ.get('MODEL_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')
        if os.path.exists(os.path.join(model_dir, 'model_optimized.onnx')):
            from rag.encoder import OnnxEncoder        # Lambda: no fastembed in the zip (size limit)
            _model = OnnxEncoder(model_dir).embed
        else:                                          # local runs: same model and vectors, through fastembed
            from fastembed import TextEmbedding
            fe = TextEmbedding(EMBED_MODEL)
            _model = lambda q: [float(x) for x in next(iter(fe.query_embed([q])))]
    return _model(question)


def store():
    global _store
    if _store is None:
        if os.environ.get('GRAPH_JSON'):                  # local runs without Neo4j
            from rag.store import MemoryStore
            _store = MemoryStore(os.environ['GRAPH_JSON'])
        else:
            from rag.store import Neo4jStore
            s = secrets()
            _store = Neo4jStore(s['NEO4J_URI'], s['NEO4J_USERNAME'] or 'neo4j', s['NEO4J_PASSWORD'])
    return _store


# ------------------------------------------------------------------ item 2: per-IP counter
def over_rate_limit(ip):
    table = os.environ.get('RATE_TABLE')
    if not table or not ip:
        return False
    global _dynamo
    if _dynamo is None:
        import boto3
        _dynamo = boto3.client('dynamodb')
    minute = int(time.time() // 60)
    try:
        res = _dynamo.update_item(
            TableName=table, Key={'pk': {'S': f'{ip}#{minute}'}},
            UpdateExpression='ADD n :one SET expires_at = :exp',
            ExpressionAttributeValues={':one': {'N': '1'}, ':exp': {'N': str((minute + 2) * 60)}},
            ReturnValues='UPDATED_NEW')
        return int(res['Attributes']['n']['N']) > RATE_LIMIT_PER_MINUTE
    except Exception as e:                                  # counter down: let the question through, log it
        print(json.dumps({'warning': 'rate counter failed', 'error': type(e).__name__}))
        return False


# ------------------------------------------------------------------ LLM
PRIMARY_TIMEOUT, FALLBACK_TIMEOUT = 25, 30   # seconds; both fit in the Lambda's 1 minute
PRIMARY_PAUSE = 300                            # after a primary failure, go straight to the fallback for 5 minutes
_primary_down_until = 0.0
last_model = None                              # the model that wrote the last answer (logged)


def models():
    """[primary, fallback]: LLM_MODEL first, then LLM_FALLBACK_MODEL if it is set and different."""
    primary = os.environ.get('LLM_MODEL', 'Qwen/Qwen3.8-27B')
    fallback = os.environ.get('LLM_FALLBACK_MODEL', 'Qwen/Qwen3.8-Flash')
    return [primary] + ([fallback] if fallback and fallback != primary else [])


def call_llm(messages):
    """Return (text, tokens used). Tries the primary model, then the fallback model if the primary fails
    (provider error, timeout, empty answer). A failed primary is skipped for PRIMARY_PAUSE seconds in this
    warm Lambda, so visitors do not each wait for it to time out."""
    global _primary_down_until, last_model
    chain = models()
    if len(chain) > 1 and time.time() < _primary_down_until:
        chain = chain[1:]
    error = None
    for i, model in enumerate(chain):
        try:
            text, tokens = _call_model(model, messages, PRIMARY_TIMEOUT if i == 0 and len(chain) > 1 else FALLBACK_TIMEOUT)
            last_model = model
            return text, tokens
        except (urllib.error.URLError, TimeoutError, EmptyAnswer) as e:
            error = e
            print(json.dumps({'warning': 'llm model failed', 'model': model, 'type': type(e).__name__,
                              'status': getattr(e, 'code', None)}), flush=True)
            if model == models()[0]:
                _primary_down_until = time.time() + PRIMARY_PAUSE
    raise error


def _call_model(model, messages, timeout):
    base = os.environ.get('LLM_BASE_URL', 'https://api.commandcode.ai/provider/v1').rstrip('/')
    req = urllib.request.Request(
        base + '/chat/completions',
        data=json.dumps(llm_body(messages, model)).encode(),
        headers={'Authorization': 'Bearer ' + secrets()['LLM_API_KEY'], 'Content-Type': 'application/json',
                 'User-Agent': 'graphrag-eu-law/1.0'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    choice = data['choices'][0]
    text = (choice['message'].get('content') or '').strip()
    if not text:
        raise EmptyAnswer(choice.get('finish_reason'))
    return text, data.get('usage', {}).get('total_tokens', 0)


def llm_body(messages, model=None):
    body = {'model': model or models()[0], 'messages': messages, 'max_tokens': MAX_TOKENS, 'temperature': 0}
    effort = os.environ.get('LLM_REASONING', 'low')
    if effort:
        body['reasoning_effort'] = effort
    return body


def generate(messages, allowed):
    """Item 14: LLM answer -> near-miss fix -> one retry -> drop sentences still unknown.
    Return (answer, report)."""
    text, tokens = call_llm(messages)
    text, unknown = check_citations(text, allowed)
    report = {'unknown': unknown, 'retried': False, 'dropped': False, 'tokens': tokens}
    if unknown:
        report['retried'] = True
        text2, tokens2 = call_llm(messages + [{'role': 'assistant', 'content': text}, retry_message(unknown, allowed)])
        report['tokens'] += tokens2
        text, unknown = check_citations(text2, allowed)
        report['unknown'] = unknown
        if unknown:
            report['dropped'] = True
            text = drop_unknown(text, unknown)
    return text, report


# ------------------------------------------------------------------ the request
def answer(question, request_id='local'):
    t0 = time.time()
    vector = embed(question)
    items, info = retrieve(question, vector, store(), CONFIG)
    log = {'request_id': request_id, 'best_score': round(info['best_score'], 3), 'named': info['named'],
           'refused': info['refused'], 'chunks': info.get('items', [])}
    if info['refused']:
        text, report = OFF_TOPIC_REPLY, {'unknown': [], 'retried': False, 'dropped': False, 'tokens': 0}
    else:
        text, report = generate(build_messages(question, items), {i['id'] for i in items})
    log.update(model=None if info['refused'] else last_model, citations_unknown=report['unknown'], retried=report['retried'], dropped=report['dropped'],
               tokens=report['tokens'], ms=int((time.time() - t0) * 1000))
    print(json.dumps(log), flush=True)                               # item 17: no question text in the logs
    sources = {i['id']: {'article': i['article_id'], 'title': i.get('article_title') or '',
                         'text': (f"{i['parent_text']}\n{i['text']}" if i.get('parent_text') else i['text'])}
               for i in items}
    return {'answer': text, 'sources': sources, 'notice': NOTICE, 'versions': versions(), 'refused': info['refused'],
            'trace': info['trace']}


_versions = None


def versions():
    global _versions
    if _versions is None:
        _versions = store().version_dates()
    return _versions


def _response(status, body):
    return {'statusCode': status, 'headers': {'Content-Type': 'application/json'}, 'body': json.dumps(body)}


def handler(event, context):
    """Entry point for the Lambda function URL. CORS is set on the function URL itself (only the Pages origin)."""
    http = event.get('requestContext', {}).get('http', {})
    if http.get('method') == 'GET':
        return _response(200, {'versions': versions(), 'notice': NOTICE})
    if over_rate_limit(http.get('sourceIp')):
        return _response(429, {'error': f'Too many questions: at most {RATE_LIMIT_PER_MINUTE} per minute.'})
    body = event.get('body') or '{}'
    if event.get('isBase64Encoded'):
        import base64
        body = base64.b64decode(body).decode()
    try:
        question = (json.loads(body).get('question') or '').strip()
    except (ValueError, AttributeError):
        question = ''
    if not question:
        return _response(400, {'error': 'Send {"question": "..."}'})
    if len(question) > MAX_QUESTION_CHARS:
        return _response(400, {'error': f'Please keep the question under {MAX_QUESTION_CHARS} characters.'})
    try:
        return _response(200, answer(question, getattr(context, 'aws_request_id', 'local')))
    except (urllib.error.URLError, TimeoutError, EmptyAnswer) as e:
        print(json.dumps({'error': 'llm unavailable', 'type': type(e).__name__,
                          'status': getattr(e, 'code', None)}))
        return _response(503, {'error': 'The AI provider is busy or unavailable. Please try again in a minute.'})
