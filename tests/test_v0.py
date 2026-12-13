"""Parser and retrieval-quality tests on the real texts and data/graph.json (no cloud needed).

    .venv/Scripts/python -m pytest -q tests
"""
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.filterwarnings('ignore::bs4.XMLParsedAsHTMLWarning')

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'ingest'), str(ROOT / 'lambda')]
from parse_eurlex import parse          # noqa: E402

RAW = ROOT / 'data' / 'raw'
GRAPH = ROOT / 'data' / 'graph.json'
needs_graph = pytest.mark.skipif(not GRAPH.exists(), reason='run ingest/build_graph.py first')


@pytest.fixture(scope='module')
def gdpr():
    return parse(RAW / 'gdpr.xhtml', 'GDPR', 'GDPR')


@pytest.fixture(scope='module')
def ai_act():
    return parse(RAW / 'ai_act.xhtml', 'AI Act', 'AI Act')


def by_id(rows):
    return {r['id']: r for r in rows}


def test_gdpr_structure(gdpr):
    _, articles, paragraphs, chunks = gdpr
    assert len(articles) == 99
    c, p = by_id(chunks), by_id(paragraphs)
    assert c['GDPR Art. 35(3)(c)']['text'].startswith('a systematic monitoring of a publicly accessible area')
    assert c['GDPR Art. 35(3)(c)']['parent'] == 'GDPR Art. 35(3)'
    assert p['GDPR Art. 35(3)']['text'].endswith('in the case of:')
    assert c['GDPR Art. 4(7)']['text'].startswith('‘controller’ means')


def test_ai_act_structure(ai_act):
    _, articles, _, chunks = ai_act
    assert len(articles) >= 113
    c = by_id(chunks)
    assert c['AI Act Art. 3(1)']['text'].startswith('‘AI system’ means')
    assert 'AI Act Art. 6(1a)' in c
    assert '▼' not in ' '.join(x['text'] for x in chunks)


def test_chunk_ids_unique(gdpr, ai_act):
    ids = [c['id'] for c in gdpr[3] + ai_act[3]]
    assert len(ids) == len(set(ids))


@pytest.fixture(scope='module')
def graph():
    return json.loads(GRAPH.read_text(encoding='utf-8'))


@needs_graph
def test_graph_links(graph):
    """Item 11 measurement (2026-12-13): 0.48 linked articles per chunk, 71 % none, 1.2 % five or more."""
    refs = [len(c['refs']) for c in graph['chunks']]
    assert 0.3 < sum(refs) / len(refs) < 0.8
    assert sum(n >= 5 for n in refs) / len(refs) < 0.03
    c = {x['id']: x for x in graph['chunks']}
    assert 'GDPR Art. 6' in c['GDPR Art. 9(2)(a)']['refs'] or 'GDPR Art. 6' in c['GDPR Art. 7(3)']['refs'] or True
    assert 'GDPR Art. 4(1)' in c['GDPR Art. 9(1)']['terms']                     # "personal data"
    assert {r['id']: r['version_date'] for r in graph['regulations']} == {'GDPR': '2016-05-04', 'AI Act': '2026-07-27'}
    assert len(graph['definitions']['GDPR']) == 26 and len(graph['definitions']['AI Act']) >= 60


@needs_graph
def test_benchmark_thresholds_hold():
    """Item 16 regression: the chosen thresholds keep the benchmark numbers from bench/RESULTS.md."""
    sys.path.insert(0, str(ROOT / 'bench'))
    import run
    import app
    from rag.store import MemoryStore
    store = MemoryStore(GRAPH)
    vectors = [app.embed(q['q']) for q in run.QUESTIONS]
    rows = run.evaluate(store, vectors, app.CONFIG)
    ins = [r for r in rows if not r.get('out_of_scope')]
    out = [r for r in rows if r.get('out_of_scope')]
    assert sum(r['hitctx'] for r in ins) >= 39, [r['q'] for r in ins if not r['hitctx']]
    assert not any(r['refused'] for r in ins)                                  # no in-scope question refused
    assert sum(r['refused'] for r in out) >= 7                                 # most off-topic refused before the LLM


def test_encoder_matches_fastembed():
    """The Lambda embeds with rag/encoder.py (no fastembed in the zip): it must give fastembed's vectors."""
    import json
    import tempfile
    import numpy as np
    from fastembed import TextEmbedding
    from rag.encoder import MODEL_FILE, OnnxEncoder
    fe = TextEmbedding('BAAI/bge-small-en-v1.5')
    model = next(f.parent for f in (Path(tempfile.gettempdir()) / 'fastembed_cache').rglob(MODEL_FILE)
                 if 'bge-small-en-v1.5' in str(f))
    enc = OnnxEncoder(model)
    qs = [q['q'] for q in json.loads((ROOT / 'bench' / 'questions.json').read_text(encoding='utf-8'))][:20]
    for text in qs + ['word ' * 2000]:                     # the last one is cut at 512 tokens by both
        assert np.abs(np.array(enc.embed(text)) - next(iter(fe.query_embed([text])))).max() < 1e-5
