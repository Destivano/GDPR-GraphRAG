r"""Neo4j integration test: runs only when a test database is given (it is skipped otherwise).

    docker run -d --name neo4j-test -p 7699:7687 -e NEO4J_AUTH=neo4j/localtest123 neo4j:5-community
    $env:NEO4J_URI="bolt://localhost:7699"; $env:NEO4J_PASSWORD="localtest123"; .venv\Scripts\python ingest\load_neo4j.py
    $env:NEO4J_TEST_URI="bolt://localhost:7699"; .venv\Scripts\python -m pytest -q tests\test_neo4j.py

Guards the two bugs found on 2026-12-13: Neo4j cosine scores are (1 + cos) / 2 (the cutoff would refuse almost
nothing), and link/definition order was not stable.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'bench'), str(ROOT / 'lambda')]
URI = os.environ.get('NEO4J_TEST_URI')
pytestmark = pytest.mark.skipif(not URI, reason='set NEO4J_TEST_URI to a loaded test database')


@pytest.fixture(scope='module')
def stores():
    from rag.store import MemoryStore, Neo4jStore
    return MemoryStore(ROOT / 'data' / 'graph.json'), Neo4jStore(URI, os.environ.get('NEO4J_TEST_USER', 'neo4j'),
                                                                  os.environ.get('NEO4J_TEST_PASSWORD', 'localtest123'))


def test_scores_are_plain_cosine(stores):
    import app
    mem, neo = stores
    v = app.embed('What is the best recipe for chocolate cake?')
    assert abs(mem.vector_search(v, 1)[0]['score'] - neo.vector_search(v, 1)[0]['score']) < 0.002


def test_same_retrieval_as_benchmark(stores):
    import app
    import run
    from rag.pipeline import retrieve
    mem, neo = stores
    same = hit = refused_in = refused_out = 0
    for q in run.QUESTIONS:
        v = app.embed(q['q'])
        a, ia = retrieve(q['q'], v, mem, app.CONFIG)
        b, ib = retrieve(q['q'], v, neo, app.CONFIG)
        same += [(i['id'], i['refs'], i['terms']) for i in a] == [(i['id'], i['refs'], i['terms']) for i in b]
        if q.get('out_of_scope'):
            refused_out += ib['refused']
        else:
            refused_in += ib['refused']
            hit += any(e in {i['article_id'] for i in b} for e in q['expect'])
    assert same >= 45          # 47/50 measured; the rest are float ties at rank 5
    assert hit >= 39 and refused_in == 0 and refused_out >= 7


def test_versions_and_links(stores):
    _, neo = stores
    assert neo.version_dates() == {'GDPR': '2016-05-04', 'AI Act': '2026-07-27'}
    c = neo.get_chunks(['GDPR Art. 9(1)'])[0]
    assert 'GDPR Art. 4(1)' in c['terms'] and c['terms'] == sorted(c['terms'])
    assert neo.article_exists('AI Act Art. 6') and not neo.article_exists('GDPR Art. 999')
