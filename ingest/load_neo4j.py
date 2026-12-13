"""Offline step 2: write data/graph.json into Neo4j AuraDB and create the vector index.

    set NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD (from the file AuraDB lets you download), then:
    python ingest/load_neo4j.py

Safe to run again (item 8: updating a text = build_graph.py + this script): MERGE updates nodes, links are rebuilt,
and nodes that are no longer in the new text are deleted.
"""
import json
import os
import sys
from pathlib import Path

from neo4j import GraphDatabase

GRAPH = Path(__file__).resolve().parent.parent / 'data' / 'graph.json'
INDEX = 'chunk_embedding'


def batches(items, size=200):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def main():
    g = json.loads(GRAPH.read_text(encoding='utf-8'))
    dims = len(g['chunks'][0]['embedding'])
    terms = {d['id']: d['term'] for defs in g['definitions'].values() for d in defs}
    driver = GraphDatabase.driver(os.environ['NEO4J_URI'],
                                  auth=(os.environ.get('NEO4J_USERNAME', 'neo4j'), os.environ['NEO4J_PASSWORD']))
    driver.verify_connectivity()
    with driver.session() as s:
        for label in ('Regulation', 'Article', 'Paragraph', 'Chunk'):
            s.run(f'CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE')
        s.run('''UNWIND $rows AS r MERGE (n:Regulation {id: r.id})
                 SET n.name = r.name, n.celex = r.celex, n.version_date = r.version_date''', rows=g['regulations'])
        for rows in batches(g['articles']):
            s.run('''UNWIND $rows AS r
                     MERGE (a:Article {id: r.id}) SET a.number = r.number, a.title = r.title, a.text = r.text
                     WITH a, r MATCH (reg:Regulation {id: r.regulation}) MERGE (a)-[:PART_OF]->(reg)''',
                  rows=[{**a, 'text': a.get('text', '')} for a in rows])
        for rows in batches(g['paragraphs']):
            s.run('''UNWIND $rows AS r
                     MERGE (p:Paragraph {id: r.id}) SET p.number = r.number, p.text = r.text
                     WITH p, r MATCH (a:Article {id: r.article}) MERGE (p)-[:PART_OF]->(a)''', rows=rows)
        for rows in batches(g['chunks'], 100):
            s.run('''UNWIND $rows AS r
                     MERGE (c:Chunk {id: r.id})
                     SET c.text = r.text, c.embedding = r.embedding, c.regulation = r.regulation,
                         c.article = r.article, c.paragraph = r.paragraph, c.point = r.point
                     WITH c, r MATCH (p {id: r.parent}) WHERE p:Paragraph OR p:Article
                     MERGE (c)-[:PART_OF]->(p)''',
                  rows=[{k: c[k] for k in ('id', 'text', 'embedding', 'regulation', 'article', 'paragraph', 'point', 'parent')}
                        for c in rows])
        # item 7: definition chunks get the extra label Definition and their term
        s.run('MATCH (d:Definition) REMOVE d:Definition')
        s.run('UNWIND $rows AS r MATCH (c:Chunk {id: r.id}) SET c:Definition, c.term = r.term',
              rows=[{'id': i, 'term': t} for i, t in terms.items()])
        # items 6 and 7: links, rebuilt from scratch on every load
        s.run('MATCH (:Chunk)-[r:REFERS_TO|USES_TERM]->() DELETE r')
        for rows in batches(g['chunks'], 300):
            s.run('''UNWIND $rows AS r MATCH (c:Chunk {id: r.id})
                     CALL (c, r) { UNWIND r.refs AS ref MATCH (a:Article {id: ref}) MERGE (c)-[:REFERS_TO]->(a) }
                     CALL (c, r) { UNWIND r.terms AS t MATCH (d:Chunk {id: t}) MERGE (c)-[:USES_TERM]->(d) }''',
                  rows=[{'id': c['id'], 'refs': c['refs'], 'terms': c['terms']} for c in rows])
        # item 8: remove nodes that are not in the new texts any more
        for label, key in (('Chunk', 'chunks'), ('Paragraph', 'paragraphs'), ('Article', 'articles')):
            s.run(f'MATCH (n:{label}) WHERE NOT n.id IN $ids DETACH DELETE n', ids=[x['id'] for x in g[key]])
        # Recreated on every load. Quantization off: with 1 636 chunks it saves nothing, and without it Neo4j ranks
        # exactly like the benchmark (bench/run.py, MemoryStore) that chose top_k and the cutoff.
        s.run(f'DROP INDEX {INDEX} IF EXISTS')
        s.run(f'''CREATE VECTOR INDEX {INDEX} FOR (c:Chunk) ON c.embedding
                  OPTIONS {{indexConfig: {{`vector.dimensions`: {dims}, `vector.similarity_function`: 'cosine',
                                           `vector.quantization.enabled`: false}}}}''')
        s.run('CALL db.awaitIndexes(300)')
        counts = s.run('MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label').data()
        links = s.run('MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY type').data()
    driver.close()
    print('nodes:', ', '.join(f"{c['label']} {c['n']}" for c in counts))
    print('links:', ', '.join(f"{c['type']} {c['n']}" for c in links))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
