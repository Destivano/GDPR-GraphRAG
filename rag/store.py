"""Two interchangeable graph stores with the same methods:
- MemoryStore: reads data/graph.json, does cosine search in numpy. Used by tests and the benchmark (no cloud needed).
- Neo4jStore:  the same queries in Cypher against AuraDB. Used by the Lambda.

Node dicts returned by both:
    chunk:  {id, text, score, regulation, article, parent, parent_text, article_id, article_title, refs, terms}
"""
import json
import math


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


class MemoryStore:
    def __init__(self, graph_path):
        import numpy as np
        self.np = np
        g = json.loads(open(graph_path, encoding='utf-8').read())
        self.regulations = {r['id']: r for r in g['regulations']}
        self.articles = {a['id']: a for a in g['articles']}
        self.paragraphs = {p['id']: p for p in g['paragraphs']}
        self.chunks = g['chunks']
        self.by_id = {c['id']: c for c in self.chunks}
        m = np.array([c['embedding'] for c in self.chunks], dtype='float32')
        self.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)
        self.by_article = {}
        for i, c in enumerate(self.chunks):
            self.by_article.setdefault(f"{c['regulation']} Art. {c['article']}", []).append(i)

    def _node(self, c, score):
        parent = self.paragraphs.get(c['parent'])
        art = self.articles[f"{c['regulation']} Art. {c['article']}"]
        return {'id': c['id'], 'text': c['text'], 'score': float(score), 'regulation': c['regulation'],
                'article': c['article'], 'parent': c['parent'],
                'parent_text': (parent or {}).get('text') or ('' if parent else art.get('text', '')),
                'article_id': art['id'], 'article_title': art['title'],
                'refs': c.get('refs', []), 'terms': c.get('terms', [])}

    def _q(self, vector):
        q = self.np.array(vector, dtype='float32')
        return q / self.np.linalg.norm(q)

    def vector_search(self, vector, k):
        scores = self.matrix @ self._q(vector)
        return [self._node(self.chunks[i], scores[i]) for i in self.np.argsort(-scores)[:k]]

    def article_chunks(self, article_id, vector, paragraph=None):
        """All chunks of one article (optionally one paragraph), best match to the question first."""
        idx = self.by_article.get(article_id, [])
        if paragraph is not None:
            idx = [i for i in idx if self.chunks[i]['paragraph'] == paragraph] or idx
        q = self._q(vector)
        return sorted((self._node(self.chunks[i], self.matrix[i] @ q) for i in idx), key=lambda n: -n['score'])

    def get_chunks(self, ids):
        return [self._node(self.by_id[i], 0.0) for i in ids if i in self.by_id]

    def article_exists(self, article_id):
        return article_id in self.articles

    def version_dates(self):
        return {r: v.get('version_date', '') for r, v in self.regulations.items()}


class Neo4jStore:
    NODE = '''c.id AS id, c.text AS text, c.regulation AS regulation, c.article AS article,
              p.id AS parent, CASE WHEN p:Paragraph THEN p.text ELSE a.text END AS parent_text,
              a.id AS article_id, a.title AS article_title,
              [(c)-[:REFERS_TO]->(r:Article) | r.id] AS refs, [(c)-[:USES_TERM]->(d:Chunk) | d.id] AS terms'''
    PARENTS = '''MATCH (c)-[:PART_OF]->(p) OPTIONAL MATCH (p)-[:PART_OF]->(pa:Article)
                 WITH c, score, p, coalesce(pa, p) AS a'''

    def __init__(self, uri, user, password):
        from neo4j import GraphDatabase
        # Aura closes idle connections, and a warm Lambda can sit idle for minutes: test a pooled connection idle
        # for over 30 s before using it. Notifications off: Aura flags db.index.vector.queryNodes as deprecated on
        # every query (its replacement, SEARCH, is not in Neo4j 5.26, which the tests use).
        self.driver = GraphDatabase.driver(uri, auth=(user, password), liveness_check_timeout=30,
                                           max_connection_lifetime=240, notifications_min_severity='OFF')

    def _rows(self, query, **params):
        records, _, _ = self.driver.execute_query(query, **params)
        rows = [r.data() for r in records]
        for r in rows:
            # Neo4j's cosine scores are rescaled to (1 + cos) / 2; turn them back into plain cosine so the
            # cutoff means the same as in the benchmark (MemoryStore). Same order as MemoryStore for links.
            if r.get('score'):
                r['score'] = 2 * r['score'] - 1
            for key in ('refs', 'terms'):
                if key in r:
                    r[key] = sorted(r[key])
        return rows

    def vector_search(self, vector, k):
        # The index is approximate (HNSW): ask for more candidates than needed, keep the best k.
        rows = self._rows(f'''CALL db.index.vector.queryNodes('chunk_embedding', $n, $v) YIELD node AS c, score
                              {self.PARENTS} RETURN {self.NODE}, score ORDER BY score DESC''', n=max(50, k), v=vector)
        return rows[:k]

    def article_chunks(self, article_id, vector, paragraph=None):
        rows = self._rows(f'''MATCH (c:Chunk)-[:PART_OF*1..2]->(:Article {{id: $art}})
                              WITH c, vector.similarity.cosine(c.embedding, $v) AS score
                              {self.PARENTS} RETURN {self.NODE}, score, c.paragraph AS paragraph
                              ORDER BY score DESC''', art=article_id, v=vector)
        if paragraph is not None:
            rows = [r for r in rows if r['paragraph'] == paragraph] or rows
        return rows

    def get_chunks(self, ids):
        rows = {r['id']: r for r in self._rows(f'''MATCH (c:Chunk) WHERE c.id IN $ids WITH c, 0.0 AS score
                              {self.PARENTS} RETURN {self.NODE}, score''', ids=list(ids))}
        return [rows[i] for i in ids if i in rows]                 # same order as asked, like MemoryStore

    def article_exists(self, article_id):
        return bool(self._rows('MATCH (a:Article {id: $id}) RETURN a.id AS id', id=article_id))

    def version_dates(self):
        return {r['id']: r['version_date'] or '' for r in
                self._rows('MATCH (r:Regulation) RETURN r.id AS id, r.version_date AS version_date')}
