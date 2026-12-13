"""Offline step 1: download the texts, parse them, find references and defined terms, embed every chunk,
save everything to data/graph.json (and data/unresolved_references.txt).

    python ingest/build_graph.py                       # embed mode "context" (default, chosen by the benchmark)
    python ingest/build_graph.py --embed-mode plain --out data/graph_plain.json

The texts come from the EU Publications Office's machine-access API (Cellar), not from the EUR-Lex website.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

from parse_eurlex import parse
from references import find_references
from definitions import extract_definitions, find_terms

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw'

EMBED_MODEL = 'BAAI/bge-small-en-v1.5'      # 384 numbers per text; the Lambda must use the same model
SOURCES = [
    # (regulation id, display name, CELEX number, version date shown in the banner, file)
    ('GDPR', 'General Data Protection Regulation (EU) 2016/679', '32016R0679', '2016-05-04', 'gdpr.xhtml'),
    ('AI Act', 'Artificial Intelligence Act (EU) 2024/1689, consolidated', '02024R1689-20260727', '2026-07-27', 'ai_act.xhtml'),
]


def download(celex, path):
    req = urllib.request.Request(f'http://publications.europa.eu/resource/celex/{celex}',
                                 headers={'Accept': 'application/xhtml+xml', 'Accept-Language': 'eng'})
    with urllib.request.urlopen(req, timeout=120) as r:
        path.write_bytes(r.read())


def embed_text(chunk, articles, paragraphs, mode):
    """'plain': the chunk text only (v0). 'context': article number + title + parent lead-in + chunk text."""
    if mode == 'plain':
        return chunk['text']
    art = articles[f"{chunk['regulation']} Art. {chunk['article']}"]
    lead = paragraphs.get(chunk['parent'], {}).get('text') or (art.get('text', '') if chunk['parent'] == art['id'] else '')
    return f"{chunk['regulation']} Article {chunk['article']} – {art['title']}. {lead} {chunk['text']}".strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--embed-mode', choices=['context', 'plain'], default='context')
    ap.add_argument('--out', default=str(ROOT / 'data' / 'graph.json'))
    args = ap.parse_args()

    from fastembed import TextEmbedding
    RAW.mkdir(parents=True, exist_ok=True)
    g = {'embed_model': EMBED_MODEL, 'embed_mode': args.embed_mode,
         'regulations': [], 'articles': [], 'paragraphs': [], 'chunks': []}
    for reg_id, name, celex, version_date, fname in SOURCES:
        path = RAW / fname
        if not path.exists():
            print('downloading', celex)
            download(celex, path)
        reg, articles, paragraphs, chunks = parse(path, reg_id, name)
        reg.update(celex=celex, version_date=version_date)
        g['regulations'].append(reg)
        g['articles'] += articles
        g['paragraphs'] += paragraphs
        g['chunks'] += chunks
        print(f'{reg_id}: {len(articles)} articles, {len(paragraphs)} paragraphs, {len(chunks)} chunks')

    # items 6 and 7: references and defined terms
    article_ids = {a['id'] for a in g['articles']}
    defs = extract_definitions(g['chunks'])
    unresolved = []
    for c in g['chunks']:
        c['refs'], bad = find_references(c['text'], c['regulation'], c['article'], article_ids)
        c['terms'] = find_terms(c['text'], c['regulation'], c['id'], defs)
        unresolved += [f"{c['id']}: {b}" for b in bad]
    (ROOT / 'data' / 'unresolved_references.txt').write_text('\n'.join(unresolved), encoding='utf-8')
    g['definitions'] = {reg: [{'term': t, 'id': i} for t, i in v] for reg, v in defs.items()}
    n = len(g['chunks'])
    print(f"references: {sum(len(c['refs']) for c in g['chunks']) / n:.2f} linked articles per chunk, "
          f"{len(unresolved)} unresolved; defined terms: {sum(len(c['terms']) for c in g['chunks']) / n:.2f} per chunk")

    arts = {a['id']: a for a in g['articles']}
    paras = {p['id']: p for p in g['paragraphs']}
    model = TextEmbedding(EMBED_MODEL)
    t = time.time()
    texts = [embed_text(c, arts, paras, args.embed_mode) for c in g['chunks']]
    for c, v in zip(g['chunks'], model.passage_embed(texts, batch_size=64)):
        c['embedding'] = [round(float(x), 6) for x in v]
    print(f'embedded {n} chunks ({args.embed_mode}) in {time.time() - t:.0f} s')

    Path(args.out).write_text(json.dumps(g, ensure_ascii=False), encoding='utf-8')
    print('wrote', args.out)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
