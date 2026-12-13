"""Item 16 benchmark: 50 fixed questions, run before and after every change.

    python bench/run.py                         # retrieval only (no keys needed): compares configurations, sweeps the cutoff
    python bench/run.py --llm                   # also calls the LLM (needs LLM_API_KEY): citation check + refusals

Measures:
    hit@4         expected article among the 4 vector hits
    hit@context   expected article anywhere in the final context (after named articles, definitions, links)
    context size  number of context items and characters (cost)
    cutoff sweep  in-scope questions wrongly refused vs off-topic questions correctly refused
"""
import argparse
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]
from rag.pipeline import Config, retrieve, build_messages, check_citations, OFF_TOPIC_REPLY   # noqa: E402
from rag.store import MemoryStore                                                             # noqa: E402

QUESTIONS = json.loads((ROOT / 'bench' / 'questions.json').read_text(encoding='utf-8'))


def embedder():
    from fastembed import TextEmbedding
    m = TextEmbedding('BAAI/bge-small-en-v1.5')
    return lambda q: [float(x) for x in next(iter(m.query_embed([q])))]


def evaluate(store, vectors, cfg):
    rows = []
    for item, vec in zip(QUESTIONS, vectors):
        items, info = retrieve(item['q'], vec, store, cfg)
        top4 = {h['article_id'] for h in store.vector_search(vec, 4)}
        ctx = {i['article_id'] for i in items}
        rows.append({**item, 'best': info['best_score'], 'refused': info['refused'], 'named': bool(info['named']),
                     'hit4': any(e in top4 for e in item['expect']), 'hitctx': any(e in ctx for e in item['expect']),
                     'n_items': len(items), 'chars': sum(len(i['text']) + len(i.get('parent_text') or '') for i in items)})
    return rows


def summary(rows):
    ins = [r for r in rows if not r.get('out_of_scope')]
    return {'hit@4': f"{sum(r['hit4'] for r in ins)}/{len(ins)}", 'hit@context': f"{sum(r['hitctx'] for r in ins)}/{len(ins)}",
            'items (mean)': round(statistics.mean(r['n_items'] for r in ins), 1),
            'context chars (mean/max)': f"{statistics.mean(r['chars'] for r in ins):.0f}/{max(r['chars'] for r in ins)}"}


def sweep(rows):
    ins = [r for r in rows if not r.get('out_of_scope') and not r['named']]
    out = [r for r in rows if r.get('out_of_scope') and not r['named']]
    print('\nbest vector score: in-scope min %.3f, off-topic max %.3f' % (min(r['best'] for r in ins), max(r['best'] for r in out)))
    print('off-topic scores:', ', '.join(f"{r['best']:.3f} {r['q'][:30]!r}" for r in sorted(out, key=lambda r: -r['best'])))
    print('lowest in-scope :', ', '.join(f"{r['best']:.3f} {r['q'][:30]!r}" for r in sorted(ins, key=lambda r: r['best'])[:5]))
    print('cutoff  in-scope wrongly refused  off-topic refused')
    for c in [x / 100 for x in range(50, 76, 2)]:
        print(f"{c:.2f}    {sum(r['best'] < c for r in ins):2d}/{len(ins)}                    {sum(r['best'] < c for r in out):2d}/{len(out)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', action='store_true')
    ap.add_argument('--cutoff', type=float, default=None)
    args = ap.parse_args()
    embed = embedder()
    vectors = [embed(q['q']) for q in QUESTIONS]
    stores = {'plain': ROOT / 'data' / 'graph_plain.json', 'context': ROOT / 'data' / 'graph.json'}
    configs = {
        'v0 (top 4 + parents)': Config(use_links=False, use_definitions=False, use_named=False),
        '+ named articles (9)': Config(use_links=False, use_definitions=False),
        '+ definitions + links (11)': Config(),
    }
    results = {}
    for sname, path in stores.items():
        if not path.exists():
            continue
        store = MemoryStore(path)
        for cname, cfg in configs.items():
            rows = evaluate(store, vectors, cfg)
            results[(sname, cname)] = rows
            print(f'embed={sname:8s} {cname:28s}', summary(rows))
    final = results[('context', '+ definitions + links (11)')]
    sweep(final)
    missed = [r['q'] for r in final if not r.get('out_of_scope') and not r['hitctx']]
    print('\nmissed in final context:', missed)

    if args.llm:
        sys.path.insert(0, str(ROOT / 'lambda'))
        import app
        cfg = Config(cutoff=args.cutoff if args.cutoff is not None else app.CONFIG.cutoff)
        store = MemoryStore(stores['context'])
        stats = {'cite_ok': 0, 'retries': 0, 'dropped': 0, 'refused_ok': 0, 'out': 0, 'in': 0}
        for item, vec in zip(QUESTIONS, vectors):
            items, info = retrieve(item['q'], vec, store, cfg)
            if info['refused']:
                text, report = OFF_TOPIC_REPLY, {'unknown': [], 'retried': False, 'dropped': False}
            else:
                text, report = app.generate(build_messages(item['q'], items), {i['id'] for i in items})
            oos = item.get('out_of_scope')
            stats['out' if oos else 'in'] += 1
            if oos and (info['refused'] or any(w in text.lower() for w in ("can only answer", "does not", "doesn't", "not contain", "cannot", "can't", "no information", "not covered", "not in the context"))):
                stats['refused_ok'] += 1
            stats['cite_ok'] += not report['unknown']
            stats['retries'] += report['retried']
            stats['dropped'] += report['dropped']
            print(f"\n### {item['q']}\n{text[:600]}")
            time.sleep(2)                                   # stay under the free-tier rate limit
        print('\nLLM run:', stats)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
