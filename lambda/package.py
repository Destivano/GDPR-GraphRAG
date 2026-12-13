"""Build the Lambda zip:  .venv\\Scripts\\python lambda\\package.py [--verify]

    dist/graphrag-lambda.zip   app.py + rag/ + Linux dependencies + embedding model   -> S3, then Lambda

A zip, not a container image: Lambda only runs images from private ECR, which costs storage every month once the
free tier ends; one zip in S3 costs about 0.003 $ a month (or nothing once deleted: Lambda keeps its own copy).

Lambda's limit is 250 MB unzipped. fastembed + its dependencies + the model are ~290 MB, so the zip does not contain
fastembed: rag/encoder.py does the same four steps with onnxruntime + tokenizers (identical vectors, see
tests/test_v0.py::test_encoder_matches_fastembed). The zip is over the console's 50 MB direct-upload limit, so it goes
through S3 ("Upload from -> Amazon S3 location").

The wheels are the manylinux ones for Python 3.12 (this PC is Windows: copying .venv would ship Windows binaries).
--no-deps: only what the handler imports; --verify proves the zip imports and answers inside the real Lambda image.
--verify needs Docker; it embeds a question in the Lambda image and compares the vector with fastembed's here.
"""
import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / 'dist'
BUILD = DIST / 'build'
ZIP = DIST / 'graphrag-lambda.zip'
LIMIT = 250 * 1024 * 1024
PLATFORMS = ('manylinux_2_28_x86_64', 'manylinux2014_x86_64', 'manylinux_2_17_x86_64')
PRUNE = ('**/__pycache__', '**/*.pyc', '**/*.pyi', 'numpy/**/tests', 'onnxruntime/tools', 'onnxruntime/transformers',
         'onnxruntime/quantization', 'onnxruntime/datasets', 'numpy/f2py', 'numpy/_pyinstaller', 'numpy/typing/tests')
sys.path.insert(0, str(ROOT))


def mb(n):
    return f'{n / 1024 / 1024:.1f} MB'


def size(path):
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())


def model_dir():
    """The folder fastembed downloaded the model into (downloads it the first time)."""
    from fastembed import TextEmbedding
    from rag.encoder import FILES, MODEL_FILE
    TextEmbedding('BAAI/bge-small-en-v1.5')
    import tempfile
    for base in (Path(tempfile.gettempdir()) / 'fastembed_cache', Path.home() / '.cache'):
        for f in base.rglob(MODEL_FILE):
            if 'bge-small-en-v1.5' in str(f) and all((f.parent / n).exists() for n in FILES):
                return f.parent
    raise SystemExit('model files not found: run ingest/build_graph.py once (it downloads the model)')


def build():
    from rag.encoder import FILES
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True)
    reqs = [l.split('#')[0].strip() for l in (ROOT / 'lambda' / 'requirements.txt').read_text().splitlines()]
    cmd = [sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', '--only-binary=:all:', '--target', str(BUILD),
           '--implementation', 'cp', '--python-version', '3.12', *[a for p in PLATFORMS for a in ('--platform', p)],
           *[r for r in reqs if r]]
    subprocess.run(cmd, check=True)
    for pattern in PRUNE:
        for p in list(BUILD.glob(pattern)):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    shutil.copytree(ROOT / 'rag', BUILD / 'rag', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(ROOT / 'lambda' / 'app.py', BUILD / 'app.py')
    src = model_dir()
    (BUILD / 'model').mkdir()
    for name in FILES:
        shutil.copy(src / name, BUILD / 'model' / name)

    total = size(BUILD)
    if total > LIMIT:
        raise SystemExit(f'unzipped {mb(total)} is over the Lambda limit {mb(LIMIT)}')
    ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(BUILD.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(BUILD).as_posix())
    print(f'{ZIP.relative_to(ROOT)}: {mb(ZIP.stat().st_size)} zipped, {mb(total)} unzipped '
          f'(limit {mb(LIMIT)}, {mb(LIMIT - total)} to spare)')


VERIFY = r'''
import json, sys, zipfile, time
zipfile.ZipFile("/zip/graphrag-lambda.zip").extractall("/var/task/x"); sys.path.insert(0, "/var/task/x")
t = time.time(); import app
vec = app.embed(sys.argv[1]); print("embed ok in %.1fs" % (time.time() - t))
exp = json.load(open("/zip/expected.json"))
print("max abs diff vs fastembed:", max(abs(a - b) for a, b in zip(vec, exp)))
r = app.handler({"requestContext": {"http": {"method": "GET"}}}, None); print("GET status", r["statusCode"])
'''


def verify():
    from fastembed import TextEmbedding
    q = 'When is a data protection impact assessment required?'
    exp = [float(x) for x in next(iter(TextEmbedding('BAAI/bge-small-en-v1.5').query_embed([q])))]
    (DIST / 'expected.json').write_text(json.dumps(exp))
    graph = ROOT / 'data' / 'graph.json'
    cmd = ['docker', 'run', '--rm', '--platform', 'linux/amd64', '--entrypoint', 'python3',
           '-v', f'{DIST}:/zip:ro', '-v', f'{graph}:/data/graph.json:ro', '-e', 'GRAPH_JSON=/data/graph.json',
           'public.ecr.aws/lambda/python:3.12', '-c', VERIFY, q]
    subprocess.run(cmd, check=True)
    (DIST / 'expected.json').unlink()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true', help='test the zip inside the Lambda Python 3.12 image (Docker)')
    args = ap.parse_args()
    build()
    if args.verify:
        verify()
