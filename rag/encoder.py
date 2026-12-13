"""Question embedding for the Lambda, without fastembed.

fastembed (used offline in ingest/ and bench/) pulls in Pillow, huggingface_hub, hf_xet and more, which push a zip
deployment past Lambda's 250 MB unzipped limit. What it does for BAAI/bge-small-en-v1.5 is short, and done here the
same way: tokenize (truncate at 512, add special tokens), run the ONNX model, take the first token (CLS), L2-normalize.
tests/test_v0.py::test_encoder_matches_fastembed checks the vectors are identical to fastembed's.

The model folder holds the files fastembed downloads (Qdrant/bge-small-en-v1.5-onnx-Q):
model_optimized.onnx, tokenizer.json, tokenizer_config.json, special_tokens_map.json, config.json.
"""
import json
from pathlib import Path

import numpy as np

MODEL_FILE = 'model_optimized.onnx'
FILES = (MODEL_FILE, 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'config.json')


class OnnxEncoder:
    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import AddedToken, Tokenizer

        d = Path(model_dir)
        cfg = json.loads((d / 'tokenizer_config.json').read_text(encoding='utf-8'))
        self.tokenizer = Tokenizer.from_file(str(d / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=min(int(cfg.get('model_max_length', 512)), 512))
        for tok in json.loads((d / 'special_tokens_map.json').read_text(encoding='utf-8')).values():
            self.tokenizer.add_special_tokens([AddedToken(**tok) if isinstance(tok, dict) else tok])
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(d / MODEL_FILE), sess_options=opts, providers=['CPUExecutionProvider'])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def embed(self, text):
        """One text -> list of 384 floats (unit length)."""
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        feed = {'input_ids': ids}
        if 'attention_mask' in self.inputs:
            feed['attention_mask'] = np.ones_like(ids)
        if 'token_type_ids' in self.inputs:
            feed['token_type_ids'] = np.zeros_like(ids)
        out = self.session.run(None, feed)[0]
        vec = out[0, 0] if out.ndim == 3 else out[0]
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        return [float(x) for x in vec]
