"""Cache frozen MiniLM vectors, with exact token-ID chunking for long text."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("title", "description", "combined")
MODES = ("truncate", "chunk", "length_weighted")


def encode(features, cache, checkpoint):
    payload = features[list(FIELDS)].to_json(orient="records", force_ascii=False)
    source_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    digest = sha256((checkpoint + source_hash + payload).encode()).hexdigest()
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{digest}.npz"
    if not target.is_file():
        with TemporaryDirectory(prefix="hybrid-encoder-", dir=cache) as working:
            request = Path(working) / "verified_text.json"
            request.write_text(payload, encoding="utf-8")
            temporary = Path(working) / "vectors.npz"
            subprocess.run([sys.executable, str(Path(__file__).resolve()), str(request), str(temporary)],
                           cwd=ROOT, check=True)
            temporary.replace(target)
    with np.load(target, allow_pickle=False) as results:
        return {name: pd.DataFrame(results[name], index=features.index) if results[name].ndim == 2
                else pd.Series(results[name], index=features.index) for name in results.files}


def unit(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


def encode_texts(rows):
    import torch

    sys.path.insert(0, str(ROOT / "machine-learning"))
    from subset_experiment import MODEL_CACHE, frozen_encoder

    torch.set_num_threads(4)
    encoder = frozen_encoder(MODEL_CACHE)
    model = encoder._load_model()
    tokenizer = model.tokenizer
    max_tokens = encoder.embedding_config["max_sequence_length"]
    dimension = encoder.embedding_config["embedding_dimension"]
    special = tokenizer.num_special_tokens_to_add(pair=False)
    limit = max_tokens - special
    probe = "tokenization check"
    if (special != 2 or tokenizer(probe)["input_ids"] !=
            [tokenizer.cls_token_id, *tokenizer(probe, add_special_tokens=False)["input_ids"], tokenizer.sep_token_id]):
        raise ValueError("Pinned MiniLM tokenizer must apply single-sequence BERT boundary tokens.")
    output = {}
    for field in FIELDS:
        text = rows[field]
        present = text.ne("").to_numpy()
        codes, unique = pd.factorize(text.loc[present], sort=False)
        texts = unique.tolist()
        embeddings, lengths = encoder.encode_texts(texts)
        tokens_seen = np.zeros(len(rows), dtype=np.int64)
        tokens_seen[present] = lengths[codes]
        output[f"{field}:tokens"] = tokens_seen
        strategies = {strategy: embeddings.copy() for strategy in MODES}
        long = np.flatnonzero(lengths > max_tokens) if field != "title" else np.array([], dtype=int)
        windows, owners, weights = [], [], []
        for location in long:
            ids = tokenizer(texts[location], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            for start in range(0, len(ids), limit):
                pieces = ids[start:start + limit]
                windows.append({"input_ids": [tokenizer.cls_token_id, *pieces, tokenizer.sep_token_id]})
                owners.append(location)
                weights.append(len(pieces))
        if windows:
            encoded = []
            for start in range(0, len(windows), 32):
                batch = tokenizer.pad(windows[start:start + 32], padding=True, return_tensors="pt")
                if batch["input_ids"].shape[1] > max_tokens:
                    raise AssertionError("MiniLM chunk exceeded the special-token-inclusive limit.")
                with torch.inference_mode():
                    pooled = model(dict(batch))["sentence_embedding"]
                encoded.append(pooled.detach().cpu().numpy().astype(np.float32))
            vectors = unit(np.vstack(encoded))
            owner = np.asarray(owners)
            weight = np.asarray(weights)
            for location in long:
                group = owner == location
                strategies["chunk"][location] = vectors[group].mean(axis=0)
                strategies["length_weighted"][location] = np.average(vectors[group], axis=0, weights=weight[group])
        for strategy, values in strategies.items():
            matrix = np.zeros((len(rows), dimension), dtype="float32")
            matrix[present] = unit(values)[codes]
            output[f"{field}:{strategy}"] = matrix
    return output


if __name__ == "__main__":
    request, output = map(Path, sys.argv[1:])
    texts = pd.DataFrame(json.loads(request.read_text(encoding="utf-8")), columns=FIELDS)
    np.savez_compressed(output, **encode_texts(texts))
