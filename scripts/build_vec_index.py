"""
Incremental Embedding Index Builder (.vec.npz)
Caches embeddings by (id, sha256) so re-running after adding 10 new cards
only calls the embedding API for those 10 cards.

Usage:
  EMBED_API_BASE=https://api.siliconflow.cn/v1 \
  EMBED_API_KEY=sk-xxx \
  EMBED_MODEL=BAAI/bge-m3 \
  python scripts/build_vec_index.py ./examples/sample_pack/kb_fact_guide.jsonl
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests


def embed_batch(api_base: str, api_key: str, model: str, texts: list[str]) -> list[list[float]]:
    for attempt in range(5):
        r = requests.post(
            f"{api_base.rstrip('/')}/embeddings",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "input": texts},
            timeout=45,
        )
        if r.status_code == 429:
            time.sleep(15 + attempt * 10)
            continue
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda x: x["index"])
        return [x["embedding"] for x in data]
    raise RuntimeError("Embedding API failed after retries")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/build_vec_index.py <path/to/kb.jsonl>")
        sys.exit(1)

    jsonl_path = Path(sys.argv[1]).resolve()
    out_npz = jsonl_path.with_suffix(".vec.npz")
    api_base = os.environ.get("EMBED_API_BASE", "").strip()
    api_key = os.environ.get("EMBED_API_KEY", "").strip()
    model = os.environ.get("EMBED_MODEL", "BAAI/bge-m3").strip()
    if not api_base or not api_key:
        raise RuntimeError("Please set EMBED_API_BASE and EMBED_API_KEY environment variables.")

    docs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cache: dict[str, tuple[str, np.ndarray]] = {}
    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=False)
        for cid, chash, vec in zip(z["ids"], z["hashes"], z["vectors"]):
            cache[str(cid)] = (str(chash), vec)

    ids, hashes, vecs, to_compute = [], [], [], []
    for i, d in enumerate(docs):
        cid = str(d["id"])
        txt = f"{d.get('title', '')}\n{d.get('text', '')}"[:1800]
        h = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        ids.append(cid)
        hashes.append(h)
        if cid in cache and cache[cid][0] == h:
            vecs.append(cache[cid][1])
        else:
            vecs.append(None)
            to_compute.append((i, txt))

    print(f"[{jsonl_path.name}] total={len(docs)} cached={len(docs) - len(to_compute)} new={len(to_compute)}")
    batch_size = 16
    for start in range(0, len(to_compute), batch_size):
        chunk = to_compute[start : start + batch_size]
        embs = embed_batch(api_base, api_key, model, [t for _, t in chunk])
        for (idx, _), emb in zip(chunk, embs):
            v = np.asarray(emb, dtype=np.float32)
            nrm = float(np.linalg.norm(v))
            vecs[idx] = (v / nrm) if nrm > 0 else v

    mat = np.stack(vecs, axis=0).astype(np.float32)
    np.savez_compressed(out_npz, ids=np.asarray(ids, dtype=str), hashes=np.asarray(hashes, dtype=str), vectors=mat)
    print(f"Saved {out_npz} shape={mat.shape}")


if __name__ == "__main__":
    main()
