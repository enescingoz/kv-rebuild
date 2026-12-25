"""Build dense embeddings for stored messages."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .embed import make_embedder


def build_embeddings(store, *, embedder="hash", batch_size=256, roles=("user", "assistant", "document"),
                     model_path=None, progress=None, all_roles=False):
    emb = make_embedder(embedder, model_path=model_path)
    if all_roles:
        rows = store.conn.execute("SELECT id, text_sha FROM messages ORDER BY id").fetchall()
    else:
        marks = ",".join("?" for _ in roles)
        rows = store.conn.execute(
            f"SELECT id, text_sha FROM messages WHERE role IN ({marks}) ORDER BY id",
            tuple(roles),
        ).fetchall()
    t0 = perf_counter()
    model = getattr(emb, "name", str(embedder))
    dim = int(getattr(emb, "dim", 384))
    store.conn.execute("DELETE FROM embeddings WHERE model = ?", (model,))
    store.conn.commit()
    done = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        texts = [store.get_text(r["text_sha"]) for r in batch]
        vecs = np.asarray(emb.embed_many(texts), dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(batch):
            raise ValueError("Embedder returned wrong shape")
        dim = int(vecs.shape[1])
        recs = [
            (r["id"], vecs[i].astype("<f2").tobytes()) for i, r in enumerate(batch)
        ]
        store.put_embeddings(model, dim, recs)
        store.conn.commit()
        done += len(batch)
        if progress and (start // batch_size) % 10 == 0:
            progress(f"[embed] {done}/{len(rows)} messages")
    store.set_meta("embed_model", model)
    store.set_meta("embed_kind", "hash" if model.startswith("hash") else embedder)
    store.set_meta("embed_dim", str(dim))
    if hasattr(emb, "path"):
        store.set_meta("embed_model_path", str(emb.path))
    else:
        store.set_meta("embed_model_path", "")
    store.conn.commit()
    return {
        "model": model,
        "dim": dim,
        "messages": done,
        "seconds": round(perf_counter() - t0, 2),
    }
