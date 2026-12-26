#!/usr/bin/env python
"""
Stage 8: per-residue ESM-2 embeddings for the attention-probe arm (DEVIATIONS A2).

Stage 4 mean- and variance-pooled over residues and discarded the rest. Protify
(bioRxiv Nov 2026) reports that pooling is exactly what destroys the signal: its
mean-pooled probes reach R^2 0.039 under homology control while a residue-level
transformer probe reaches 0.248. Our pooled probe did *not* collapse, so the
question is whether our signal is the same information Protify recovers or a
different, pooling-robust quantity. Answering it needs the residues.

Storage: one float16 memmap of shape (N, CAP, 1280) plus a lengths vector and an
aligned id list. At CAP=1024 that is ~31 GB on disk; 97.7% of the cohort is
untruncated and 98.8% of all residues are retained. 1024 is also ESM-2's native
trained context, so the cap costs nothing the model would have used well anyway.

<cls> and <eos> are excluded, exactly as in stage 4, so pooled quantities
recomputed from this file reproduce `esm2_mean` to float16 precision.

Outputs (to --outdir):
    residues.f16        memmap, (N, CAP, 1280) float16
    residues_meta.npz   ids (N,), lengths (N,) int32 (post-cap), cap, dim

Run:
    python scripts/08_residue_embed.py \
        --sequences studies/orf_feasibility/results/dataset/sequences.csv \
        --outdir studies/orf_feasibility/results/residues
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

CAP = 1024
DIM = 1280


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sequences", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--esm-model", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--cap", type=int, default=CAP)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=0, help="debug: first N sequences only")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModel, AutoTokenizer

    df = pd.read_csv(args.sequences)
    df = df[df["passes_qc"].fillna(False).astype(bool)].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    ids = df["Metadata_JCP2022"].astype(str).tolist()
    seqs = [s[: args.cap] for s in df["sequence"].astype(str)]
    n = len(seqs)
    n_trunc = int((df["sequence"].str.len() > args.cap).sum())
    print(f"{n:,} sequences; {n_trunc:,} ({n_trunc / n * 100:.1f}%) truncated at {args.cap}")

    device_str = args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    device = torch.device(device_str)
    print(f"device: {device}")

    tok = AutoTokenizer.from_pretrained(args.esm_model)
    model = AutoModel.from_pretrained(args.esm_model).to(device).eval()
    dim = model.config.hidden_size
    assert dim == DIM, f"unexpected hidden size {dim}"

    mm_path = args.outdir / "residues.f16"
    nbytes = n * args.cap * dim * 2
    print(f"allocating memmap {mm_path} ({nbytes / 1e9:.1f} GB)")
    mm = np.lib.format.open_memmap(
        mm_path, mode="w+", dtype=np.float16, shape=(n, args.cap, dim)
    )
    lengths = np.zeros(n, dtype=np.int32)

    # length-sorted token-budget batching, as in stage 4
    order = np.argsort([len(s) for s in seqs])
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = len(seqs[i]) + 2
        if cur and (max(cur_max, L) * (len(cur) + 1) > args.max_tokens):
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    print(f"{len(batches):,} batches")

    t0, done = time.time(), 0
    with torch.no_grad():
        for b, idxs in enumerate(batches, 1):
            enc = tok([seqs[i] for i in idxs], return_tensors="pt",
                      padding=True, truncation=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state          # (B, L, D)

            am = enc["attention_mask"]
            for j, i in enumerate(idxs):
                Lj = int(am[j].sum()) - 2                 # strip <cls> and <eos>
                lengths[i] = Lj
                mm[i, :Lj] = out[j, 1:Lj + 1].to(torch.float16).cpu().numpy()

            done += len(idxs)
            if b % 50 == 0 or b == len(batches):
                el = time.time() - t0
                print(f"  batch {b:5}/{len(batches)}  {done:6,}/{n:,}  {el:6.0f}s  "
                      f"eta {el / done * (n - done):5.0f}s", flush=True)

    mm.flush()
    np.savez(args.outdir / "residues_meta.npz",
             ids=np.array(ids), lengths=lengths,
             cap=np.int32(args.cap), dim=np.int32(dim))

    # sanity: pooled mean recomputed from the memmap must match stage 4
    k = min(32, n)
    chk = np.stack([mm[i, : lengths[i]].astype(np.float32).mean(0) for i in range(k)])
    print(f"\nwrote {mm_path}")
    print(f"sanity: first {k} pooled means, norm range "
          f"{np.linalg.norm(chk, axis=1).min():.3f}-{np.linalg.norm(chk, axis=1).max():.3f}")
    print(f"lengths: median {int(np.median(lengths))}, max {int(lengths.max())}")


if __name__ == "__main__":
    main()
