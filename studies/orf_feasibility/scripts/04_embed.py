#!/usr/bin/env python
"""
Stage 4: compute protein representations.

Produces every representation in the pre-registered ladder (README.md section 7)
except the residue-level attention arm, which is only run if pooled ESM-2 shows
signal:

    length        1-d    protein length (detects trivial length confounding)
    aa_comp      20-d    amino-acid composition
    physchem     ~19-d   scalar physicochemical descriptors
    esm2_mean  1280-d    ESM-2 650M, mean-pooled over residues
    esm2_meanvar 2560-d  ESM-2 650M, mean + variance pooled

Dipeptide composition is deliberately excluded: 400 bins over ~99 observed
dipeptides in a typical protein is near-pure noise, and in the original
ProToPhen fusion it was concatenated unscaled onto a dense 1280-d block.

Outputs (to --outdir): one <name>.npz per representation, each holding
`ids` (JCP2022, aligned) and `X` (float32 matrix).

Run:
    python scripts/04_embed.py \
        --sequences studies/orf_feasibility/results/dataset/sequences.csv \
        --outdir studies/orf_feasibility/results/representations
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

AAS = "ACDEFGHIKLMNPQRSTVWY"

# Kyte-Doolittle hydropathy
KD = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
# average residue masses (Da), monoisotopic-ish averages
MW = {
    "A": 71.08, "R": 156.19, "N": 114.10, "D": 115.09, "C": 103.14, "Q": 128.13,
    "E": 129.12, "G": 57.05, "H": 137.14, "I": 113.16, "L": 113.16, "K": 128.17,
    "M": 131.19, "F": 147.18, "P": 97.12, "S": 87.08, "T": 101.10, "W": 186.21,
    "Y": 163.18, "V": 99.13,
}
# Chou-Fasman propensities
HELIX = set("VIYFWL")
SHEET = set("EMALK")
TURN = set("NPGS")
CHARGED_POS, CHARGED_NEG = set("KRH"), set("DE")
PKA = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07, "H": 6.00, "K": 10.53, "R": 12.48}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sequences", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--esm-model", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--max-tokens", type=int, default=8192,
                   help="token budget per batch; lower if memory-constrained")
    p.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    p.add_argument("--skip-esm", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Cheap representations
# ---------------------------------------------------------------------------

def charge_at_ph(seq: str, ph: float = 7.0) -> float:
    c = Counter(seq)
    pos = 1.0 / (1.0 + 10 ** (ph - 9.69))  # N-terminus
    for aa in ("K", "R", "H"):
        pos += c[aa] / (1.0 + 10 ** (ph - PKA[aa]))
    neg = 1.0 / (1.0 + 10 ** (2.34 - ph))  # C-terminus
    for aa in ("D", "E", "C", "Y"):
        neg += c[aa] / (1.0 + 10 ** (PKA[aa] - ph))
    return pos - neg


def isoelectric_point(seq: str) -> float:
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if charge_at_ph(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def physchem_vector(seq: str) -> np.ndarray:
    n = len(seq)
    c = Counter(seq)
    frac = {a: c[a] / n for a in AAS}
    mw = sum(MW.get(a, 110.0) for a in seq) + 18.02
    gravy = sum(KD.get(a, 0.0) for a in seq) / n
    aromatic = sum(frac[a] for a in "FWY")
    pos = sum(frac[a] for a in CHARGED_POS)
    neg = sum(frac[a] for a in CHARGED_NEG)
    helix = sum(frac[a] for a in AAS if a in HELIX)
    sheet = sum(frac[a] for a in AAS if a in SHEET)
    turn = sum(frac[a] for a in AAS if a in TURN)
    aliphatic = (frac["A"] + 2.9 * frac["V"] + 3.9 * (frac["I"] + frac["L"])) * 100
    p = np.array([frac[a] for a in AAS if frac[a] > 0])
    entropy = float(-(p * np.log2(p)).sum())
    return np.array([
        n, math.log10(n), mw, math.log10(mw), isoelectric_point(seq),
        charge_at_ph(seq, 7.0), charge_at_ph(seq, 7.0) / n, gravy, aromatic,
        pos, neg, pos - neg, pos + neg, helix, sheet, turn, aliphatic, entropy,
        frac["C"], frac["G"], frac["P"],
    ], dtype=np.float32)


def aa_composition(seq: str) -> np.ndarray:
    c = Counter(seq)
    n = len(seq)
    return np.array([c[a] / n for a in AAS], dtype=np.float32)


# ---------------------------------------------------------------------------
# ESM-2
# ---------------------------------------------------------------------------

def embed_esm(
    ids: list[str], seqs: list[str], model_name: str, max_tokens: int, device_str: str | None
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device_str is None:
        device_str = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    device = torch.device(device_str)
    print(f"  device: {device}")

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    dim = model.config.hidden_size
    print(f"  {model_name}: hidden_size={dim}")

    means = np.zeros((len(seqs), dim), dtype=np.float32)
    varis = np.zeros((len(seqs), dim), dtype=np.float32)

    # sort by length so batches pad minimally; restore order on write
    order = np.argsort([len(s) for s in seqs])
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = len(seqs[i]) + 2
        if cur and (max(cur_max, L) * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)

    print(f"  {len(batches):,} batches over {len(seqs):,} sequences")
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for b, idxs in enumerate(batches, 1):
            batch_seqs = [seqs[i] for i in idxs]
            enc = tok(batch_seqs, return_tensors="pt", padding=True, truncation=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state  # (B, L, D)

            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0  # drop <cls>
            lengths = mask.sum(1) - 1
            for j in range(mask.shape[0]):  # drop <eos>
                mask[j, int(lengths[j]) + 1] = 0
            m = mask.unsqueeze(-1).to(out.dtype)

            n_res = m.sum(1).clamp(min=1)
            mu = (out * m).sum(1) / n_res
            var = ((out - mu.unsqueeze(1)) ** 2 * m).sum(1) / n_res

            means[idxs] = mu.float().cpu().numpy()
            varis[idxs] = var.float().cpu().numpy()

            done += len(idxs)
            if b % 25 == 0 or b == len(batches):
                el = time.time() - t0
                print(f"    batch {b:5}/{len(batches)}  {done:6,}/{len(seqs):,}  "
                      f"{el:6.0f}s  eta {el / done * (len(seqs) - done):5.0f}s", flush=True)

    return means, varis


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.sequences)
    df = df[df["passes_qc"].fillna(False).astype(bool)].reset_index(drop=True)
    ids = df["Metadata_JCP2022"].astype(str).tolist()
    seqs = df["sequence"].astype(str).tolist()
    print(f"{len(seqs):,} sequences passing QC")

    def save(name: str, X: np.ndarray) -> None:
        np.savez_compressed(args.outdir / f"{name}.npz", ids=np.array(ids), X=X.astype(np.float32))
        print(f"  saved {name:14} shape={X.shape}")

    print("\nCheap representations:")
    save("length", np.array([[len(s)] for s in seqs], dtype=np.float32))
    save("aa_comp", np.vstack([aa_composition(s) for s in seqs]))
    save("physchem", np.vstack([physchem_vector(s) for s in seqs]))

    if not args.skip_esm:
        print("\nESM-2:")
        mu, var = embed_esm(ids, seqs, args.esm_model, args.max_tokens, args.device)
        save("esm2_mean", mu)
        save("esm2_meanvar", np.hstack([mu, var]))

    print(f"\nDone -> {args.outdir}")


if __name__ == "__main__":
    main()
