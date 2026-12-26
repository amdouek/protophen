#!/usr/bin/env python
"""
Stage 9: residue-level attention probe (DEVIATIONS A2) -- the Protify orthogonality test.

Protify (bioRxiv Nov 2026) reports mean-pooled pLM probes collapsing under
homology control (R^2 0.039) while a residue-level transformer probe recovers
R^2 0.248. Our pooled ridge probe did *not* collapse. Two readings are possible:
our signal is the same information Protify's residue probe recovers, or it is a
different, pooling-robust quantity. This script distinguishes them.

It is an orthogonality test, not a bid for a better model. The architecture, the
schedule and the budget were fixed in DEVIATIONS.md Addendum A2 *before* any of
this was trained. If the probe underperforms ridge, that is the reported result;
we are not permitted to search architectures until it wins.

Design
------
  * Pooling is the only thing that differs from the ridge arm. Same ESM-2 650M
    final layer, same constructs, same fold assignments, same targets.
  * Single-head additive attention: project residues to d_model, score each
    residue with a learned query, masked softmax, weighted sum, linear head.
  * Early stopping on a *cluster-disjoint* inner validation fold (fold (f+1)%5),
    so the probe trains on 3 folds where ridge had 4. To keep the comparison
    honest a `ridge_matched` arm is refit on those same 3 folds.
  * Shuffled-label control refit on the identical split, as everywhere else.
  * Metrics computed on raw (unstandardised) consensus profiles, so retrieval
    numbers are directly comparable with stage 6.

Outputs (to --outdir): probe_results.csv, probe_log.json, per_construct_ranks.csv

Run:
    python scripts/09_attention_probe.py \
        --residues studies/orf_feasibility/results/residues \
        --consensus studies/orf_feasibility/results/dataset/consensus.parquet \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --pooled studies/orf_feasibility/results/representations/esm2_mean.npz \
        --outdir studies/orf_feasibility/results/probe
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

# --- fixed in DEVIATIONS.md A2, before training ---
D_MODEL = 256
LR = 1e-3
WEIGHT_DECAY = 0.01
BATCH = 32
MAX_EPOCHS = 20
PATIENCE = 4
DROPOUT = 0.1
ALPHA_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--residues", required=True, type=Path)
    p.add_argument("--consensus", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--pooled", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--regimes", nargs="+", default=["homology"],
                   choices=["homology", "random"])
    p.add_argument("--folds", nargs="+", type=int, default=None)
    p.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-shuffled", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# metrics (identical definitions to stage 6)
# ---------------------------------------------------------------------------

def per_construct_ranks(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    p = pred / np.linalg.norm(pred, axis=1, keepdims=True).clip(min=1e-12)
    t = true / np.linalg.norm(true, axis=1, keepdims=True).clip(min=1e-12)
    sim = p @ t.T
    return (sim > np.diag(sim)[:, None]).sum(axis=1) + 1


def all_metrics(pred: np.ndarray, true: np.ndarray, train_mean: np.ndarray) -> dict:
    ranks = per_construct_ranks(pred, true)
    n = len(ranks)
    ss_res = ((true - pred) ** 2).sum(axis=0)
    ss_tot = ((true - train_mean) ** 2).sum(axis=0).clip(min=1e-12)
    r2 = 1.0 - ss_res / ss_tot
    return {
        "n_test": n,
        "top1": float((ranks == 1).mean()),
        "top10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "median_rank": float(np.median(ranks)),
        "rank_pct": float(np.mean(ranks / n)),
        "top1_chance": 1.0 / n,
        "r2_mean": float(r2.mean()),
        "r2_median": float(np.median(r2)),
        "r2_p90": float(np.percentile(r2, 90)),
        "r2_frac_positive": float((r2 > 0).mean()),
    }, ranks


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def build_model(dim_in: int, dim_out: int, d_model: int, dropout: float):
    import torch
    import torch.nn as nn

    class AttentionProbe(nn.Module):
        """Project residues, score each with a learned query, pool, predict."""

        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(dim_in, d_model), nn.GELU(), nn.Dropout(dropout)
            )
            self.score = nn.Linear(d_model, 1)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, dim_out)

        def forward(self, x, mask):           # x (B,L,D) ; mask (B,L) bool
            h = self.proj(x)
            s = self.score(h).squeeze(-1)
            s = s.masked_fill(~mask, float("-inf"))
            w = torch.softmax(s, dim=1).unsqueeze(-1)
            return self.head(self.norm((h * w).sum(1)))

    return AttentionProbe()


class ResidueBatcher:
    """Yields padded minibatches straight off the fp16 memmap."""

    def __init__(self, mm, lengths, rows, Y, batch, rng, shuffle=True):
        self.mm, self.lengths, self.rows = mm, lengths, rows
        self.Y, self.batch, self.rng, self.shuffle = Y, batch, rng, shuffle

    def __len__(self) -> int:
        return int(np.ceil(len(self.rows) / self.batch))

    def __iter__(self):
        idx = np.arange(len(self.rows))
        if self.shuffle:
            self.rng.shuffle(idx)
        else:
            # length-sorted: minimal padding, much less IO on the eval pass
            idx = idx[np.argsort(self.lengths[self.rows[idx]], kind="stable")]
        for s in range(0, len(idx), self.batch):
            sel = idx[s: s + self.batch]
            rows = self.rows[sel]
            L = int(self.lengths[rows].max())
            x = np.zeros((len(rows), L, self.mm.shape[2]), dtype=np.float32)
            m = np.zeros((len(rows), L), dtype=bool)
            for j, r in enumerate(rows):
                Lr = int(self.lengths[r])
                x[j, :Lr] = self.mm[r, :Lr]
                m[j, :Lr] = True
            yield x, m, self.Y[sel], sel


def train_probe(mm, lengths, rows_tr, Ytr, rows_va, Yva, dim_out, args, device, seed):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(mm.shape[2], dim_out, D_MODEL, DROPOUT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epochs)

    tr = ResidueBatcher(mm, lengths, rows_tr, Ytr, args.batch, rng, shuffle=True)
    va = ResidueBatcher(mm, lengths, rows_va, Yva, args.batch, rng, shuffle=False)

    best, best_state, bad = np.inf, None, 0
    for ep in range(1, args.max_epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, m, y, _ in tr:
            xb = torch.from_numpy(x).to(device)
            mb = torch.from_numpy(m).to(device)
            yb = torch.from_numpy(y).to(device)
            loss = torch.nn.functional.mse_loss(model(xb, mb), yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        vs, vn = 0.0, 0
        with torch.no_grad():
            for x, m, y, _ in va:
                xb = torch.from_numpy(x).to(device)
                mb = torch.from_numpy(m).to(device)
                yb = torch.from_numpy(y).to(device)
                vs += float(torch.nn.functional.mse_loss(model(xb, mb), yb,
                                                         reduction="sum").item())
                vn += y.size
        vloss = vs / max(vn, 1)
        print(f"    ep {ep:2}  train {tot / max(nb,1):.4f}  val {vloss:.5f}  "
              f"{time.time() - t0:5.0f}s", flush=True)

        if vloss < best - 1e-6:
            best, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"    early stop at epoch {ep}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


def predict(model, mm, lengths, rows, Y, args, device):
    import torch
    rng = np.random.default_rng(0)
    it = ResidueBatcher(mm, lengths, rows, Y, args.batch, rng, shuffle=False)
    out = np.zeros((len(rows), Y.shape[1]), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for x, m, _, sel in it:
            xb = torch.from_numpy(x).to(device)
            mb = torch.from_numpy(m).to(device)
            out[sel] = model(xb, mb).float().cpu().numpy()
    return out


def fit_ridge(Xtr, Ytr, Xte, rng):
    from sklearn.linear_model import Ridge
    n = len(Xtr)
    inner = rng.integers(0, 3, size=n)
    best_a, best_s = ALPHA_GRID[0], -np.inf
    for a in ALPHA_GRID:
        sc = []
        for k in range(3):
            t, v = inner != k, inner == k
            if v.sum() == 0 or t.sum() == 0:
                continue
            pv = Ridge(alpha=a).fit(Xtr[t], Ytr[t]).predict(Xtr[v])
            ss_res = ((Ytr[v] - pv) ** 2).sum()
            ss_tot = ((Ytr[v] - Ytr[t].mean(0)) ** 2).sum()
            sc.append(1.0 - ss_res / max(ss_tot, 1e-12))
        s = float(np.mean(sc)) if sc else -np.inf
        if s > best_s:
            best_a, best_s = a, s
    return Ridge(alpha=best_a).fit(Xtr, Ytr).predict(Xte), best_a


# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    import torch
    from sklearn.preprocessing import StandardScaler

    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"device: {device}")

    meta = np.load(args.residues / "residues_meta.npz", allow_pickle=True)
    res_ids = [str(i) for i in meta["ids"]]
    lengths = meta["lengths"].astype(np.int64)
    mm = np.load(args.residues / "residues.f16", mmap_mode="r")
    print(f"residues: {mm.shape} {mm.dtype}")

    consensus = pd.read_parquet(args.consensus)
    fcols = [c for c in consensus.columns if not c.startswith("Metadata_")]
    consensus = consensus.set_index("Metadata_JCP2022")
    splits = pd.read_csv(args.splits).set_index("Metadata_JCP2022")

    z = np.load(args.pooled, allow_pickle=True)
    pooled = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])

    ids = sorted(set(res_ids) & set(consensus.index) & set(splits.index) & set(pooled.index))
    print(f"analysis cohort: {len(ids):,} constructs x {len(fcols)} features")

    row_of = {i: r for r, i in enumerate(res_ids)}
    rows_all = np.array([row_of[i] for i in ids])
    Y = consensus.loc[ids, fcols].to_numpy(dtype=np.float32)
    P = pooled.loc[ids].to_numpy(dtype=np.float64)
    S = splits.loc[ids]
    rng = np.random.default_rng(args.seed)

    out_rows, rank_frames = [], []

    for regime in args.regimes:
        col = f"{regime}_fold"
        all_folds = sorted(S[col].unique())
        folds = args.folds if args.folds else all_folds
        for f in folds:
            inner_f = all_folds[(all_folds.index(f) + 1) % len(all_folds)]
            te = (S[col] == f).to_numpy()
            va = (S[col] == inner_f).to_numpy()
            tr = ~(te | va)
            te_ids = [ids[i] for i in np.flatnonzero(te)]
            print(f"\n=== {regime} fold {f} | train {tr.sum():,} "
                  f"inner-val {va.sum():,} test {te.sum():,} ===")

            # targets standardised on train only; metrics computed back in raw space
            mu, sd = Y[tr].mean(0), Y[tr].std(0).clip(min=1e-8)
            Ys = (Y - mu) / sd
            train_mean = Y[tr].mean(0)

            def record(arm, pred_raw, extra=None):
                m, ranks = all_metrics(pred_raw, Y[te], train_mean)
                m.update({"regime": regime, "fold": int(f), "arm": arm,
                          "n_train": int(tr.sum())})
                if extra:
                    m.update(extra)
                out_rows.append(m)
                rank_frames.append(pd.DataFrame({
                    "Metadata_JCP2022": te_ids, "regime": regime, "fold": int(f),
                    "arm": arm, "rank": ranks, "n_test": int(te.sum()),
                    "rank_pct": ranks / int(te.sum())}))
                print(f"  [{arm:18}] top1={m['top1']:.4f} ({m['top1']/m['top1_chance']:5.1f}x)  "
                      f"rank_pct={m['rank_pct']:.4f}  r2_med={m['r2_median']:+.4f}")

            # --- attention probe ---
            model, vbest = train_probe(mm, lengths, rows_all[tr], Ys[tr],
                                       rows_all[va], Ys[va], Y.shape[1],
                                       args, device, args.seed + f)
            pred = predict(model, mm, lengths, rows_all[te], Ys[te], args, device)
            record("attention", pred * sd + mu, {"val_mse": vbest})

            # --- ridge on mean-pooled ESM-2, refit on the identical 3 folds ---
            sc = StandardScaler().fit(P[tr])
            pr, alpha = fit_ridge(sc.transform(P[tr]), Y[tr].astype(np.float64),
                                  sc.transform(P[te]), rng)
            record("ridge_matched", pr, {"alpha": alpha})

            # --- floor ---
            record("global_mean", np.repeat(train_mean[None, :], te.sum(), axis=0))

            # --- shuffled-label control for the probe ---
            if not args.skip_shuffled:
                perm = rng.permutation(int(tr.sum()))
                model_s, _ = train_probe(mm, lengths, rows_all[tr], Ys[tr][perm],
                                         rows_all[va], Ys[va], Y.shape[1],
                                         args, device, args.seed + 100 + f)
                pred_s = predict(model_s, mm, lengths, rows_all[te], Ys[te], args, device)
                record("attention__shuffled", pred_s * sd + mu)

            pd.DataFrame(out_rows).to_csv(args.outdir / "probe_results.csv", index=False)
            pd.concat(rank_frames, ignore_index=True).to_csv(
                args.outdir / "per_construct_ranks.csv", index=False)

    res = pd.DataFrame(out_rows)
    res.to_csv(args.outdir / "probe_results.csv", index=False)
    summ = (res.groupby(["regime", "arm"])
               [["top1", "top10", "mrr", "rank_pct", "r2_mean", "r2_median", "r2_p90"]]
               .mean().reset_index())
    summ.to_csv(args.outdir / "probe_summary.csv", index=False)
    (args.outdir / "probe_log.json").write_text(json.dumps({
        "d_model": D_MODEL, "lr": LR, "weight_decay": WEIGHT_DECAY,
        "batch": args.batch, "max_epochs": args.max_epochs, "patience": PATIENCE,
        "dropout": DROPOUT, "cap": int(meta["cap"]), "n_constructs": len(ids),
        "regimes": args.regimes, "seed": args.seed,
    }, indent=2))
    print("\n" + summ.to_string(index=False))


if __name__ == "__main__":
    main()
