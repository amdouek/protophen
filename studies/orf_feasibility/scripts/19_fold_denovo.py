#!/usr/bin/env python
"""
19_fold_denovo.py — ESMFold structures for the de novo cohorts (Addendum E1).

Resumable: writes each structure as it is produced and skips any already on
disk, so repeated invocation continues where the last one stopped.

Scale follows the rule pre-specified in DEVIATIONS.md E1 ("Scale, decided
before results"): measured throughput on this hardware is ~1.86 s per 80 aa
design, which puts the full 12,000 Bits-to-Binders cohort at ~6.2 h in a single
uninterrupted run. That is not holdable here, so the pre-specified fallback is
taken: a random N_B2B designs at a fixed seed, plus all of ToxSynFilter.

pLDDT units: this transformers version emits pLDDT on a 0-1 scale, not 0-100.
The E1 gate of 70 is therefore applied as 0.70. Same threshold, different units.

Usage:
  19_fold_denovo.py <model_dir> <cohorts_csv> <out_dir> [--max-seconds S]
                    [--batch B] [--n-b2b N] [--seed S]
"""
import argparse, os, sys, time, json
import pandas as pd

SEED_DEFAULT = 0
N_B2B_DEFAULT = 3000  # sufficiency, not throughput — see E1-note (c)
PLDDT_GATE = 0.70  # E1 gate of "70", in this build's 0-1 units


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("cohorts_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--max-seconds", type=float, default=540.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--n-b2b", type=int, default=N_B2B_DEFAULT)
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    a = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    pdb_dir = os.path.join(a.out_dir, "pdb")
    os.makedirs(pdb_dir, exist_ok=True)
    conf_path = os.path.join(a.out_dir, "fold_confidence.csv")

    # ---- cohort selection (fixed, reproducible, independent of run order) ----
    d = pd.read_csv(a.cohorts_csv)
    tox = d[d.cohort == "ToxSynFilter"].copy()
    b2b = d[d.cohort == "BitsToBinders"].copy()
    if a.n_b2b < len(b2b):
        b2b = b2b.sample(n=a.n_b2b, random_state=a.seed)
    sel = pd.concat([tox, b2b], ignore_index=True)
    sel["id"] = sel["id"].astype(str)

    # Record which designs this invocation selected. The reported pLDDT gate
    # used --n-b2b 1000 --seed 1, preserved alongside as random1k_cohort.csv;
    # without a manifest the folded set is only recoverable by listing pdb/.
    sel.to_csv(os.path.join(a.out_dir, "cohort_selection.csv"), index=False)

    done = {f[:-4] for f in os.listdir(pdb_dir) if f.endswith(".pdb")}
    todo = sel[~sel.id.isin(done)].copy()
    print(f"selected {len(sel)} (ToxSyn {len(tox)}, B2B {len(b2b)}); "
          f"{len(done)} already folded; {len(todo)} to do", flush=True)
    if todo.empty:
        print("ALL DONE", flush=True)
        return 0

    # group equal lengths together so a batch is rectangular
    todo = todo.sort_values(["length", "id"]).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    # float32, not fp16. Half precision makes this build's pTM step fail:
    # compute_tm() does (weighted == max(weighted)).nonzero()[0], which is
    # empty once fp16 puts a NaN in `weighted`, so every design raises
    # IndexError before a structure is written. The safeguard against the
    # earlier out-of-memory crash is serialisation plus one instance at a
    # time, not precision. See E1-note (f).
    model = EsmForProteinFolding.from_pretrained(a.model_dir, dtype=torch.float32).eval()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(dev)
    model.trunk.set_chunk_size(64)
    print(f"model loaded on {dev}", flush=True)

    t_start = time.time()
    n_done = 0
    rows = []

    def flush_rows():
        if not rows:
            return
        df = pd.DataFrame(rows)
        hdr = not os.path.exists(conf_path)
        df.to_csv(conf_path, mode="a", header=hdr, index=False)
        rows.clear()

    i = 0
    while i < len(todo):
        if time.time() - t_start > a.max_seconds:
            print(f"time budget reached; {n_done} folded this run", flush=True)
            break
        chunk = todo.iloc[i:i + a.batch]
        # a batch must be one length; otherwise fall back to singles
        if chunk.length.nunique() != 1:
            chunk = todo.iloc[i:i + 1]
        seqs = chunk.sequence.tolist()
        ids = chunk.id.tolist()
        try:
            with torch.no_grad():
                inp = tok(seqs, return_tensors="pt", add_special_tokens=False)
                inp = {k: v.to(dev) for k, v in inp.items()}
                out = model(**inp)
            pdbs = model.output_to_pdb(out)
            plddt = out["plddt"].mean(dim=(1, 2)).tolist()
            ptm = out["ptm"]
            ptm = [float(ptm)] * len(ids) if ptm.ndim == 0 else [float(x) for x in ptm]
            for j, pid in enumerate(ids):
                with open(os.path.join(pdb_dir, f"{pid}.pdb"), "w") as fh:
                    fh.write(pdbs[j])
                rows.append(dict(id=pid, cohort=chunk.iloc[j].cohort,
                                 length=int(chunk.iloc[j].length),
                                 plddt=round(float(plddt[j]), 4),
                                 ptm=round(ptm[j], 4),
                                 passes_gate=bool(plddt[j] >= PLDDT_GATE)))
            n_done += len(ids)
            i += len(chunk)
        except Exception as e:
            if len(chunk) > 1:
                print(f"batch of {len(chunk)} failed ({type(e).__name__}); singles", flush=True)
                a.batch = 1
                continue
            print(f"FAILED {ids[0]}: {type(e).__name__}: {e}", flush=True)
            rows.append(dict(id=ids[0], cohort=chunk.iloc[0].cohort,
                             length=int(chunk.iloc[0].length),
                             plddt=float("nan"), ptm=float("nan"), passes_gate=False))
            i += 1
        if len(rows) >= 50:
            flush_rows()
            el = time.time() - t_start
            print(f"  {n_done} folded, {el:.0f}s, {el/max(n_done,1):.2f}s/design", flush=True)

    flush_rows()
    el = time.time() - t_start
    remaining = len(todo) - n_done
    print(f"run complete: {n_done} folded in {el:.0f}s "
          f"({el/max(n_done,1):.2f}s/design); {remaining} remaining", flush=True)

    with open(os.path.join(a.out_dir, "fold_log.json"), "w") as fh:
        json.dump(dict(selected=len(sel), n_b2b=int(len(b2b)), n_toxsyn=int(len(tox)),
                       seed=a.seed, device=dev, plddt_gate=PLDDT_GATE,
                       plddt_scale="0-1 (this transformers build)",
                       folded_this_run=n_done, remaining=remaining,
                       sec_per_design=round(el / max(n_done, 1), 3)), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
