#!/usr/bin/env python
"""
22_build_struct_inputs.py — FASTA inputs for the structural arm (Addendum E1).

Writes three files:
  orf_subset.fasta      the 4,000 ORF constructs of the structural reference set
  denovo_subset.fasta   all ToxSynFilter + 3,000 Bits-to-Binders (seed 0)
  struct_subset.csv     the construct/design ids, for the paired re-run of C1

Usage: 22_build_struct_inputs.py <study_root> <out_dir>
"""
import argparse, os, sys
import pandas as pd

SEED = 0
N_B2B = 3000


def read_fasta(path):
    seqs, name, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf)
                name, buf = line[1:], []
            else:
                buf.append(line)
    if name is not None:
        seqs[name] = "".join(buf)
    return seqs


def write_fasta(path, items):
    with open(path, "w") as fh:
        for k, v in items:
            fh.write(f">{k}\n")
            for i in range(0, len(v), 60):
                fh.write(v[i:i + 60] + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study_root")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    R = a.study_root
    os.makedirs(a.out_dir, exist_ok=True)

    # ---- ORF: the same 4,000 constructs the AFDB arm uses, so the two
    # structural routes remain comparable on identical constructs.
    sub = pd.read_csv(os.path.join(R, "results/structures/uniprot_map_subset.csv"))
    orf_ids = set(sub.Metadata_JCP2022.astype(str))
    orf_seqs = read_fasta(os.path.join(R, "results/dataset/sequences.fasta"))
    picked = [(k, v) for k, v in orf_seqs.items() if k in orf_ids]
    missing = len(orf_ids) - len(picked)
    write_fasta(os.path.join(a.out_dir, "orf_subset.fasta"), picked)
    print(f"ORF subset: {len(picked)} sequences ({missing} ids had no sequence)")

    # ---- de novo: all ToxSynFilter + 3,000 Bits-to-Binders at the fixed seed
    d = pd.read_csv(os.path.join(R, "results/denovo/denovo_cohorts.csv"))
    tox = d[d.cohort == "ToxSynFilter"]
    b2b = d[d.cohort == "BitsToBinders"].sample(n=N_B2B, random_state=SEED)
    sel = pd.concat([tox, b2b], ignore_index=True)
    dn_seqs = read_fasta(os.path.join(R, "results/denovo/denovo.fasta"))
    # denovo.fasta headers are "cohort|id"
    by_id = {h.split("|", 1)[1]: s for h, s in dn_seqs.items() if "|" in h}
    dn_picked = [(str(r.id), by_id[str(r.id)]) for _, r in sel.iterrows()
                 if str(r.id) in by_id]
    write_fasta(os.path.join(a.out_dir, "denovo_subset.fasta"), dn_picked)
    print(f"de novo subset: {len(dn_picked)} sequences "
          f"(ToxSyn {len(tox)}, B2B {len(b2b)})")

    rows = [dict(id=k, kind="orf") for k, _ in picked]
    rows += [dict(id=k, kind="denovo") for k, _ in dn_picked]
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "struct_subset.csv"), index=False)
    print(f"wrote struct_subset.csv ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
