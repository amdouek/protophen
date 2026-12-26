#!/usr/bin/env python
"""
Stage 10: annotate constructs with the seven pre-specified GO classes (DEVIATIONS A3).

The class list was fixed in DEVIATIONS.md Addendum A3 *before* any annotation was
joined to any result, precisely so that the choice of classes cannot be steered
by the answer. This script only fetches and joins; it computes no statistics and
sees no model output. Stage 11 does the testing.

Annotations come from mygene.info (public, no key, no account). Only NCBI gene
IDs are sent -- no identifying information about the user or the project.

A note on what these annotations can support: GO is incomplete, biased toward
well-studied genes, and its evidence codes mix experiment with inference. An
enrichment computed on GO is a statement about annotation as much as about
biology. Stage 11 treats it accordingly.

Outputs (to --outdir):
    annotations.csv     one row per construct, one boolean column per class
    annotation_log.json coverage and class sizes

Run:
    python scripts/10_annotate.py \
        --constructs studies/orf_feasibility/results/dataset/constructs.csv \
        --outdir studies/orf_feasibility/results/annotation
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Fixed in DEVIATIONS.md A3. Do not add, drop or reorder after seeing results.
CLASSES = {
    "membrane":        "GO:0016020",
    "extracellular":   "GO:0005576",
    "nucleus":         "GO:0005634",
    "mitochondrion":   "GO:0005739",
    "tf_dna_binding":  "GO:0003700",
    "kinase":          "GO:0016301",
    "cytoskeleton":    "GO:0005856",
}
MIN_CLASS_SIZE = 200          # below this, report as underpowered rather than test

MYGENE = "https://mygene.info/v3/query"
OBO_URL = "https://purl.obolibrary.org/obo/go/go-basic.obo"
BATCH = 500
SLEEP = 0.34


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--constructs", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--obo", type=Path, default=None,
                   help="go-basic.obo; downloaded to --outdir if absent")
    return p.parse_args()


# ---------------------------------------------------------------------------
# GO is a DAG and annotations are transitive: a gene annotated to
# GO:0004672 (protein kinase activity) *is* annotated to GO:0016301 (kinase
# activity). mygene returns direct annotations only, so without propagation
# every parent class here is silently undercounted -- and undercounted
# non-uniformly, since some branches are annotated more specifically than
# others. That is a bias in exactly the direction that would corrupt a class
# comparison, so we close the transitive closure over is_a and part_of before
# assigning membership.
# ---------------------------------------------------------------------------

def parse_obo(path: Path) -> dict[str, set[str]]:
    """term -> direct parents, over is_a and part_of. Obsolete terms dropped."""
    parents: dict[str, set[str]] = {}
    tid, par, obsolete, in_term = None, set(), False, False
    def flush():
        if tid and not obsolete:
            parents[tid] = set(par)
    with path.open() as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line == "[Term]":
                flush()
                tid, par, obsolete, in_term = None, set(), False, True
            elif line.startswith("[") and line != "[Term]":
                flush()
                tid, par, obsolete, in_term = None, set(), False, False
            elif in_term:
                if line.startswith("id: GO:"):
                    tid = line[4:].strip()
                elif line.startswith("is_a: GO:"):
                    par.add(line[6:].split("!")[0].strip())
                elif line.startswith("relationship: part_of GO:"):
                    par.add(line[len("relationship: part_of "):].split("!")[0].strip())
                elif line.startswith("is_obsolete: true"):
                    obsolete = True
    flush()
    return parents


def ancestors_of(term: str, parents: dict[str, set[str]], memo: dict) -> set[str]:
    if term in memo:
        return memo[term]
    memo[term] = set()                      # cycle guard
    acc = {term}
    for p in parents.get(term, ()):  # noqa: B007
        acc |= ancestors_of(p, parents, memo)
    memo[term] = acc
    return acc


def propagate(direct: set[str], parents: dict[str, set[str]], memo: dict) -> set[str]:
    out: set[str] = set()
    for t in direct:
        out |= ancestors_of(t, parents, memo)
    return out


def walk_go(node) -> set[str]:
    """mygene returns a dict, a list of dicts, or a dict of namespaces. Flatten to ids."""
    found: set[str] = set()
    if isinstance(node, dict):
        if "id" in node and isinstance(node["id"], str) and node["id"].startswith("GO:"):
            found.add(node["id"])
        for v in node.values():
            found |= walk_go(v)
    elif isinstance(node, list):
        for v in node:
            found |= walk_go(v)
    return found


def fetch(gene_ids: list[str], cache_dir: Path) -> dict[str, set[str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, set[str]] = {}
    batches = [gene_ids[i: i + BATCH] for i in range(0, len(gene_ids), BATCH)]
    for b, batch in enumerate(batches, 1):
        cf = cache_dir / f"batch_{b:04d}.json"
        if cf.exists():
            hits = json.loads(cf.read_text())
        else:
            r = requests.post(MYGENE, data={
                "q": ",".join(batch), "scopes": "entrezgene",
                "fields": "entrezgene,go.CC.id,go.MF.id,go.BP.id",
                "species": "human",
            }, timeout=120)
            r.raise_for_status()
            hits = r.json()
            cf.write_text(json.dumps(hits))
            time.sleep(SLEEP)
        for h in hits:
            if h.get("notfound"):
                continue
            gid = str(h.get("entrezgene") or h.get("query"))
            out.setdefault(gid, set())
            out[gid] |= walk_go(h.get("go", {}))
        print(f"  batch {b}/{len(batches)}  cumulative genes with GO: {len(out):,}", flush=True)
    return out


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    cache = args.cache or (args.outdir / "mygene_cache")

    con = pd.read_csv(args.constructs, dtype={"Metadata_NCBI_Gene_ID": "string"})
    con = con.dropna(subset=["Metadata_NCBI_Gene_ID"])
    con["gene_id"] = con["Metadata_NCBI_Gene_ID"].str.replace(r"\.0$", "", regex=True)
    uniq = sorted(con["gene_id"].unique())
    print(f"{len(con):,} constructs, {len(uniq):,} unique NCBI gene IDs")

    go = fetch(uniq, cache)
    print(f"GO terms retrieved for {len(go):,}/{len(uniq):,} genes "
          f"({len(go) / len(uniq) * 100:.1f}%)")

    obo = args.obo or (args.outdir / "go-basic.obo")
    if not obo.exists():
        print(f"downloading {OBO_URL}")
        obo.write_bytes(requests.get(OBO_URL, timeout=600).content)
    parents = parse_obo(obo)
    print(f"GO ontology: {len(parents):,} non-obsolete terms")

    memo: dict[str, set[str]] = {}
    n_direct = sum(len(v) for v in go.values())
    go = {g: propagate(t, parents, memo) for g, t in go.items()}
    n_prop = sum(len(v) for v in go.values())
    print(f"transitive closure: {n_direct:,} direct -> {n_prop:,} propagated "
          f"annotations ({n_prop / max(n_direct,1):.1f}x)")

    ann = con[["Metadata_JCP2022", "Metadata_Symbol", "gene_id"]].copy()
    ann["has_go"] = ann["gene_id"].map(lambda g: g in go and len(go[g]) > 0)
    ann["n_go_terms"] = ann["gene_id"].map(lambda g: len(go.get(g, ())))
    for name, term in CLASSES.items():
        ann[name] = ann["gene_id"].map(lambda g, t=term: t in go.get(g, ()))

    ann.to_csv(args.outdir / "annotations.csv", index=False)

    sizes = {k: int(ann[k].sum()) for k in CLASSES}
    log = {
        "n_constructs": int(len(ann)),
        "n_with_go": int(ann["has_go"].sum()),
        "pct_with_go": round(float(ann["has_go"].mean()) * 100, 2),
        "median_go_terms": int(np.median(ann["n_go_terms"])),
        "class_sizes": sizes,
        "min_class_size": MIN_CLASS_SIZE,
        "underpowered": [k for k, v in sizes.items() if v < MIN_CLASS_SIZE],
        "classes": CLASSES,
    }
    (args.outdir / "annotation_log.json").write_text(json.dumps(log, indent=2))

    print(f"\nGO coverage: {log['n_with_go']:,}/{log['n_constructs']:,} "
          f"({log['pct_with_go']}%)  median {log['median_go_terms']} terms")
    print("class sizes (of annotated constructs):")
    for k, v in sorted(sizes.items(), key=lambda kv: -kv[1]):
        flag = "  [UNDERPOWERED]" if v < MIN_CLASS_SIZE else ""
        print(f"  {k:16} {v:6,}  ({v / len(ann) * 100:5.1f}%){flag}")


if __name__ == "__main__":
    main()
