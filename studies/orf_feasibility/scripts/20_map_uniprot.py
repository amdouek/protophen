#!/usr/bin/env python
"""
20_map_uniprot.py — NCBI gene ID -> UniProt accession, for AlphaFold DB lookup.

Addendum E1 specified mapping ORF constructs to AFDB structures by MMseqs2
search against the AFDB sequence set, taking the best hit at >=95% identity and
>=90% coverage. That route needs the 5.18 GB bulk proteome tar, whose host
(ftp.ebi.ac.uk) delivers ~1.2 MB/s here and drops the connection repeatedly;
three attempts failed, one of them corrupted by concurrent resume.

The mechanism is therefore changed: map gene -> UniProt accession via
mygene.info, fetch those structures individually from alphafold.ebi.ac.uk
(which answers reliably), and then apply the SAME >=95% identity / >=90%
coverage check by aligning each AFDB entry's own sequence to our construct
sequence in 21_verify_structures.py. The acceptance threshold is unchanged, so
constructs whose AFDB structure is a different isoform are still excluded
rather than silently mismatched; only the lookup differs.

Sends gene IDs only. No user identity, no contact details.

Usage: 20_map_uniprot.py <constructs_csv> <out_csv> [--cache DIR]
"""
import argparse, json, os, sys, time
import pandas as pd
import requests

MYGENE = "https://mygene.info/v3/query"
BATCH = 500
UA = "protophen-orf-feasibility/1.0"


def fetch(gene_ids, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    todo = []
    for g in gene_ids:
        p = os.path.join(cache_dir, f"{g}.json")
        if os.path.exists(p):
            try:
                out[g] = json.load(open(p))
                continue
            except Exception:
                pass
        todo.append(g)
    print(f"{len(out)} cached, {len(todo)} to fetch", flush=True)

    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        for attempt in range(4):
            try:
                r = s.post(MYGENE, data={
                    "q": ",".join(str(x) for x in chunk),
                    "scopes": "entrezgene",
                    "fields": "uniprot,symbol",
                    "species": "human",
                }, timeout=120)
                r.raise_for_status()
                break
            except Exception as e:
                print(f"  batch {i//BATCH} attempt {attempt+1}: {e}", flush=True)
                time.sleep(5)
        else:
            continue
        for rec in r.json():
            g = str(rec.get("query"))
            prev = out.get(g)
            if prev and prev.get("uniprot"):
                continue
            out[g] = rec
            json.dump(rec, open(os.path.join(cache_dir, f"{g}.json"), "w"))
        print(f"  fetched {min(i+BATCH, len(todo))}/{len(todo)}", flush=True)
    return out


def pick_accession(rec):
    """Swiss-Prot preferred; TrEMBL only as a fallback. Returns (acc, source)."""
    if not rec:
        return None, "no_record"
    u = rec.get("uniprot") or {}
    if isinstance(u, list):
        u = u[0] if u else {}
    sp = u.get("Swiss-Prot")
    if sp:
        return (sp[0] if isinstance(sp, list) else sp), "swissprot"
    tr = u.get("TrEMBL")
    if tr:
        return (tr[0] if isinstance(tr, list) else tr), "trembl"
    return None, "no_uniprot"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("constructs_csv")
    ap.add_argument("out_csv")
    ap.add_argument("--cache", default="/tmp/mygene_uniprot_cache")
    a = ap.parse_args()

    d = pd.read_csv(a.constructs_csv)
    gene_ids = [str(int(g)) for g in d.Metadata_NCBI_Gene_ID.dropna().unique()]
    print(f"{len(d)} constructs, {len(gene_ids)} distinct gene IDs", flush=True)

    recs = fetch(gene_ids, a.cache)

    rows = []
    for _, r in d.iterrows():
        g = r.Metadata_NCBI_Gene_ID
        g = str(int(g)) if pd.notna(g) else None
        acc, src = pick_accession(recs.get(g)) if g else (None, "no_gene_id")
        rows.append(dict(Metadata_JCP2022=r.Metadata_JCP2022,
                         gene_id=g, symbol=r.Metadata_Symbol,
                         uniprot=acc, uniprot_source=src))
    out = pd.DataFrame(rows)
    out.to_csv(a.out_csv, index=False)

    n = len(out)
    print(f"\nmapped {out.uniprot.notna().sum()}/{n} "
          f"({100*out.uniprot.notna().mean():.1f}%)")
    print(out.uniprot_source.value_counts().to_string())
    print(f"distinct accessions: {out.uniprot.nunique()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
