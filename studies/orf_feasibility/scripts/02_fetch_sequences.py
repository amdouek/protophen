#!/usr/bin/env python
"""
Stage 2: fetch protein sequences for ORF constructs.

Resolves each construct's RefSeq transcript accession (Metadata_Transcript) to
its CDS translation via NCBI E-utilities, batching with epost + efetch.

We key on the transcript that was actually cloned rather than looking up a gene
symbol against UniProt, because 13,549 distinct transcripts collapse onto 12,597
symbols in this library -- symbol-keyed lookup silently merges isoforms and
returns a protein that was not the one expressed.

Caches every batch to --cachedir so the run is resumable and NCBI is queried once.

Outputs (to --outdir):
    sequences.csv     transcript -> protein sequence, length, status
    sequences.fasta   same, FASTA keyed by JCP2022 construct id (for MMseqs2)

Run:
    python scripts/02_fetch_sequences.py \
        --constructs studies/orf_feasibility/results/dataset/constructs.csv \
        --outdir studies/orf_feasibility/results/dataset
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

import pandas as pd
import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
# NCBI asks automated clients to identify themselves with a tool name.
# Deliberately generic: no personal contact details are sent.
TOOL = "protophen-orf-feasibility"
BATCH_SIZE = 150
SLEEP = 0.40  # stay under the 3 req/s unauthenticated limit

# Pre-registered length bounds (README.md section 3)
MIN_LEN, MAX_LEN = 50, 2000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--constructs", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--cachedir", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return p.parse_args()


def fetch_batch(accessions: list[str], session: requests.Session) -> str:
    """Fetch CDS translations for a batch of accessions. Returns FASTA text."""
    # epost puts the id list on the history server, avoiding a huge URL
    r = session.post(
        f"{EUTILS}/epost.fcgi",
        data={"db": "nuccore", "id": ",".join(accessions), "tool": TOOL},
        timeout=120,
    )
    r.raise_for_status()
    key = re.search(r"<QueryKey>(\d+)</QueryKey>", r.text)
    web = re.search(r"<WebEnv>(\S+)</WebEnv>", r.text)
    if not (key and web):
        raise RuntimeError(f"epost returned no history handle: {r.text[:300]}")

    time.sleep(SLEEP)
    r = session.post(
        f"{EUTILS}/efetch.fcgi",
        data={
            "db": "nuccore",
            "query_key": key.group(1),
            "WebEnv": web.group(1),
            "rettype": "fasta_cds_aa",
            "retmode": "text",
            "tool": TOOL,
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.text


def parse_fasta_cds_aa(text: str) -> dict[str, str]:
    """Parse fasta_cds_aa output into {transcript_accession: protein_sequence}.

    Headers look like:
      >lcl|NM_001160173.3_prot_NP_001153645.1_1 [gene=NAT1] [protein=...] ...
    We take the first CDS seen per transcript; ORF constructs are single-CDS.
    """
    out: dict[str, str] = {}
    acc, chunks = None, []

    def flush() -> None:
        if acc and chunks:
            out.setdefault(acc, "".join(chunks))

    for line in text.splitlines():
        if line.startswith(">"):
            flush()
            chunks = []
            m = re.match(r">lcl\|(\S+?)_prot_", line)
            acc = m.group(1) if m else None
        elif acc:
            chunks.append(line.strip())
    flush()
    return out


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    cachedir = args.cachedir or (args.outdir / "ncbi_cache")
    cachedir.mkdir(parents=True, exist_ok=True)

    constructs = pd.read_csv(args.constructs)
    accessions = sorted(constructs["Metadata_Transcript"].astype(str).unique())
    print(f"{len(constructs):,} constructs -> {len(accessions):,} unique transcripts")

    batches = [
        accessions[i : i + args.batch_size]
        for i in range(0, len(accessions), args.batch_size)
    ]
    print(f"Fetching in {len(batches)} batches of <= {args.batch_size}")

    seqs: dict[str, str] = {}
    session = requests.Session()

    for i, batch in enumerate(batches, 1):
        tag = hashlib.sha1("|".join(batch).encode()).hexdigest()[:16]
        cache_file = cachedir / f"{tag}.fasta"

        if cache_file.exists():
            text = cache_file.read_text()
            src = "cache"
        else:
            for attempt in range(1, 4):
                try:
                    text = fetch_batch(batch, session)
                    break
                except Exception as exc:  # noqa: BLE001
                    wait = 5 * attempt
                    print(f"  batch {i}: attempt {attempt} failed ({exc}); retry in {wait}s")
                    time.sleep(wait)
            else:
                print(f"  batch {i}: FAILED after 3 attempts, skipping")
                continue
            cache_file.write_text(text)
            src = "ncbi"
            time.sleep(SLEEP)

        got = parse_fasta_cds_aa(text)
        seqs.update(got)
        print(f"  batch {i:3}/{len(batches)}  {len(got):4} seqs  [{src}]  total={len(seqs):,}")

    # ------------------------------------------------------------------
    # Assemble, apply length filter
    # ------------------------------------------------------------------
    constructs["sequence"] = constructs["Metadata_Transcript"].astype(str).map(seqs)
    constructs["seq_length"] = constructs["sequence"].str.len()

    missing = constructs["sequence"].isna().sum()
    print(f"\nResolved {len(constructs) - missing:,}/{len(constructs):,} constructs "
          f"({missing:,} unresolved)")

    ok = constructs["sequence"].notna()
    # strip terminal stop if present, then re-measure
    constructs.loc[ok, "sequence"] = constructs.loc[ok, "sequence"].str.rstrip("*")
    constructs.loc[ok, "seq_length"] = constructs.loc[ok, "sequence"].str.len()

    has_x = constructs.loc[ok, "sequence"].str.contains(r"[^ACDEFGHIKLMNPQRSTVWY]", regex=True)
    print(f"  sequences with non-standard residues: {int(has_x.sum()):,}")

    in_range = ok & constructs["seq_length"].between(MIN_LEN, MAX_LEN)
    print(f"  within length {MIN_LEN}-{MAX_LEN} aa: {int(in_range.sum()):,} "
          f"(dropped {int((ok & ~in_range).sum()):,})")

    constructs["passes_qc"] = in_range
    constructs.to_csv(args.outdir / "sequences.csv", index=False)

    final = constructs[in_range]
    fasta_path = args.outdir / "sequences.fasta"
    with fasta_path.open("w") as fh:
        for row in final.itertuples():
            fh.write(f">{row.Metadata_JCP2022}\n{row.sequence}\n")

    print(f"\nWrote {len(final):,} sequences to {fasta_path}")
    print(f"  length: median={final.seq_length.median():.0f} "
          f"min={final.seq_length.min():.0f} max={final.seq_length.max():.0f}")


if __name__ == "__main__":
    main()
