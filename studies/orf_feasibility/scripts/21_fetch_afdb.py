#!/usr/bin/env python
"""
21_fetch_afdb.py — fetch AlphaFold DB structures by UniProt accession.

Resumable: skips accessions already on disk, so repeated invocation continues.
Modest concurrency (default 6) against a public endpoint; a 404 is recorded as
absent rather than retried, since many accessions simply have no AFDB model.

Sends accessions only. No user identity, no contact details.

Usage: 21_fetch_afdb.py <uniprot_map_csv> <out_dir> [--max-seconds S]
                        [--workers N] [--limit N]
"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests

BASE = "https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.pdb"
UA = "protophen-orf-feasibility/1.0"


def fetch_one(sess, acc, out_dir):
    path = os.path.join(out_dir, f"{acc}.pdb")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return acc, "cached"
    r = None
    # 429 is the server asking us to slow down, not a missing structure:
    # honour Retry-After and back off rather than burning the accession.
    for attempt in range(4):
        try:
            r = sess.get(BASE.format(acc=acc), timeout=60)
        except Exception as e:
            time.sleep(1.5 * (attempt + 1))
            if attempt == 3:
                return acc, f"error:{type(e).__name__}"
            continue
        if r.status_code != 429:
            break
        wait = float(r.headers.get("Retry-After", 2 * (attempt + 1)))
        time.sleep(min(wait, 10))
    if r is None:
        return acc, "error:no_response"
    if r.status_code == 404:
        return acc, "absent"
    if r.status_code != 200:
        return acc, f"http:{r.status_code}"
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(r.content)
    os.replace(tmp, path)
    return acc, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("uniprot_map_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--max-seconds", type=float, default=540.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    d = pd.read_csv(a.uniprot_map_csv)
    accs = sorted(d.uniprot.dropna().unique().tolist())

    absent_path = os.path.join(a.out_dir, "_absent.txt")
    absent = set()
    if os.path.exists(absent_path):
        absent = {l.strip() for l in open(absent_path) if l.strip()}

    have = {f[:-4] for f in os.listdir(a.out_dir) if f.endswith(".pdb")}
    todo = [x for x in accs if x not in have and x not in absent]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(accs)} accessions; {len(have)} on disk; {len(absent)} known-absent; "
          f"{len(todo)} to fetch", flush=True)
    if not todo:
        print("ALL DONE", flush=True)
        return 0

    sess = requests.Session()
    sess.headers.update({"User-Agent": UA})
    t0 = time.time()
    counts = {}
    new_absent = []
    done = 0

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {}
        it = iter(todo)
        # keep the pool topped up rather than submitting all at once,
        # so the time budget can stop work promptly
        for _ in range(a.workers * 4):
            try:
                acc = next(it)
            except StopIteration:
                break
            futs[ex.submit(fetch_one, sess, acc, a.out_dir)] = acc
        while futs:
            for fut in as_completed(list(futs), timeout=None):
                acc = futs.pop(fut)
                _, status = fut.result()
                counts[status] = counts.get(status, 0) + 1
                if status == "absent":
                    new_absent.append(acc)
                done += 1
                if done % 250 == 0:
                    el = time.time() - t0
                    print(f"  {done}/{len(todo)}  {el:.0f}s  {done/el:.1f}/s", flush=True)
                if time.time() - t0 < a.max_seconds:
                    try:
                        nxt = next(it)
                        futs[ex.submit(fetch_one, sess, nxt, a.out_dir)] = nxt
                    except StopIteration:
                        pass
                break

    if new_absent:
        with open(absent_path, "a") as fh:
            fh.write("\n".join(new_absent) + "\n")

    el = time.time() - t0
    print(f"\n{done} processed in {el:.0f}s ({done/max(el,1):.1f}/s)")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    remaining = len(todo) - done
    print(f"remaining: {remaining}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
