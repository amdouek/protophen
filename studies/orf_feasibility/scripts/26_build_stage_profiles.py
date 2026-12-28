#!/usr/bin/env python
"""
Stage 26 (Addendum F): build per-construct consensus profiles for the upstream
correction stages, on exactly the wells and constructs stage 1 kept.

The JUMP ORF arm publishes a ladder of increasingly corrected profiles. Stage 6
used only the last rung. F2 needs all three on identical constructs and folds:

    featselect  named CellProfiler features, NOT batch corrected
    sphering    ZCA-whitened; column names are RETAINED but may no longer
                correspond to the measurement they name -- tested here
    harmony     what stage 6 used; features anonymised to X_1..X_722

Inclusion is not re-derived. The (Source, Plate, Well) triples kept by stage 1
are used verbatim, so any difference between stages is the correction and
nothing else.

Outputs (to --outdir):
    consensus_featselect.parquet
    consensus_sphering.parquet
    feature_map.csv        parsed compartment / measurement / channel per feature
    well_plate_map.csv     construct -> plate, for the F1 plate controls
    stage_log.json         well/construct counts and the rotation test

Run:
    python scripts/26_build_stage_profiles.py \
        --featselect data/raw/jump_orf_stages/featselect.parquet \
        --sphering   data/raw/jump_orf_stages/sphering.parquet \
        --wells      studies/orf_feasibility/results/dataset/wells_filtered.parquet \
        --outdir     studies/orf_feasibility/results/stages
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["Metadata_Source", "Metadata_Plate", "Metadata_Well"]

# The five Cell Painting stains. Channel is the last underscore-delimited token
# that matches one of these, because texture/correlation features append scale
# and bin suffixes after the channel name.
CHANNELS = ["DNA", "RNA", "AGP", "ER", "Mito", "Brightfield"]
COMPARTMENTS = ["Cells", "Cytoplasm", "Nuclei", "Image"]


def parse_feature(name: str) -> dict[str, str]:
    """Split a CellProfiler column into compartment / measurement / channel.

    Names look like:
        Cells_AreaShape_Compactness                  -> no channel
        Nuclei_Intensity_MeanIntensity_DNA           -> channel DNA
        Cytoplasm_Texture_Contrast_ER_3_01_256       -> channel ER
        Cells_Correlation_Correlation_AGP_DNA        -> two channels
        Cells_Granularity_5_Mito                     -> channel Mito
    """
    parts = name.split("_")
    compartment = parts[0] if parts and parts[0] in COMPARTMENTS else "other"
    measurement = parts[1] if len(parts) > 1 else "other"

    found = [p for p in parts if p in CHANNELS]
    if not found:
        channel = "none"
    elif len(found) == 1:
        channel = found[0]
    else:
        # Correlation features span a pair; label them by the pair, sorted so
        # that AGP_DNA and DNA_AGP do not become two different groups.
        channel = "+".join(sorted(set(found)))
    return {"feature": name, "compartment": compartment,
            "measurement": measurement, "channel": channel}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--featselect", required=True, type=Path)
    p.add_argument("--sphering", required=True, type=Path)
    p.add_argument("--wells", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    log: dict[str, object] = {}

    # ---------------- the inclusion key from stage 1 ----------------
    keep = pd.read_parquet(a.wells, columns=KEY + ["Metadata_JCP2022"])
    print(f"stage-1 wells: {len(keep):,}  constructs: {keep['Metadata_JCP2022'].nunique():,}")
    log["stage1_wells"] = int(len(keep))
    log["stage1_constructs"] = int(keep["Metadata_JCP2022"].nunique())

    # construct -> plate map, for the F1 plate controls
    keep.to_csv(a.outdir / "well_plate_map.csv", index=False)

    key_index = pd.MultiIndex.from_frame(keep[KEY])

    stages = {}
    for stage, path in (("featselect", a.featselect), ("sphering", a.sphering)):
        print(f"\n=== {stage} ===")
        df = pd.read_parquet(path)
        feats = [c for c in df.columns if not c.startswith("Metadata_")]
        print(f"  loaded {len(df):,} wells x {len(feats)} features")

        before = len(df)
        df = df.set_index(pd.MultiIndex.from_frame(df[KEY]))
        df = df.loc[df.index.isin(key_index)]
        print(f"  matched stage-1 wells: {len(df):,} of {before:,}")
        log[f"{stage}_wells_matched"] = int(len(df))

        if len(df) != len(keep):
            print(f"  [warn] {len(keep) - len(df):,} stage-1 wells absent from {stage}")

        cons = df.groupby("Metadata_JCP2022", observed=True)[feats].median().reset_index()
        nan_frac = float(cons[feats].isna().to_numpy().mean())
        print(f"  consensus: {len(cons):,} constructs, NaN fraction {nan_frac:.6f}")
        log[f"{stage}_constructs"] = int(len(cons))
        log[f"{stage}_nan_fraction"] = nan_frac

        cons.to_parquet(a.outdir / f"consensus_{stage}.parquet", index=False)
        stages[stage] = (df, feats)

    # ---------------- is sphering a rotation? ----------------
    # The column names survive sphering. If sphering were a per-feature rescale
    # the two stages would correlate at |r| = 1 feature by feature and the names
    # would still mean what they say. If it mixes features, they do not.
    print("\n=== rotation test: do sphered columns still mean their names? ===")
    fs_df, feats = stages["featselect"]
    sp_df, _ = stages["sphering"]
    common = fs_df.index.intersection(sp_df.index)
    fs_a = fs_df.loc[common, feats].to_numpy(dtype=np.float64)
    sp_a = sp_df.loc[common, feats].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(0)
    pick = rng.choice(len(feats), size=min(200, len(feats)), replace=False)
    cors = []
    for j in pick:
        x, y = fs_a[:, j], sp_a[:, j]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() > 100 and x[m].std() > 0 and y[m].std() > 0:
            cors.append(abs(np.corrcoef(x[m], y[m])[0, 1]))
    cors = np.array(cors)
    log["sphering_same_name_abs_r_median"] = float(np.median(cors))
    log["sphering_same_name_abs_r_frac_above_0.9"] = float((cors > 0.9).mean())
    print(f"  |r| between same-named columns: median {np.median(cors):.3f}, "
          f"{(cors > 0.9).mean():.1%} above 0.9  (n={len(cors)} features)")
    if np.median(cors) < 0.9:
        print("  -> sphering MIXES features. Retained names are misleading;")
        print("     family stratification is valid on featselect only.")
    else:
        print("  -> sphering preserves per-feature identity.")

    # ---------------- feature name parse ----------------
    fmap = pd.DataFrame([parse_feature(f) for f in feats])
    fmap.to_csv(a.outdir / "feature_map.csv", index=False)
    print("\n=== feature families (featselect names) ===")
    for part in ("compartment", "measurement", "channel"):
        vc = fmap[part].value_counts()
        log[f"n_{part}_groups"] = int(len(vc))
        print(f"\n{part}:")
        for k, v in vc.items():
            print(f"    {k:22} {v:4d}")

    (a.outdir / "stage_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nWrote -> {a.outdir}")


if __name__ == "__main__":
    main()
