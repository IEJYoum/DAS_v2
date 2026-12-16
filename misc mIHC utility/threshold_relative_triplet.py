"""Threshold-relative marker values for a DAS triplet, from a Sam-lab study thresholds CSV.

Writes a triplet with the same index whose df holds, per thresholded marker,
    <marker>_log2gate = log2(value / threshold of that cell's slide_scene)
so 0 is the manual gate in every ROI, +1 is twice the threshold, -1 half. Values below
threshold * 2**floor (default -10) are clipped to the floor so the column stays finite
(zero intensities exist); the clipped count per marker is printed. obs = slide_scene, dfxy copied.
Import the columns into the working triplet with data editing -> import biomarkers.

The thresholds CSV is the study format: a "Markers" column, then one column per ROI named
<prefix>_<slide_scene> (e.g. Nuclei_001749ROI01). Every scene and every marker must be present.

    python "misc mIHC utility/threshold_relative_triplet.py" --folder <triplet folder> --stem <stem> \
        --thresholds <study thresholds csv> --out <folder> --out-stem <stem>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controler import save_triplet  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, type=Path)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--thresholds", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--out-stem", required=True)
    ap.add_argument("--floor", type=float, default=-10.0, help="log2 floor for values far below threshold")
    args = ap.parse_args()

    df = pd.read_csv(args.folder / f"{args.stem}_df.csv", index_col=0)
    obs = pd.read_csv(args.folder / f"{args.stem}_obs.csv", index_col=0, dtype=str)[["slide_scene"]]
    dfxy = pd.read_csv(args.folder / f"{args.stem}_dfxy.csv", index_col=0)
    if not (df.index.equals(obs.index) and df.index.equals(dfxy.index)):
        raise SystemExit("df, obs and dfxy indexes differ")

    th = pd.read_csv(args.thresholds)
    th = th.drop(columns=[c for c in th.columns if str(c).startswith("Unnamed")]).set_index("Markers")
    th.columns = [str(c).split("_", 1)[1] for c in th.columns]
    scenes = sorted(obs.slide_scene.unique())
    missing_scenes = [s for s in scenes if s not in th.columns]
    missing_markers = [m for m in th.index if m not in df.columns]
    if missing_scenes or missing_markers:
        raise SystemExit(f"thresholds lack scenes {missing_scenes}; df lacks markers {missing_markers}")
    if (th.loc[:, scenes] <= 0).any().any():
        raise SystemExit("thresholds must be positive")

    out = pd.DataFrame(index=df.index)
    for marker in th.index:
        thresh = obs.slide_scene.map(th.loc[marker, scenes]).astype(float)
        ratio = np.log2(df[marker].clip(lower=0) / thresh)
        clipped = int((ratio < args.floor).sum())
        out[f"{marker}_log2gate"] = ratio.clip(lower=args.floor)
        print(f"{marker}: median {out[f'{marker}_log2gate'].median():+.2f}, "
              f"above gate {(ratio >= 0).mean():.1%}, clipped at {args.floor:g}: {clipped}")
    if not np.isfinite(out.to_numpy()).all():
        raise AssertionError("non-finite log2gate values")
    files = save_triplet(args.out, args.out_stem, out, obs, dfxy)
    for kind, path in files.items():
        print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
