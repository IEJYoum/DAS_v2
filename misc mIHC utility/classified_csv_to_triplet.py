"""Stack Sam-lab Classified_CSV files (one per ROI) into a DAS triplet keyed by slide_scene_ObjectNumber.

DAS's "format tabular data" cannot do this: these CSVs carry no slide_scene column, and the ingest
indexes rows by the R row-number column (""), not ObjectNumber, so a later index-matched import
(data editing -> import observations -> from prepared data) would pair cells by row number.
The index written here (<slide_scene>_<ObjectNumber>) matches CNN tree triplets, whose cellid is the
mask label (= CellProfiler ObjectNumber).

df   = every numeric measurement (marker mean intensities, Area), unchanged
obs  = slide_scene, ObjectNumber, class, and every *_func column, as strings
dfxy = DAPI_X/DAPI_Y from Location_Center_X/Y

Scenes are taken from a reference obs CSV (--scenes-from), e.g. a CNN tree triplet's obs, so the
new triplet covers exactly that triplet's ROIs. Any missing, ambiguous or malformed file stops the run.

    python "misc mIHC utility/classified_csv_to_triplet.py" --folder <Classified_CSV> \
        --scenes-from <stem>_obs.csv --out <folder> --stem <stem>
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controler import save_triplet  # noqa: E402

COORDS = ("Location_Center_X", "Location_Center_Y")


def scene_file(folder, scene):
    matches = [p for p in folder.glob("*.csv") if scene.lower() in p.stem.lower()]
    if len(matches) != 1:
        raise SystemExit(f"{scene}: expected exactly one CSV in {folder} naming it, found {[p.name for p in matches]}")
    return matches[0]


def read_scene(path, scene):
    frame = pd.read_csv(path)
    frame = frame.drop(columns=[c for c in frame.columns if str(c).startswith("Unnamed")])  # R row numbers
    missing = [c for c in ("ObjectNumber", "class", *COORDS) if c not in frame.columns]
    if missing:
        raise SystemExit(f"{path.name}: missing columns {missing}")
    if frame.ObjectNumber.duplicated().any() or frame.ObjectNumber.isna().any():
        raise SystemExit(f"{path.name}: ObjectNumber is not unique and complete")
    frame.index = (scene + "_" + frame.ObjectNumber.astype(int).astype(str)).to_numpy()  # unnamed index
    frame.insert(0, "slide_scene", scene)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, type=Path, help="folder of Classified_CSV files")
    ap.add_argument("--scenes-from", required=True, type=Path, help="obs CSV whose slide_scene values select ROIs")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stem", required=True)
    args = ap.parse_args()

    scenes = sorted(pd.read_csv(args.scenes_from, usecols=["slide_scene"], dtype=str).slide_scene.unique())
    parts = []
    for scene in scenes:
        path = scene_file(args.folder, scene)
        parts.append(read_scene(path, scene))
        print(f"{scene}: {len(parts[-1]):,} cells from {path.name}")
    table = pd.concat(parts, axis=0)
    if table.columns.tolist() != parts[0].columns.tolist():
        raise SystemExit("Classified_CSV files do not share one column layout")

    obs_cols = ["slide_scene", "ObjectNumber", "class"] + [c for c in table.columns if str(c).endswith("_func")]
    obs = table[obs_cols].astype(str)
    dfxy = table[list(COORDS)].set_axis(["DAPI_X", "DAPI_Y"], axis=1)
    df = table.drop(columns=obs_cols + list(COORDS))
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric or df.isna().any().any():
        raise SystemExit(f"df must be numeric and complete; non-numeric {non_numeric}, "
                         f"blank {df.columns[df.isna().any()].tolist()}")
    files = save_triplet(args.out, args.stem, df, obs, dfxy)
    print(f"{len(df):,} cells x {df.shape[1]} features from {len(scenes)} ROIs")
    print("class counts:\n" + obs["class"].value_counts().to_string())
    for kind, path in files.items():
        print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
