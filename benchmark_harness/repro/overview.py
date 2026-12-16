"""Slide figure: our reproduction vs the published number, for every finished reproduction.

Reads the score / repro outputs on the share (nothing is recomputed) and writes
CLASSIFIER_PROJECT/benchmarks/results/reproduction_overview/{overview.png, overview.csv}.
    python repro/overview.py

v2 (2026-11-19): published ranges drawn as bands; run-to-run spread as error bars; CELESTA on the
full Schurch data shown under both strict and lineage-credit scoring (lineage + pooled is the
only scoring that reproduces the paper, see repro/celesta/paper/scoring_variants.txt); the
CELESTA bundled-region check is labelled a software check, not accuracy.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))
from harness.paths import RESULTS  # noqa: E402

REPRO = RESULTS.parent / "repro"
OUT = RESULTS / "reproduction_overview"
INK, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3"
OURS, ALT = "#2a78d6", "#eb6834"
FOOT = ("Not shown: Astir (Jackson 2020 IMC). The paper gives its accuracy only in a figure; our run's Unknown rate is "
        "2.0% vs the paper's 0.7%, still under investigation.")


def pooled_f1(by_group, method, exclude=()):
    g = pd.read_csv(by_group)
    g = g[(g.method == method) & (g.marker == "ALL") & (g.group != "ALL") & ~g.group.isin(exclude)]
    tp = g.recall * g.positives
    fp = tp / g.precision - tp
    fn = g.positives - tp
    return float(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()))


def rows():
    out = []

    def add(result, metric, ours, ref_lo, ref_hi, ref_label, sd=np.nan, note=""):
        out.append(dict(result=result, metric=metric, ours=ours, ours_sd=sd, note=note,
                        ref_lo=ref_lo, ref_hi=ref_hi, ref_label=ref_label))
    pb = RESULTS / "phenobic_extval" / "by_group.csv"
    if pb.is_file():
        add("PhenoBIC\nbreast TMAs, external validation", "pooled F1", pooled_f1(pb, "phenobic"), .88, .88, "paper")
    nb = RESULTS / "panm_gold_nimbus_q999" / "by_group.csv"
    if nb.is_file():
        ref = pooled_f1(nb, "nimbus_published", ["mibi_breast"])
        add("Nimbus\nPan-M gold, 4 subsets", "pooled F1", pooled_f1(nb, "nimbus_q999", ["mibi_breast"]), ref, ref,
            "authors' published predictions")
    sv = REPRO / "celesta" / "paper" / "scoring_variants.csv"
    if sv.is_file():
        v = pd.read_csv(sv)
        pick = lambda credit: float(v[(v.credit == credit) & (v.cells == "all") & (v.classes == "fine")  # noqa: E731
                                      & (v.cores == "A+B") & (v.average == "pooled")].major_f1.iloc[0])
        add("CELESTA\nSchurch CRC, 140 regions", "major-type F1, lineage level", pick("lineage"), .6, .7,
            "paper range", note=f"exact-subtype {pick('strict'):.3f}")
    sb = REPRO / "stellar" / "b004_lor" / "metrics.csv"
    if sb.is_file():
        d = pd.read_csv(sb)
        add("STELLAR\nintestine, leave-one-region-out", "macro F1", d.macro_f1_matched.mean(), .8, .8,
            "paper (F score)", sd=d.macro_f1_matched.std())
    st = REPRO / "stellar" / "tonsil_be" / "metrics.csv"
    if st.is_file():
        d = pd.read_csv(st)
        add("STELLAR\ntonsil -> Barrett's oesophagus", "accuracy, 5 seeds", d.accuracy_matched.mean(), .93, .93,
            "paper (mean of 5)", sd=d.accuracy_matched.std())
    return pd.DataFrame(out)


RUNS = RESULTS.parents[1] / "runs"
# Our CNN classifier tree, end to end on held-out test ROIs: (dataset, version label, run-name prefix).
# The newest run with metrics.json per prefix is used. "allrois" runs mix in train ROIs and are excluded.
TREE_ROWS = [
    ("Pan-M colon (CODEX)\nPan-M labels", "tree v3, Pan-M trained", "tree_panm_v3_"),
    ("Pan-M colon (CODEX)\nPan-M labels", "in-house v1 (tuned, 25% Pan-M)", "tree_inhouse_v1_tuned_panm_"),
    ("AL PDAC (mIHC)\ngating labels", "Pan-M v3 tree, no tuning", "tree_inhouse_v1_base_al_"),
    ("AL PDAC (mIHC)\ngating labels", "in-house v1 (tuned)", "tree_inhouse_v1_tuned_al_"),
    ("AL PDAC (mIHC)\ngating labels", "in-house v2 (+NK, monocyte)", "tree_inhouse_v2_al_"),
    ("AL PDAC (mIHC)\ngating labels", "in-house v3 (+immune other)", "tree_inhouse_v3_al_test_"),
    ("BCC liver/lung (mIHC)\ngating labels", "Pan-M v3 tree, no tuning", "tree_inhouse_v1_base_bcc_"),
    ("BCC liver/lung (mIHC)\ngating labels", "in-house v1 (tuned)", "tree_inhouse_v1_tuned_bcc_"),
    ("BCC liver/lung (mIHC)\ngating labels", "in-house v2 (+monocyte)", "tree_inhouse_v2_bcc_"),
    ("BCC liver/lung (mIHC)\ngating labels", "in-house v3 (+immune other)", "tree_inhouse_v3_bcc_test_"),
]
ACC, WF1, MF1, LCA = "#2a78d6", "#eb6834", "#52514e", "#1a9a6c"


def tree_rows():
    import json
    out = []
    for dataset, version, prefix in TREE_ROWS:
        runs = sorted(p for p in RUNS.glob(prefix + "*") if (p / "metrics.json").is_file())
        if not runs:
            continue
        t = json.loads((runs[-1] / "metrics.json").read_text(encoding="utf-8"))["tree"]
        wf1 = t.get("weighted_f1")
        if wf1 is None:  # older runs: support-weighted F1 from the per-class table
            pc = [v for v in t["per_class"].values() if v.get("support")]
            wf1 = sum(v["f1"] * v["support"] for v in pc) / sum(v["support"] for v in pc)
        compat = t.get("label_compatible")
        backfilled = runs[-1] / "label_compatible.json"   # CLASSIFIER/experiments/add_label_compatible.py
        if compat is None and backfilled.is_file():
            compat = json.loads(backfilled.read_text(encoding="utf-8"))
        out.append(dict(dataset=dataset, version=version, run=runs[-1].name, accuracy=t["accuracy"],
                        cell_weighted_f1=wf1, macro_f1=t["macro_f1"],
                        label_compatible=compat["fraction"] if compat else np.nan,
                        classes=len(t["class_order"]), test_cells=t["labelled_cells"]))
    return pd.DataFrame(out)


def panel_published(ax, d):
    y = np.arange(len(d))[::-1]
    for yi, r in zip(y, d.itertuples()):
        if r.ref_hi > r.ref_lo:
            ax.fill_betweenx([yi - .22, yi + .22], r.ref_lo, r.ref_hi, color=BAND, zorder=1)
        else:
            ax.plot([r.ref_lo] * 2, [yi - .22, yi + .22], color=MUTED, lw=2.5, zorder=2)
        ax.scatter(r.ours, yi, s=60, color=OURS, edgecolors="white", linewidths=.8, zorder=4)
        text = f"ours {r.ours:.3f}" + (f" (sd {r.ours_sd:.2f})" if not np.isnan(r.ours_sd) else "")
        if r.note:
            text += f" | {r.note}"
        ref = f"{r.ref_lo:.3g}" if r.ref_hi == r.ref_lo else f"{r.ref_lo:.1f}-{r.ref_hi:.1f}"
        ax.text(1.02, yi, f"{text}\n{r.ref_label} {ref}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [f"{r.result}\n[{r.metric}]" for r in d.itertuples()], fontsize=8)
    handles = [plt_handles["ours"], plt_handles["pub"], plt_handles["band"]]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title("A. Published methods, rerun by us on the authors' own data\n"
                 "    each row has its own dataset, labels and metric", loc="left", fontsize=10, color=INK, pad=22)


def panel_tree(ax, t):
    y, labels, yi, prev = [], [], 0, None
    for r in t.itertuples():
        if prev is not None and r.dataset != prev:
            yi += 1.2  # gap + header row between datasets
        y.append(yi); prev = r.dataset; yi += 1
    y = -np.array(y)
    for yv, r in zip(y, t.itertuples()):
        scores = [s for s in (r.accuracy, r.cell_weighted_f1, r.macro_f1, r.label_compatible) if not np.isnan(s)]
        ax.plot([min(scores), max(scores)], [yv, yv], color=GRID, lw=2, zorder=1)
        if not np.isnan(r.label_compatible):
            ax.scatter(r.label_compatible, yv, s=55, marker="s", color=LCA, edgecolors="white", linewidths=.6, zorder=6)
        ax.scatter(r.macro_f1, yv, s=45, facecolors="white", edgecolors=MF1, linewidths=1.3, zorder=3)
        ax.scatter(r.cell_weighted_f1, yv, s=50, marker="D", color=WF1, edgecolors="white", linewidths=.6, zorder=4)
        ax.scatter(r.accuracy, yv, s=55, color=ACC, edgecolors="white", linewidths=.6, zorder=5)
        compat = "" if np.isnan(r.label_compatible) else f" | label-compat {r.label_compatible:.3f}"
        ax.text(1.02, yv, f"acc {r.accuracy:.3f} | cell-wtd F1 {r.cell_weighted_f1:.3f} | macro-F1 {r.macro_f1:.3f}"
                f"{compat}\n{r.classes} classes, {r.test_cells:,} test cells", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, list(t.version), fontsize=8)
    for ds in dict.fromkeys(t.dataset):
        ys = y[(t.dataset == ds).values]
        ax.text(0.405, ys.max() + .62, ds.replace("\n", "  |  "), ha="left", va="center", fontsize=8.5,
                color=INK, fontweight="bold")
        ax.axhline(ys.min() - .85, color=GRID, lw=.8)
    ax.set_ylim(y.min() - .9, y.max() + 1.0)
    ax.legend(handles=[plt_handles["acc"], plt_handles["wf1"], plt_handles["mf1"], plt_handles["lca"]], frameon=False,
              fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    ax.set_title("B. Our CNN classifier tree, end to end on held-out test ROIs\n"
                 "    headline: per-cell accuracy and cell-weighted F1; macro-F1 weights each class equally",
                 loc="left", fontsize=10, color=INK, pad=22)


plt_handles = {}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt_handles.update(
        ours=plt.Line2D([], [], color=OURS, marker="o", ls="", label="our rerun of the published code"),
        pub=plt.Line2D([], [], color=MUTED, marker="|", ls="", markersize=11, mew=2.5, label="published value"),
        band=plt.Rectangle((0, 0), 1, 1, color=BAND, label="published range"),
        acc=plt.Line2D([], [], color=ACC, marker="o", ls="", label="accuracy (per cell)"),
        wf1=plt.Line2D([], [], color=WF1, marker="D", ls="", label="cell-weighted F1"),
        mf1=plt.Line2D([], [], color=MF1, marker="o", mfc="white", ls="", label="macro-F1 (per class)"),
        lca=plt.Line2D([], [], color=LCA, marker="s", ls="", label="label-compatible accuracy"))
    d, t = rows(), tree_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "overview.csv", index=False)
    t.to_csv(OUT / "overview_cnn_tree.csv", index=False)
    fig, (a, b) = plt.subplots(2, 1, figsize=(13, 0.8 * len(d) + 0.62 * len(t) + 4.4),
                               gridspec_kw={"height_ratios": [0.8 * len(d) + .6, 0.62 * len(t) + 1.2]})
    panel_published(a, d)
    panel_tree(b, t)
    for ax in (a, b):
        ax.set_xlim(.4, 1.0); ax.set_xticks(np.arange(.4, 1.01, .1))
        ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    b.set_xlabel("score", color=INK)
    foot = ("Apples and oranges: panel A rows differ in dataset, labels and metric (PhenoBIC / Nimbus: per-marker "
            "positivity, F1 pooled over cells; CELESTA: per-class F1 averaged over major types; STELLAR: macro-F1 / "
            "accuracy). Panel B classes differ by panel: AL and BCC trees have different leaves, and v3 adds a "
            "harder 'immune other' class, so v3 is not directly comparable with v1-v2. Label-compatible accuracy "
            "scores every labelled cell (coarse labels too) and counts a call wrong only where it contradicts what "
            "the label affirms: a gating 'other' label means 'not resolved', so calling such a cell T or B is not "
            "counted against us (populations_v6). " + FOOT)
    import textwrap
    fig.text(.02, .008, textwrap.fill(foot, 175), fontsize=6.8, color=MUTED, ha="left", va="bottom")
    fig.subplots_adjust(left=.25, right=.62, top=.94, bottom=.09, hspace=.32)
    fig.savefig(OUT / "overview.png", dpi=200); plt.close(fig)
    print(d.round(3).to_string(index=False)); print(t.round(3).to_string(index=False))
    print("wrote", OUT / "overview.png")


if __name__ == "__main__":
    main()
