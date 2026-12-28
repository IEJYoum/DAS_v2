# Marker binarizer: plan v0 (for critical review)

Status: draft, 2026-12-28. Nothing is implemented. Branch `codex/viewer-rework-v0`.
I'm asking for a critical review, not approval. For each reservation in §9, mark it
accept, reject or modify, with a reason. Rejecting the whole plan is a valid outcome.

## 1. Goal

Train one model that answers: is this cell positive for this marker? The marker is
whatever image is supplied, not a fixed panel.

- **Why:** the tree can then call a marker it has no dedicated model for, e.g. CD8+ among
  T cells. Two runs (CD4, CD8) together give CD4 / CD8 / both / neither.
- **Main real use:** functional markers (PD1, GRZB, KI67, ...).
- **The property that matters most:** a cell next to a positive neighbour is called
  negative when the only signal on it is spill-over (a T cell touching a B cell is CD20−).

The goal here is to prove the concept on one known marker held out of training. A
publication model will be retrained later on data that excludes the benchmark (§8).

Out of scope for v0:
- Using the binarizer inside the tree. That needs attribute nodes that add a positivity
  column without changing the cell's population.
- A multi-stain binarizer.
- Separate nuclear and membrane/cytoplasm models.
- Other datasets.
- A larger architecture.

## 2. Model

The architecture is unchanged: `PixelUNet` from `CLASSIFIER/model.py`.
- Base width 8, depth 2, GroupNorm, linear head, about 30k parameters.
- It sees about 22 µm around each pixel at 0.5 µm/px.
- **Inputs:** `[NUC, QUERY]`, two channels. QUERY is the normalized plane of one marker.
  It is not a superstain; there is no max over markers.
- **Outputs:** `[NEG, POS]`, two classes, per pixel.
- **Per-cell call:** mean probability over the cell's mask, exactly as now
  (`infer.aggregate_cells`).
- **QUERY is the only marker input. This is deliberate.** Labels come from a class →
  marker table (§3). A model that also saw CD3 could learn "CD3+ ⇒ CD20−" from the
  table instead of reading the CD20 image.
- **Warm start:** from `inh3_root_v1` (inputs IMMUNE / EPI / STROMAL).
  - `train.warm_start_transfer` copies the inner layers by shape and the first-layer
    channels by name.
  - NUC copies. QUERY would start fresh.
  - Proposition: add `warm_start_aliases: {QUERY: IMMUNE}`, recorded in the transfer log,
    so QUERY starts from a membrane-stain filter.
  - The head is always fresh.

## 3. Labels

Training uses only the BCC Lung_Liver store: `CLASSIFIER_DATA/inhouse/bcc_mihc`, 98 ROIs,
with the existing slide-level train/val/test split.

Each cell gets one row per marker: `(scene_id, ObjectNumber, marker, value ∈ {0,1}, source)`.
A marker is either labelled 0/1 for a cell or not labelled at all. There is no "can't tell".

### 3a. Lineage markers: class × marker table

Proposed file: `CLASSIFIER/binarizer/marker_table_v1.csv`. It is versioned and owned like
the populations files.

**Starting point:** the BCC gate strings
(`Liver_Lung_Project/Analysis/Classification_scripts/LiverLung_allROI_GatingConfig.csv`).
For example, CD4 T helper is `Areap_CD45p_CD3p_CD8n_FOXP3n`. A marker named in a class's
own gate takes that sign.

The gates are hierarchical, so markers off a class's path are never checked; a T cell's
CD20 is never looked at. Those markers get a sign from biology only where the class
reliably lacks or carries the marker. Otherwise they are excluded.

**Rule:** a gate `n` on a marker the cell type can express means "below threshold", not
"absent". Such cells are excluded (x), not labelled negative. Examples: CD68 on monocytes;
CCR2 on macrophages.

Classes Immune Other and Other Cells are excluded for every marker. Draft (+ positive,
− negative, x excluded):

| class | CD45 | CD3 | CD8* | CD20 | CD66B | CD68 | CCR2 | CD11C | DCLAMP | FOXP3 | PANCK | ASMA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CD8 T cells | + | + | + | − | − | − | x | x | − | − | − | − |
| CD4 T helper | + | + | − | − | − | − | x | x | − | − | − | − |
| T-regulatory CD4 | + | + | − | − | − | − | x | x | − | + | − | − |
| B cells | + | − | − | + | − | − | x | x | − | − | − | − |
| Granulocytes | + | − | − | − | + | x | x | x | − | − | − | − |
| Monocyte | + | − | − | − | − | x | + | x | − | − | − | − |
| Macrophage | + | − | − | − | − | + | x | x | − | − | − | − |
| Mature DC | + | − | − | − | − | x | x | + | + | − | − | − |
| Immature DC | + | − | − | − | − | x | x | + | − | − | − | − |
| PanCK+ | − | − | − | − | − | x | x | − | − | − | + | x |
| aSMA+ | − | − | − | − | − | x | x | − | − | − | − | + |

\* CD8 is the held-out marker (§6). It never appears as a training query.

### 3b. Functional markers (supplemental)

`Classified_CSV/LiverLungBCCNuclei_<scene>.csv` carries a 0/1 value for every cell for
GRZB, KI67, PD1, PDL1, CD163, CCR2, HLAII and EOMES (`*_func` columns). There are no
`*_func` columns for TBET, CD11B, CD169 or PLECTIN.

These columns are per-cell intensity thresholds. That means:
- They include spill-over positives. In 001127ROI01, 6 of the 26 PD1+ cells are
  granulocytes.
- Their negatives include dim true positives.

Propositions:
- **Use `_func` only for markers outside the 3a table:** GRZB, KI67, PD1, PDL1, CD163,
  HLAII, EOMES. CCR2 is labelled from the table only.
- **Margin band.** Exclude cells within ±10% (log intensity) of the threshold.
  - The thresholds themselves are not yet located.
  - Fallback: estimate the threshold per ROI × marker from the CSV intensity column, as
    the gap between the highest 0 and the lowest 1.
  - If the 0 and 1 intensities overlap, the column is not a single threshold on that
    measurement: stop and report.
- **Biology vetoes.** A positive in an implausible class is excluded, not flipped to
  negative. Keep the list short and reviewable:
  - PD1 on PanCK+, aSMA+ or granulocytes
  - GRZB on B cells or PanCK+
  - EOMES outside T cells and Immune Other
  - CD163 on T cells, B cells or PanCK+
- **Failed stains.** Exclude ROI × marker pairs that QC failed. Candidate sources:
  `BCC/BCC_matched_TMAs_and_resections/StainReview_022022.xlsx` and `FailedQC/`.

### 3c. Outputs

The label builder writes counts per marker × class × split, and per marker × source, as
CSV (for agents) and PNG (for humans). It stops on an unknown class or marker, and on a
table entry the store cannot supply.

## 4. Normalization

Keep it per ROI, exactly as the tree models do: a 40th-percentile floor, then a stretch
to the 99.95th percentile.
- **Why:** consistent behaviour across assays and batches matters more than consistent
  absolute scale. It also keeps the warm start valid.
- **The cost:** an ROI × marker with few or no positives has its noise stretched toward 1.
  The model must learn to call that noise negative.

Natural examples in the 98-ROI store:

| | ROIs with 0 positives | ROIs with ≤5 positives |
|---|---|---|
| PDL1 | 19 | 44 |
| EOMES | 6 | 27 |
| PD1 | 7 | 16 |
| B cells (CD20) | 4 | 14 |

Lineage markers other than CD20 are almost never sparse.

Proposed augmentations, both optional and run as ablations, in order of preference:

**A. Region normalization.**
- Normalize a positive-free sub-region (≥1024² px) using only that region's statistics.
- It uses real pixels, but deliberately breaks the rule in `data.normalize_marker` that
  statistics belong to the full ROI. This applies to training only.

**B. Positive-cell blanking before normalization.**
- Choose some or all positive cells of one ROI × marker and dilate their masks by 3 px to
  cover membrane and halo.
- Refill those pixels with raw values sampled from nearby background and negative-cell
  pixels, so the noise texture is preserved. Feather the edges.
- Relabel the blanked cells NEG, then normalize the edited full ROI.
- Neighbours keep their labels: they were negative already, and their spill-over source
  is gone too.
- **Risk:** blanked patches become a shortcut cue.

**For both A and B:**
- Variants are generated ahead of time with a fixed seed and recorded in the manifest.
  The cache holds normalized planes, so these cannot be made on the fly.
- Evaluation uses only natural sparse ROIs, never synthetic ones.

## 5. Sampling and loss

- **A training sample is a tile plus a query marker.**
  - Proposed split: 75% lineage queries, 25% functional, uniform within each group, so
    CD45 and PanCK don't swamp the rest.
- **Tile enrichment, per marker:**
  - Half of the tiles are centred on a random positive cell.
  - Some tiles are centred on negative cells that touch a positive one (§6), to supply
    spill-over cases.
- **Loss:**
  - Each cell is weighted by 1/area, as now.
  - Per marker, POS gets a weight of `min(neg/pos, cap)` measured on the sampled
    distribution, after enrichment, so the correction isn't applied twice.
  - Proposed cap: 5.
- **Calibration matters more than usual.** A held-out marker gets no tuned threshold and
  is called at 0.5. Report reliability per marker.
- **Checkpoint selection:** mean balanced accuracy over seen markers on val ROIs. CD8 is
  never involved.

## 6. Evaluation

Run on the BCC test ROIs. Report per marker and separately for held-out CD8: counts,
balanced accuracy, POS F1 and AUROC.

**Subsets:**
- **Spill-over:** NEG cells whose mask, dilated by 2 px, touches a POS cell for the same
  marker. Report specificity, split into biology negatives (e.g. B cells for CD8) and
  gate negatives (e.g. CD4 T cells for CD8).
- **Sparse:** ROI × marker with ≤5 positives. Report false positives per 1,000 cells.

**Baselines:** the cell's mean normalized intensity of the query marker, thresholded two ways:
- Otsu per ROI. Unsupervised, and the only fair baseline for a held-out marker.
- The single best threshold chosen on train. This is an upper bound for thresholding on
  seen markers.

**Controls:**
- **Morphology control.** Replace QUERY with an unrelated marker's plane, and separately
  with zeros. Lineage balanced accuracy should fall toward chance. If it doesn't, the
  model is reading nuclear morphology.
- **Functional markers vs `_func`:** report agreement plus disagreement galleries. The
  comparison is circular because `_func` is itself a threshold.

**Debug outputs:**
- Text for agents: `metrics.json`, `report.txt`.
- Images for humans: per-marker error galleries, spill-over examples and the sparse-ROI
  false-positive panels.

Proposed pass criteria for CD8 held out (open to challenge):
- Overall balanced accuracy ≥ Otsu + 0.05.
- Spill-over specificity ≥ Otsu + 0.10, on biology negatives at least.
- Seen markers no worse than Otsu.
- Morphology control ≤ 0.60 balanced accuracy.

**Second arm (if the first passes):** hold out FOXP3 as well. It is a nuclear marker,
while CD8 tests membrane only.

## 7. Code changes

All scoped to `CLASSIFIER/`, reusing existing modules.

1. **`binarizer/labels.py`:** builds the long label table from `labels.csv`,
   `marker_table_v1.csv` and the `_func` columns, with vetoes, margins and QC exclusions.
   Writes the §3c outputs.
2. **`data.py`:** a binarizer variant of `augment_scene`.
   - Picks the query marker.
   - Builds `x = [NUC, QUERY]`.
   - Paints targets with `paint_targets(..., ['NEG', 'POS'])` from that marker's labels.
   - Centres tiles for enrichment.
3. **`run_project` / `project_controls`:** a `binarizer` spec with:
   - markers and held-out markers
   - sampling shares
   - the POS weight cap
   - the augmentation variant
   - the per-marker validation metric
4. **`train.warm_start_transfer`:** `warm_start_aliases`.
5. **Augmentations A and B,** as pre-generated cache variants.
6. **Evaluation script and catalogue manifest.** The manifest records:
   - task `marker_positivity`
   - inputs
   - trained and held-out markers
   - `seen_sources`: the scene IDs whose labels were consumed

## 8. Data scope and contamination

- **Training uses the 98-ROI store only.** Every `inh*` tree model has already consumed
  these labels, as has the warm-start base. This is acceptable for a concept test only.
- **The other 97 Classified_CSV ROIs are untouched.** They come from the same 14 slides and
  are the `reserved` split of `adapters.discover_bcc`. No run has consumed their labels.
  This plan keeps them that way: they are the clean benchmark.
- **A publication model is retrained** from scratch or from a Pan-M-only base. The
  `seen_sources` field makes the "never saw the benchmark" check mechanical.
- **Possible later arms:** AL and Pan-M, once each has its own marker table.

## 9. Reservations and propositions

**R1. Morphology shortcut through NUC.** CD45 and CD3 may be predictable from nuclear
shape alone.
→ The morphology control in §6. If it fails, try one of: blurring NUC, dropping NUC, or
a NUC-only negative-control model.

**R2. The model may recognise which marker it is looking at from the staining pattern and
apply a learned per-marker prior.** For example, a sheet-like pattern suggests PanCK.
That would be memorisation rather than reading positivity.
→ This can't be prevented, only measured. Held-out CD8 (and later FOXP3) is the
measurement.

**R3. Gate negatives are threshold negatives.** CD8 test labels on T cells come from the
gate. A CD4 T cell next to a CD8 T cell may have been gated CD8+ because of spill-over. A
model that correctly rejects the spill-over then scores as wrong.
→ Report the spill-over subset split into biology vs gate negatives, and review the
disagreement galleries.
→ Before claiming success, curate a small CD8 adjacency set (about 200 cells).

**R4. Positives are cells that passed a threshold.** Dim true positives in x classes are
never seen, so the model may reproduce the gate's sensitivity.
→ Not fixable with these labels. Measure on the curated set.

**R5. The mask may be nuclear only.**
- The masks are `label_V_reg_..._DSDNA`, and the CSV objects are called "Nuclei".
- If the mask covers the nucleus only, membrane signal sits at or outside its edge, and
  the per-cell mean over the mask under-reads membrane markers.
→ Check what the mask covers. If nuclear, propose scoring over the mask dilated by
2–3 px; targets stay painted on mask pixels.

**R6. Sparse cases are natural for functional markers and CD20 only.** Augmentations A
and B fill the gap, at the risk of synthetic shortcuts.
→ Run the ablation: none vs A vs B, scored on natural sparse ROIs only.

**R7. Imbalance.** Enrichment and POS weights interact, and both distort calibration at
0.5.
→ Weights are computed after enrichment, with a low cap, and reliability is reported.
Open question: should a held-out marker get an ROI-level prevalence prior instead?

**R8. Capacity.** About 30k parameters must cover about 20 markers with nuclear, membrane
and cytoplasmic patterns.
→ Underfitting check: on seen markers, compare with the tree nodes that make the same
distinction (e.g. CD3 vs CD20 in `inh1_tb_v2`). Try base width 16 only if it underfits.

**R9. Contamination.** Covered in §8. The warm start itself has consumed this store's
labels.

**R10. A single held-out marker is weak evidence.** CD8 tests membrane only.
→ The FOXP3 arm. A marker from a new panel on a new dataset comes after the concept
holds here.

**R11. The x rule in §3a removes many lineage negatives.** Too many x weakens the
spill-over signal; too few teaches threshold artefacts.
→ The label builder reports the share of each class × marker that is x. Revisit after
the first counts.

## 10. Review asks

1. Is the QUERY-only input (§2) the right call, or does it remove context the model needs?
2. Where is the §3a table wrong biologically, or wrong with respect to how the gates work?
3. Is augmentation A sound, given the full-ROI statistics rule? Is there a cleaner way to
   expose the model to sparse-positive ROIs?
4. Do the §6 baselines and pass criteria make the comparison fair to thresholding?
5. Anything in `data.py`, `train.py` or the plane-store cache that makes §7 harder than
   stated?
