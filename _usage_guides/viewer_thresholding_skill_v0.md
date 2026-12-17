# Skill: setting marker thresholds from the image (agents, viewer v2)

For agents that set per-scene positive/negative cutoffs through `viewer.pilot`. The
image decides; histograms, defaults and classifier calls are only starting points or
context. Every step goes in the transcript with a `note`, so a human can watch the
reasoning in the replay player (see `viewer/README.txt`, "Transcripts and replay").

## What a cutoff is here

- Values are `<MARKER>_Cell_Intensity_Average`: the mean over each cell's mask of a
  **per-ROI percentile-normalized** image (0-1). They are not raw TIFF intensities.
- Normalization is per ROI, so a cutoff is **per scene** (`slide_scene`). Never copy one
  scene's cutoff to another without checking that scene's images.
- A cell is positive when `value >= cutoff`, the same rule DAS SAM and the SS_Autothresh R
  reference use. Missing values are negative. Use `op:"gte"` in predicates.
- Masks are nucleus-sized. Membrane and cytoplasmic markers (CD45, PANCK) are partly
  outside the mask, and bright neighbours bleed into it in dense tissue.

## Don't

- Don't fit cutoffs to `predicted_class` or any other model output. The classifier was
  trained on these same features, so agreement is circular. You may report agreement
  afterwards, labelled as non-independent context.
- Don't take the histogram valley or the 75th-percentile default
  (`columns.scatter` → `default_threshold`) as the answer.
- Don't judge a cutoff from one region or one zoom level.

## Procedure

Start with `python -m viewer.pilot --project PROJECT --request R.json --label thresholding`.
Continue using `--session-dir NAME` with the returned session folder. The transcript,
requested capture pixels, notes and ready-to-open replay are automatic. Give every
command a `note`. Explicit `--out`/`--store` remain available for scratch work.

Request images before deciding, return from that call, inspect the PNGs, then send
the next request with the observations/decision in its command notes. A single batch
that applies cutoffs before capturing images is not image-guided thresholding.
The log records which images were requested; it does not track which were opened.
`viewer.app_pilot --project PROJECT --app threshold --scene SCENE --session-dir NAME`
automatically logs the real app screenshot. For other tool screenshots, attach the
PNG with `viewer.pilot --project PROJECT --session-dir NAME --image FILE.png --note CAPTION`.

1. **Orient (numbers).** Per scene, read the distribution:
   `columns.histogram {column, scope:[scene], bins:64}` and/or
   `columns.scatter {scene, x, y}` with a context marker. Pick 2-4 candidate cutoffs
   around any elbow or valley, and the default. Count each one cheaply, with no pin left
   behind: `columns.count {column: <any text column>, scope:[scene], predicate:[{column:<marker>, op:"gte", value:t}]}`,
   or `cells.select ... dryRun:true`.
2. **Find regions (image).** Capture the whole scene with only the marker channel
   (white, gain 1-2) plus a nuclear channel for context. From it choose at least four
   regions per scene, 400-800 native px square:
   - a bright positive area;
   - a dim or boundary area;
   - a dense area (aggregates, where bleed-through is worst);
   - a compartment that should be biologically negative, as a false-positive floor
     (e.g. CD45 in crypt epithelium, PANCK in lymphoid aggregates).
   Convert screen to native coordinates from the capture's `region` and `size`
   (10 px padding).
3. **Judge each candidate in each region.** Pin the candidate's positives,
   `cells.select {scope:[scene], predicate:[{column:<marker>, op:"gte", value:t}]}`
   (operation `pos_<t>`). Then render two panels side by side over the same region:
   - **A:** the marker channel alone (no overlay, no highlight), so you see the stain
     itself;
   - **B:** the same channel with
     `highlight:{selection:"pos_<t>", color:"#ffff00", opacity:1, style:"outline"}`.
     Outlines leave the stain inside each cell visible. A fill (`style` omitted) hides
     it unless its opacity is low (about 0.35).
   - `highlight` also takes a list of layers, e.g. two candidate cutoffs in different
     colours, or a context marker's positives, all in one panel.

   `view.capture {panel:"all"}`, then look at the image:
   - **False positives:** highlighted cells with no visible stain of their own
     (background, or a stained neighbour bleeding in).
   - **False negatives:** clearly stained cells that are not highlighted.
   - In the negative compartment, essentially nothing should be highlighted.

   Write what you saw in the next command's `note`, e.g. "t=0.10: bleed-through on ~1 in
   10 epithelial cells next to the aggregate; t=0.15 clears it but drops dim T cells at
   the crypt base". `cells.forget` each pin when done.
4. **Iterate.** Move the cutoff in the direction of the errors you saw and recheck the
   regions where the decision was hard. Stop when both error types are rare in every
   region. If they can't both be rare, pick the side the study needs and say so.
5. **Repeat per scene.** Spot-check at least the dense region and the negative
   compartment in every scene. When scenes look alike, a shared cutoff is fine, but only
   after checking each one.
6. **Commit.**
   - Labels: `thresholds.apply {column:<marker column>, thresholds:{scene:t,...}, target:"thresh_<MARKER>"}`,
     then `store.save`.
   - Numbers for DAS: the `home.viewer_thresholds` recipe action, or
     `python -m viewer.thresholds --project PROJECT --values VALUES.json`
     (writes `resources/studythresholds.csv`).
   - Labels for DAS, if wanted: `python -m viewer.mail --project PROJECT --column thresh_<MARKER>`.
     The user then checks mail in DAS.
7. **Report.** Give a short per-scene table: cutoff, positives (count and %), regions
   checked, and the false-positive/false-negative observations that decided it. Include
   the final captures (A/B pairs) and the transcript path. Classifier agreement may
   follow, labelled as non-independent.

## Example: one candidate, one region

```json
{"contract":"dasv.pilot","version":1,"commands":[
 {"name":"cells.select","operation":"pos_0p10","note":"CD45 positives at t=0.10 in 018268ROI12",
  "args":{"scope":["018268ROI12"],"predicate":[{"column":"CD45_Cell_Intensity_Average","op":"gte","value":0.1}]}},
 {"name":"view.set","operation":"pair_crypt_0p10","note":"Crypt epithelium: should be CD45-negative",
  "args":{"columns":2,"panels":[
   {"id":"stain","scene":"018268ROI12","region":[3300,200,500,500],"size":[512,512],
    "slots":[{"channel":"CD45","color":"#ffffff","gain":1.5},{"channel":"DSDNA","color":"#0000ff","gain":0.5}],"overlay":null},
   {"id":"calls","scene":"018268ROI12","region":[3300,200,500,500],"size":[512,512],
    "slots":[{"channel":"CD45","color":"#ffffff","gain":1.5},{"channel":"DSDNA","color":"#0000ff","gain":0.5}],"overlay":null,
    "highlight":{"selection":"pos_0p10","color":"#ffff00","opacity":1,"style":"outline"}}]}},
 {"name":"view.capture","operation":"cap_crypt_0p10","args":{"panel":"all"}}
]}
```

## Known gaps (as of 2026-12-16)

- There are no X/Y columns in the bundle. To find borderline cells, highlight a
  near-cutoff band (`gte t AND lt t+0.02`) on a full-scene capture, then zoom where it
  clusters.
- A polygon can't be previewed before it is committed.
- Capture images carry no legend; read the legend from the capture metadata.
