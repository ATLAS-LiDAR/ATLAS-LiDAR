# Paper metrics for ATLAS-nuScenes

These scripts turn saved detector predictions into every nuScenes number reported in the paper: EPR / HR at
the calibrated threshold, the GT effect at matched clean accuracy, the fade analyses, and the paste ratio.
They run on CPU only. The detectors are run first with `eval/harness/nuscenes/` and the patches in
`eval/detector-patches/`, which produce one `result.pkl` per checkpoint and set.

## Protocol (`paper_metrics_nuscenes.py`)

| | |
|---|---|
| match | a target is matched if, among predictions with score $\geq \tau$ (any class), the one with the closest BEV center is of the target's class and lies within $D = 2$ m (the nuScenes TP distance). $D \in \{0.5, 1, 4\}$ m and an "any prediction of the class within $D$" rule are also reported |
| $\tau_f$ | per checkpoint and target class: the lowest score (grid 0.05 to 0.95, step 0.01) at which precision on the 6,019 clean val frames reaches 0.9. GT needs $\geq 1$ LiDAR / radar point and must lie within the nuScenes class range (car 50 m, pedestrian / bicycle 40 m) |
| EPR | injection: mean over attacked frames of $m(\text{attacked}) - m(\text{clean})$ |
| HR | removal: $\sum m(\text{clean})\,(1-m(\text{attacked})) / \sum m(\text{clean})$, over the frames on which the attack fired |
| CI | 95% paired bootstrap over the 150 val scenes (1,000 resamples, seed 0). One set of resamples is shared by every checkpoint, set and class, so differences and regressions are computed within each replicate |

The clean frame of an attacked frame is the same nuScenes sample (same token) in the clean run.

## Scripts and what they produce

| script | output | paper |
|---|---|---|
| `paper_metrics_nuscenes.py` | `paper_metrics/<model>.json`, `paper_metrics.csv` | Table `tab:resub_nuscenes_main`; fixed-$\tau$ columns for Table `tab:resub_fade_fixed_tau` |
| `gt_effect_bootstrap.py` | `gt_effect.{json,csv}`, `fig_dose_response_nuscenes.csv`, `fig_acc_vs_robustness*_nuscenes.csv` | nuScenes rows of Tables `tab:resub_gt_sampling`, `tab:resub_gt_sampling_full`, `tab:resub_gt_sampling_classwise`; dose-response and accuracy-vs-robustness figures |
| `paste_ratio_nuscenes.py` | `paste_ratio.json` | paste ratios (App. "Paste ratio"); x axis of the dose-response figure. Needs OpenPCDet |
| `fade_probe.py` | stdout | Table `tab:resub_fade_probe` (pre / post fade, difference-in-differences) and the fade-gap figure |
| `e1e2_compare.py` | stdout | Table `tab:resub_fade_followup` (E1, E2) |
| `gt_effect_nofade.py` | `gt_effect_nofade.{json,csv}` | GT effect with the no-fade continuation in place of the faded checkpoint |
| `fade_did.py`, `nofade_compare.py` | stdout | TransFusion-L checks used in the fade discussion |
| `make_paper_tables.py` | writes into a LaTeX tree (`--paper`) | fills the nuScenes rows of the main, GT-sampling and model tables |

Run order: `paper_metrics_nuscenes.py`, then `paste_ratio_nuscenes.py`, then the rest.
`gt_effect_bootstrap.py` caches per-scene counts in `paper_metrics/.boot/`.

**Tier A** is the standard-recipe checkpoint of each of the 11 detectors (the official release where one
exists). **Tier B** is the set of GT / no-GT pairs trained from scratch; every saved checkpoint of both runs
enters the matched-accuracy regression $V = a + b \cdot \text{mAP} + c \cdot \mathbb{1}[\text{GT}]$.

## Inputs

All locations come from environment variables (`paths.py`):

```bash
export ATLAS_RESULTS=/path/to/results          # manifest.json, out/<model>/<set>/result.pkl; outputs go here
export ATLAS_SUMMARY=/path/to/summary.json     # clean mAP / NDS per checkpoint (default $ATLAS_RESULTS/summary.json)
export ATLAS_DATA_ROOTS=/path/to/ATLAS-nuScenes/data   # colon-separated; <root>/<set>/train-*.parquet
export NUSCENES_ROOT=/path/to/nuscenes/v1.0-trainval    # OpenPCDet info + dbinfo files
export OPENPCDET_ROOT=/path/to/OpenPCDet               # paste_ratio_nuscenes.py only
python paper_metrics_nuscenes.py --workers 16
python paste_ratio_nuscenes.py
python gt_effect_bootstrap.py --workers 16
python fade_probe.py; python e1e2_compare.py; python gt_effect_nofade.py
```

- `manifest.json` (in `$ATLAS_RESULTS`) describes each evaluated checkpoint. `checkpoints.json` here is the
  manifest we used, for all 121 checkpoints: detector repository and config, `base_model` (the training run),
  `epoch`, `total_epochs`, `arm` (`gt` / `no_gt`), and `source` (`official` release or trained by us). Add
  each checkpoint's `ckpt` path and copy it to `$ATLAS_RESULTS/manifest.json`. The configs are the
  upstream ones, the no-GT configs in `../../detector-patches/<repo>/`, and the fade / E1 configs in
  `../../detector-patches/configs/`. The PHiM configs are in the PHiM repository.
- `summary.json` is a list of rows `{model, config, data_version: "v2", status: "ok", mAP, NDS}` with
  `config == "clean"` for the clean val run of each checkpoint. Rows for attacked sets may carry
  `reused_from` (a directory holding `result.pkl`) when a prediction is shared between two checkpoint names.
- `clean_predictions.json` (optional, in `$ATLAS_RESULTS`) maps a model to its clean `result.pkl` when that
  file is not at `out/<model>/clean/result.pkl`.

## Reproducibility check

With the same predictions, these scripts reproduce the paper's result files exactly: `paper_metrics/<model>.json`
and `gt_effect.csv`, the dose-response and no-fade CSVs, and the fade-probe and E1 / E2 outputs. In
`fig_acc_vs_robustness_nuscenes.csv`, some values differ in the last floating-point digit
(about $10^{-17}$).
