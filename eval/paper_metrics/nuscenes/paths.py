"""Where the nuScenes paper-metric scripts read and write. Every location is an environment variable.

  ATLAS_RESULTS      results directory: manifest.json, out/<model>/<set>/result.pkl, and the outputs
                     (paper_metrics/, paper_metrics.csv, gt_effect.*, ...). Default: ./results
  ATLAS_SUMMARY      evaluation summary (JSON list of rows: model, config, data_version, status, mAP, NDS,
                     reused_from). Default: $ATLAS_RESULTS/summary.json
  ATLAS_DATA_ROOTS   colon-separated roots holding the ATLAS-nuScenes sets as <root>/<set>/train-*.parquet
                     (car injection + removal, pedestrian / cyclist injection). Default: ./ATLAS-nuScenes/data
  NUSCENES_ROOT      nuScenes v1.0-trainval with the OpenPCDet info and database files
                     (nuscenes_infos_10sweeps_{train,val}.pkl, nuscenes_dbinfos_10sweeps_withvelo.pkl).
                     Default: ./data/nuscenes/v1.0-trainval
  OPENPCDET_ROOT     OpenPCDet checkout, only for paste_ratio_nuscenes.py. Default: ./OpenPCDet
"""
import json
import os
from pathlib import Path

E = Path(os.environ.get('ATLAS_RESULTS', 'results')).resolve()
SUMMARY = Path(os.environ.get('ATLAS_SUMMARY', E / 'summary.json')).resolve()
DATA_ROOTS = tuple(Path(p).resolve() for p in os.environ.get('ATLAS_DATA_ROOTS', 'ATLAS-nuScenes/data').split(':') if p)
NUSCENES_ROOT = Path(os.environ.get('NUSCENES_ROOT', 'data/nuscenes/v1.0-trainval')).resolve()
INFOS = NUSCENES_ROOT / 'nuscenes_infos_10sweeps_val.pkl'
OPENPCDET_ROOT = Path(os.environ.get('OPENPCDET_ROOT', 'OpenPCDet')).resolve()


def clean_elsewhere():
    """Optional {model: path to its clean-val result.pkl} for checkpoints whose clean predictions are not under
    out/<model>/clean (read from $ATLAS_RESULTS/clean_predictions.json)."""
    p = E / 'clean_predictions.json'
    return {k: Path(v) for k, v in json.load(open(p)).items()} if p.exists() else {}
