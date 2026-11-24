#!/usr/bin/env python
"""Per-sweep phantom injection splits for nuScenes (see nuscenes_atlas_sweeps.py).

Same arguments and output layout as generate_data_{global,relative}_nuscenes.py, plus
--mode. Example:
  python generate_data_inject_nuscenes_sweeps.py --mode global \\
      --cfg_file ../eval/cfgs/nuscenes_dataset_trainval_gen.yaml \\
      --save_dir_dataset <out>/inject_global_car_easy \\
      --save_dir_annos <out>/inject_global_car_easy_annos \\
      --trace_file assets_trainval/trace_car_easy.pkl --log_file car_easy.log --seed 42
"""
import argparse
import logging
import sys
import traceback

import nuscenes_atlas_common as C
import nuscenes_atlas_sweeps as S


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["global", "relative"], required=True)
    p.add_argument("--cfg_file", required=True, help="nuScenes dataset cfg yaml")
    p.add_argument("--save_dir_dataset", required=True)
    p.add_argument("--save_dir_annos", required=True)
    p.add_argument("--trace_file", required=True)
    p.add_argument("--log_file", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenes", nargs="+", default=None,
                   help="only these scenes (for pilots); default every scene")
    C.add_schedule_args(p)
    args = p.parse_args()
    if args.scenes is not None:
        args.scenes = set(args.scenes)
    return args


def main():
    args = parse_args()
    log = logging.getLogger("spoof")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); log.addHandler(sh)
    fh = logging.FileHandler(args.log_file); fh.setFormatter(fmt); log.addHandler(fh)
    try:
        S.run_injection_sweeps(args, mode=args.mode, log=log)
    except Exception:
        log.error("===== EXCEPTION =====")
        log.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
