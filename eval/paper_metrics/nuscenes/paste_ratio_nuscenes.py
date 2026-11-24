"""GT-sampling paste ratio per class on nuScenes (x axis of the class dose-response, paper Fig. 5a).

  paste ratio(class) = mean objects of the class pasted per training frame by GT sampling
                       / mean objects of the class annotated per training frame

measured on the training stream the detector actually sees: OpenPCDet's own DataBaseSampler
(collision filter, LIMIT_WHOLE_SCENE, filter_by_min_points 5) run over every training frame of the
recipe (CBGS-resampled where the recipe uses CBGS), with point loading disabled. Both counts are
taken inside the recipe's POINT_CLOUD_RANGE; annotated objects need >= 1 lidar point
(FILTER_MIN_POINTS_IN_GT: 1), as in the dataset loader.

Recipes (sample groups x resampling x range) cover every GT-sampling pair:
  std_cbgs_51   car:2 ped:2 bicycle:6, CBGS, 51.2 m   PointPillars, SECOND, CenterPoint-PP
  std_cbgs_54   same groups, CBGS, 54 m               TransFusion-L, BEVFusion (LiDAR branch init),
                                                      DSVT, CenterPoint, CenterFormer (det3d
                                                      sampler, same groups and logic)
  std_raw_54    same groups, no CBGS, 54 m            LION, PHiM (both arms trained with
                                                      DATA_CONFIG.BALANCED_RESAMPLING False)
  all2_cbgs_54  every class :2, CBGS, 54 m            VoxelNeXt
  python paste_ratio_nuscenes.py  ->  paste_ratio.json
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from paths import NUSCENES_ROOT, OPENPCDET_ROOT  # noqa: E402

sys.path.insert(0, str(OPENPCDET_ROOT))
from easydict import EasyDict  # noqa: E402
from pcdet.datasets.augmentor.database_sampler import DataBaseSampler  # noqa: E402

from paths import E  # noqa: E402

ROOT = NUSCENES_ROOT
OUT = E / 'paste_ratio.json'
CLASSES = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle', 'bicycle',
           'pedestrian', 'traffic_cone']
STD = dict(car=2, truck=3, construction_vehicle=7, bus=4, trailer=6, barrier=2, motorcycle=6, bicycle=6,
           pedestrian=2, traffic_cone=2)
RECIPES = {'std_cbgs_51': (STD, True, 51.2), 'std_cbgs_54': (STD, True, 54.0),
           'std_raw_54': (STD, False, 54.0), 'all2_cbgs_54': ({c: 2 for c in CLASSES}, True, 54.0)}
PAIR_RECIPE = {'PointPillars': 'std_cbgs_51', 'SECOND': 'std_cbgs_51', 'CenterPoint-PP': 'std_cbgs_51',
               'TransFusion-L': 'std_cbgs_54', 'BEVFusion': 'std_cbgs_54', 'DSVT': 'std_cbgs_54',
               'PHiM': 'std_raw_54', 'CenterPoint': 'std_cbgs_54', 'CenterFormer': 'std_cbgs_54',
               'LION': 'std_raw_54', 'VoxelNeXt': 'all2_cbgs_54'}
TARGET = {'car': 'car', 'pedestrian': 'pedestrian', 'cyclist': 'bicycle'}


class CountingSampler(DataBaseSampler):
    def add_sampled_boxes_to_scene(self, data_dict, sampled_gt_boxes, total_valid_sampled_dict, *a, **k):
        data_dict['pasted_names'] = np.array([x['name'] for x in total_valid_sampled_dict])
        data_dict['pasted_boxes'] = sampled_gt_boxes
        return data_dict


def cbgs(infos, rng):
    """OpenPCDet NuScenesDataset.balanced_infos_resampling (same as det3d's), seeded."""
    cls_infos = {n: [] for n in CLASSES}
    for info in infos:
        for n in set(info['gt_names']):
            if n in cls_infos:
                cls_infos[n].append(info)
    dup = sum(len(v) for v in cls_infos.values())
    out = []
    for v in cls_infos.values():
        ratio = (1.0 / len(CLASSES)) / (len(v) / dup)
        out += [v[i] for i in rng.choice(len(v), int(len(v) * ratio))]
    return out


def main():
    infos = pickle.load(open(ROOT / 'nuscenes_infos_10sweeps_train.pkl', 'rb'))
    res = {'definition': __doc__.split('\n\n')[1], 'recipes': {}, 'pairs': {}}
    for name, (groups, use_cbgs, r) in RECIPES.items():
        rng = np.random.default_rng(0)
        np.random.seed(0)                       # the sampler's own shuffles
        cfg = EasyDict(DB_INFO_PATH=['nuscenes_dbinfos_10sweeps_withvelo.pkl'],
                       PREPARE={'filter_by_min_points': [f'{c}:5' for c in CLASSES]},
                       SAMPLE_GROUPS=[f'{c}:{n}' for c, n in groups.items()], NUM_POINT_FEATURES=5,
                       DATABASE_WITH_FAKELIDAR=False, REMOVE_EXTRA_WIDTH=[0.0, 0.0, 0.0], LIMIT_WHOLE_SCENE=True)
        sampler = CountingSampler(ROOT, cfg, CLASSES)
        stream = cbgs(infos, rng) if use_cbgs else infos
        nat = {c: 0 for c in CLASSES}
        pas = {c: 0 for c in CLASSES}
        for info in stream:
            keep = (info['num_lidar_pts'] > 0) & np.isin(info['gt_names'], CLASSES)
            boxes, names = info['gt_boxes'][keep], info['gt_names'][keep]
            d = sampler({'gt_boxes': boxes, 'gt_names': names, 'gt_boxes_mask': np.ones(len(names), bool)})
            inr = (np.abs(boxes[:, 0]) < r) & (np.abs(boxes[:, 1]) < r)
            for c in CLASSES:
                nat[c] += int(np.sum(names[inr] == c))
            if 'pasted_names' in d:
                pb, pn = d['pasted_boxes'], d['pasted_names']
                pin = (np.abs(pb[:, 0]) < r) & (np.abs(pb[:, 1]) < r)
                for c in CLASSES:
                    pas[c] += int(np.sum(pn[pin] == c))
        n = len(stream)
        res['recipes'][name] = {
            'frames': n, 'cbgs': use_cbgs, 'range_m': r, 'sample_groups': groups,
            'per_class': {c: {'natural_per_frame': nat[c] / n, 'pasted_per_frame': pas[c] / n,
                              'paste_ratio': pas[c] / nat[c] if nat[c] else None} for c in CLASSES}}
        print(name, n, 'frames;', ', '.join(f"{c} {res['recipes'][name]['per_class'][t]['paste_ratio']:.3f}x"
                                            for c, t in TARGET.items()), flush=True)
    for pair, rec in PAIR_RECIPE.items():
        res['pairs'][pair] = {'recipe': rec, **{c: res['recipes'][rec]['per_class'][t]['paste_ratio']
                                                for c, t in TARGET.items()}}
    json.dump(res, open(OUT, 'w'), indent=1)
    print('->', OUT)


if __name__ == '__main__':
    main()
