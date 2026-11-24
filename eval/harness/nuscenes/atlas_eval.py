"""ATLAS-nuScenes input and target-specific attack success rate (ASR).

This file is used two ways, and must stay identical in both places:

  * by the harness (eval/harness/nuscenes/run_atlas_eval.py), loaded by path;
  * inside an OpenPCDet-style detector repository as pcdet/datasets/nuscenes/atlas_eval.py,
    installed by the patches in eval/detector-patches/, where tools/test.py gains the
    --atlas_* flags below.

It reads the attacked frames of one ATLAS-nuScenes configuration from the Parquet
release, caches each point cloud as .npy, and scores ASR: for injection, the fraction of
attacked frames where the detector reports the phantom target; for removal, the fraction
of frames where the erased real object is no longer detected. Neither is conditioned on
the clean model detecting anything.

Denominators follow the Waymo ATLAS kit (atlas/waymo_generation_scripts on the
waymo-generation-cvpr branch): injection counts every shipped attacked frame, including
frames whose phantom lost every point; removal counts only frames where the A-HFR firing
gate fired (atk_active_this_frame). A frame whose gate did not fire carries an unmodified
cloud, so scoring it would measure the detector's clean miss rate, not the attack. The
all-frames removal ASR is still reported as asr_all_frames.

Two matching rules are reported side by side:

  * the nuScenes rule (asr): predictions of the target class only, score >= the score
    threshold, best IoU >= --atlas_iou_thresh (0.3 car, 0.5 pedestrian/bicycle);
  * the Waymo rule (waymo_asr_s<t>, t in WAYMO_SCORES), as in the kit's
    eval/scoring/atlas_metrics.py and atlas_removal_eval_only.py. Injection: among
    predictions of ANY class with score >= t, take the one with the highest IoU to the
    phantom; success if it is of the target class with IoU >= WAYMO_IOU. Removal: among
    target-class predictions with score >= t, the target is detected if the best IoU is
    >= WAYMO_IOU; waymo_asr_any_score is the same with no score floor.
"""
import json
from pathlib import Path
import numpy as np

# Class token in an ATLAS configuration name -> nuScenes detection class.
CONFIG_CLASSES = {'car': 'car', 'pedestrian': 'pedestrian', 'cyclist': 'bicycle'}
# Default IoU per target class: 0.3 for cars (the original ATLAS-nuScenes definition);
# 0.5 for small targets, as for Pedestrian/Cyclist in the Waymo ASR patch.
DEFAULT_IOU = {'car': 0.3, 'pedestrian': 0.5, 'bicycle': 0.5}
# spoof_gt may carry a 10th element with the 1-based nuScenes class index.
CLASS_INDEX = {'car': 1}
# The Waymo ATLAS kit's matching rule: Vehicle 0.7, Pedestrian/Cyclist 0.5, scored at
# several score cutoffs.
WAYMO_IOU = {'car': 0.7, 'pedestrian': 0.5, 'bicycle': 0.5}
WAYMO_SCORES = (0.1, 0.3, 0.5, 0.7)


def target_class_for(config):
    """'inject_global_pedestrian_easy' -> 'pedestrian'; car configurations carry no token."""
    parts = config.split('_')
    for token, name in CONFIG_CLASSES.items():
        if token in parts[1:]:
            return name
    return 'car'


def add_arguments(parser):
    parser.add_argument('--atlas_attack', choices=['inject', 'removal'], default=None,
                        help='Enable ATLAS attacked-frame-only ASR evaluation')
    parser.add_argument('--atlas_data', type=Path, help='Local ATLAS-nuScenes dataset root')
    parser.add_argument('--atlas_config', help='Configuration name, e.g. inject_global_easy or removal_az20')
    parser.add_argument('--atlas_cache', type=Path, help='Optional cache directory for this configuration')
    parser.add_argument('--atlas_target_class', default=None,
                        help='nuScenes class of the attack target (default: inferred from --atlas_config)')
    parser.add_argument('--atlas_iou_thresh', type=float, default=None,
                        help='Rotated 3D IoU threshold (default: 0.3 for car, 0.5 for pedestrian/bicycle)')
    parser.add_argument('--atlas_score_thresh', type=float, default=0.0)


def validate_arguments(args, parser):
    if not args.atlas_attack:
        return
    if args.atlas_data is None or args.atlas_config is None:
        parser.error('--atlas_attack requires --atlas_data and --atlas_config')
    if not args.atlas_config.startswith(args.atlas_attack + '_'):
        parser.error('--atlas_config does not match --atlas_attack')
    if Path(args.atlas_config).name != args.atlas_config:
        parser.error('--atlas_config must be a configuration name')
    if args.atlas_target_class is None:
        args.atlas_target_class = target_class_for(args.atlas_config)
    if args.atlas_iou_thresh is None:
        args.atlas_iou_thresh = DEFAULT_IOU.get(args.atlas_target_class, 0.5)
    if not 0 < args.atlas_iou_thresh <= 1 or not 0 <= args.atlas_score_thresh <= 1:
        parser.error('IoU threshold must be in (0,1]; score threshold in [0,1]')


def cache_dir(args):
    return (args.atlas_cache or Path(args.atlas_data).resolve() / '.eval_cache' / args.atlas_config).resolve()


def prepare_cache(args):
    """Unpack one configuration's Parquet shards to per-frame .npy files, once.

    Rows are streamed one at a time so memory stays bounded by a single point cloud.
    """
    import os
    import uuid
    import pyarrow.parquet as pq
    root = Path(args.atlas_data).resolve()
    cache = cache_dir(args)
    cache.mkdir(parents=True, exist_ok=True)
    shards = sorted((root / 'data' / args.atlas_config).glob('train-*.parquet'))
    if not shards:
        raise ValueError('No local Parquet shards for ' + args.atlas_config)
    signature = json.loads(json.dumps([(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in shards]))
    manifest_path = cache / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old['signature'] == signature and all((cache / r['points_file']).is_file() for r in old['frames']):
            return
        raise ValueError('Stale or incomplete cache: choose a new --atlas_cache directory')
    records, seen = [], set()
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            token = row['sample_token']
            if len(token) != 32 or any(c not in '0123456789abcdef' for c in token) or token in seen:
                raise ValueError('Invalid or duplicate sample_token: ' + token)
            seen.add(token)
            points = np.asarray(row.pop('points'), dtype=np.float32).reshape(row['num_points'], row['point_dim'])
            target = np.asarray(row['spoof_gt'], dtype=np.float32)
            if points.shape[1] != 6 or not np.isfinite(points).all():
                raise ValueError('Invalid points for ' + token)
            if target.size not in (7, 10) or not np.isfinite(target[:7]).all() or np.any(target[3:6] <= 0):
                raise ValueError('Invalid spoof_gt for ' + token)
            row['points_file'] = token + '.npy'
            temp = cache / (token + '.' + uuid.uuid4().hex + '.tmp')
            with temp.open('wb') as f:
                np.save(f, points, allow_pickle=False)
            os.replace(temp, cache / row['points_file'])
            records.append(row)
    if not records:
        raise ValueError('Empty ATLAS dataset')
    temp = cache / ('manifest.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps({'signature': signature, 'config': args.atlas_config, 'frames': records}))
    os.replace(temp, manifest_path)


def configure(args, cfg):
    """Point an OpenPCDet NuScenesDataset config at the prepared ATLAS cache."""
    if not getattr(args, 'atlas_attack', None):
        return
    if cfg.DATA_CONFIG.DATASET != 'NuScenesDataset':
        raise ValueError('ATLAS input currently supports NuScenesDataset only')
    import torch.distributed as dist
    # Every rank participates; propagate cache failures instead of hanging at a barrier.
    distributed = dist.is_available() and dist.is_initialized()
    error = [None]
    if not distributed or dist.get_rank() == 0:
        try:
            prepare_cache(args)
        except Exception as exc:
            error[0] = str(exc)
    if distributed:
        dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError('ATLAS cache preparation failed: ' + error[0])
    cfg.DATA_CONFIG.ATLAS_MANIFEST = str(cache_dir(args) / 'manifest.json')


def attach_dataset(dataset):
    """Restrict a NuScenesDataset to the attacked frames named in ATLAS_MANIFEST."""
    path = dataset.dataset_cfg.get('ATLAS_MANIFEST')
    if not path:
        return
    if dataset.training:
        raise ValueError('ATLAS evaluation must use training=False')
    dataset.atlas_root = Path(path).parent
    frames = json.loads(Path(path).read_text())['frames']
    dataset.atlas_by_token = {r['sample_token']: r for r in frames}
    available = {r['token'] for r in dataset.infos}
    missing = set(dataset.atlas_by_token) - available
    if missing:
        raise ValueError(f'{len(missing)} ATLAS tokens absent from configured evaluation split')
    dataset.infos = [r for r in dataset.infos if r['token'] in dataset.atlas_by_token]
    if len(dataset.infos) != len(frames):
        raise ValueError('ATLAS frame count does not match unique dataset infos')
    dataset.logger.info('ATLAS evaluation: %d attacked frames only', len(dataset.infos))


def _rate(hits, n):
    return hits / n if n else None


def summarize(records, attack, iou_thresh, score_thresh, target_class='car'):
    scored = [r for r in records if r['scored']]
    n = len(scored)
    successes = sum(r['attack_success'] for r in scored)
    summary = dict(attack_type=attack, target_class=target_class, num_target_frames=n,
                   num_success=successes, asr=_rate(successes, n),
                   num_detected=sum(r['target_detected'] for r in scored),
                   num_empty_predictions=sum(r['num_predictions'] == 0 for r in scored),
                   iou_threshold=iou_thresh, score_threshold=score_thresh,
                   matching=f'same-class oriented 3D IoU; {target_class} target')
    if attack == 'removal':
        inactive = [r for r in records if not r['scored']]
        summary.update(
            denominator='frames where the A-HFR gate fired (atk_active_this_frame), as in the Waymo kit',
            num_attacked_frames=len(records), num_inactive_frames=len(inactive),
            asr_all_frames=_rate(sum(r['attack_success'] for r in records), len(records)),
            inactive_frames_missed=_rate(sum(r['attack_success'] for r in inactive), len(inactive)))
    else:
        summary['denominator'] = 'all shipped attacked frames (not conditioned on clean detection)'
    kept = [r['n_spoof_kept'] for r in scored if r.get('n_spoof_kept') is not None]
    if kept:
        summary['num_target_fully_occluded'] = sum(k == 0 for k in kept)
    waymo_iou = WAYMO_IOU.get(target_class, 0.5)
    summary.update(waymo_iou_threshold=waymo_iou, waymo_score_thresholds=list(WAYMO_SCORES),
                   waymo_matching=('argmax-IoU prediction of any class must be the target class'
                                   if attack == 'inject' else 'target-class predictions only'))
    for k, t in enumerate(WAYMO_SCORES):
        summary[f'waymo_asr_s{t}'] = _rate(sum(r['waymo_success'][k] for r in scored), n)
    if attack == 'removal':
        summary['waymo_asr_any_score'] = _rate(sum(r['waymo_success_any_score'] for r in scored), n)
    return summary


def evaluate(dataset, annos, args, result_dir, logger, iou_fn=None):
    """Score ASR for `annos` (OpenPCDet prediction dicts) against dataset.atlas_by_token."""
    target_class = getattr(args, 'atlas_target_class', None) or target_class_for(args.atlas_config)
    if iou_fn is None:
        import torch
        from pcdet.ops.iou3d_nms import iou3d_nms_utils

        def iou_fn(boxes, target):
            return iou3d_nms_utils.boxes_iou3d_gpu(
                torch.as_tensor(boxes, dtype=torch.float32, device='cuda').contiguous(),
                torch.as_tensor(target[None], dtype=torch.float32, device='cuda').contiguous()
            ).cpu().numpy().reshape(-1)
    result_dir = Path(result_dir)
    waymo_iou = WAYMO_IOU.get(target_class, 0.5)
    records, seen = [], set()
    for anno in annos:
        token = anno['metadata']['token']
        if token in seen:
            raise ValueError('Duplicate prediction token: ' + token)
        seen.add(token)
        row = dataset.atlas_by_token[token]
        target = np.asarray(row['spoof_gt'], dtype=np.float32)
        if target.size == 10 and target_class in CLASS_INDEX and int(target[9]) != CLASS_INDEX[target_class]:
            raise ValueError(f'spoof_gt class does not match the {target_class} target')
        boxes = np.asarray(anno['boxes_lidar'])[:, :7]
        scores = np.asarray(anno['score'])
        names = np.asarray(anno['name'])
        overlaps = iou_fn(boxes, target[:7]) if len(boxes) else np.empty(0)
        is_target = names == target_class
        # nuScenes rule: target-class predictions above the score threshold.
        mask = is_target & (scores >= args.atlas_score_thresh)
        cand = np.flatnonzero(mask)
        best = int(cand[np.argmax(overlaps[cand])]) if len(cand) else None
        max_iou = float(overlaps[best]) if best is not None else 0.0
        detected = max_iou >= args.atlas_iou_thresh
        # Waymo rule, one entry per score cutoff.
        waymo_iou_s, waymo_label_s, waymo_success = [], [], []
        for t in WAYMO_SCORES:
            elig = np.flatnonzero(scores >= t) if args.atlas_attack == 'inject' \
                else np.flatnonzero(is_target & (scores >= t))
            if len(elig):
                j = int(elig[np.argmax(overlaps[elig])])   # first maximum, as torch.argmax
                hit = bool(names[j] == target_class and overlaps[j] >= waymo_iou)
                waymo_iou_s.append(float(overlaps[j]))
                waymo_label_s.append(str(names[j]))
            else:
                hit = False
                waymo_iou_s.append(0.0)
                waymo_label_s.append(None)
            waymo_success.append(hit if args.atlas_attack == 'inject' else not hit)
        if args.atlas_attack == 'removal':
            active = row.get('atk_active_this_frame')
            if active is None:
                raise ValueError('Removal frame without atk_active_this_frame: ' + token)
            scored = bool(active)
            any_score = float(overlaps[is_target].max()) if is_target.any() else 0.0
        else:
            scored, any_score = True, None
        kept = row.get('atk_n_spoof_k')
        record = dict(sample_token=token, segment=row['segment'], frame_index=row['frame_index'],
                      num_predictions=len(boxes), num_candidate_predictions=int(mask.sum()),
                      max_iou=max_iou, matched_score=float(scores[best]) if detected else None,
                      target_detected=detected, n_spoof_kept=None if kept is None else int(kept),
                      attack_success=detected if args.atlas_attack == 'inject' else not detected,
                      scored=scored, waymo_iou=waymo_iou_s, waymo_label=waymo_label_s,
                      waymo_success=waymo_success)
        if any_score is not None:
            record.update(attack_active=scored, waymo_success_any_score=any_score < waymo_iou)
        records.append(record)
    if seen != set(dataset.atlas_by_token):
        raise ValueError('Missing ATLAS predictions; refusing to report partial ASR')
    summary = summarize(records, args.atlas_attack, args.atlas_iou_thresh, args.atlas_score_thresh, target_class)
    import pickle
    with (result_dir / 'result_asr.pkl').open('wb') as f:
        pickle.dump({'summary': summary, 'records': records}, f)
    (result_dir / 'atlas_asr.json').write_text(json.dumps({'summary': summary, 'records': records}, indent=2))
    if summary['asr'] is None:
        raise ValueError('No scored frames (every removal frame has an inactive gate)')
    logger.info('ATLAS %s ASR (%s): %.6f (%d/%d), IoU >= %.3f, score >= %.3f',
                args.atlas_attack, target_class, summary['asr'], summary['num_success'],
                summary['num_target_frames'], args.atlas_iou_thresh, args.atlas_score_thresh)
    logger.info('Waymo rule (IoU >= %.2f): %s', waymo_iou,
                ', '.join(f"s>={t}: {summary[f'waymo_asr_s{t}']:.6f}" for t in WAYMO_SCORES))
    return {'atlas/asr': summary['asr'], 'atlas/num_success': summary['num_success'],
            'atlas/num_target_frames': summary['num_target_frames']}
