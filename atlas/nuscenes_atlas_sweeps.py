"""Per-sweep phantom injection for nuScenes.

nuscenes_atlas_common.run_injection injects a phantom ONCE into the cloud a 10-sweep
detector reads, i.e. after the keyframe and its nine past sweeps (20 Hz, 0.05-0.45 s
old) have already been motion-compensated into the keyframe's LiDAR frame and stacked.
Two consequences:
  * occlusion is decided against returns from all ten sweeps at once, so a real object
    that was in front of the phantom up to 0.45 s ago still deletes phantom points;
  * the phantom exists in one sweep only (time 0), while every real object in the
    stacked cloud is seen ten times.

This module instead attacks every sweep as a separate scan, as the Waymo ATLAS kit
attacks every 10 Hz frame and lets multi-frame detectors rebuild their history from the
attacked frames: each sweep is loaded in its own sensor frame, the phantom is placed in
that frame, raycast against that sweep's returns only, given that sweep's time lag, and
only then transformed into the keyframe frame and stacked.

Kept identical to run_injection, so old and new splits are frame-for-frame comparable:
schedule, seeds, trace choice, offset and yaw (setup_scene_spoofs), the ground
anchoring (computed once per keyframe on the clean 10-sweep cloud, exactly as before,
then applied to all ten sweeps), hence spoof_gt; frames without an attack (taken
straight from the dataset, as before); the stored layout [x, y, z, intensity, time,
lag]. The raycast and the intensity draws are nuscenes_atlas_common.spoof_frame
itself, called once per sweep with its own ground anchoring disabled (the anchoring
has already been applied).

Placement per sweep k, with T_k = sweep_k LiDAR -> keyframe LiDAR (info transform_matrix):
  global   : world-fixed phantom, so in sweep k it is T_k^-1 applied to the anchored
             keyframe-frame phantom;
  relative : ego-fixed phantom, so sweep k uses the anchored keyframe-frame coordinates
             unchanged, in its own frame.
Every sweep of an attacked keyframe is attacked (they all fall between the previous
keyframe and this one); the previous keyframe itself stays clean.
"""
import contextlib
import os
import pickle as pkl

import numpy as np

import nuscenes_atlas_common as C

GENERATOR = "per_sweep_v1"
DIFFICULTY_CONVENTION = "easy = sparsest third of the class's traces, hard = densest (Waymo ATLAS kit)"
EGO_RADIUS = 1.0          # OpenPCDet NuScenesDataset.get_sweep remove_ego_points


def _raw(root, lidar_path):
    return np.fromfile(str(root / lidar_path), dtype=np.float32).reshape(-1, 5)[:, :4]


def load_sweeps(dataset, index):
    """The ten scans of keyframe `index`, each in ITS OWN sensor frame.

    Returns [(points (N, 6) [x, y, z, intensity, time, 0], T (4, 4) to keyframe, time_lag)],
    keyframe first. Mirrors NuScenesDataset.get_lidar_with_sweeps: the keyframe keeps all
    its points, every past sweep drops |x|, |y| < 1 m, and all nine sweeps are used (the
    loader draws MAX_SWEEPS - 1 = 9 of the 9 without replacement, so only their order is
    random).
    """
    info = dataset.infos[index]
    max_sweeps = dataset.dataset_cfg.MAX_SWEEPS
    if len(info["sweeps"]) != max_sweeps - 1:
        raise ValueError(f"{info['token']}: {len(info['sweeps'])} sweeps, expected {max_sweeps - 1}")
    root = dataset.root_path
    out = []
    key = _raw(root, info["lidar_path"])
    out.append((np.hstack([key, np.zeros((len(key), 2), np.float32)]), np.eye(4), 0.0))
    for s in info["sweeps"]:
        p = _raw(root, s["lidar_path"])
        p = p[~((np.abs(p[:, 0]) < EGO_RADIUS) & (np.abs(p[:, 1]) < EGO_RADIUS))]
        lag = float(s["time_lag"])
        cols = np.zeros((len(p), 2), np.float32)
        cols[:, 0] = lag
        # Keyframes near a scene start have fewer than nine past sweeps; the info pads
        # them with the keyframe itself and transform_matrix None, which the loader
        # leaves untransformed. Treat it as the identity, as the loader does.
        T = np.eye(4) if s["transform_matrix"] is None else np.asarray(s["transform_matrix"], np.float64)
        out.append((np.hstack([p, cols]), T, lag))
    return out


def _to_frame(xyz, T):
    return xyz @ T[:3, :3].T + T[:3, 3]


def range_mask(points, pc_range):
    """OpenPCDet common_utils.mask_points_by_range: x and y only."""
    return ((points[:, 0] >= pc_range[0]) & (points[:, 0] <= pc_range[3])
            & (points[:, 1] >= pc_range[1]) & (points[:, 1] <= pc_range[4]))


@contextlib.contextmanager
def _ground_anchoring_disabled():
    """spoof_frame looks ground_anchor_spoof up as a module global; skip it here only."""
    original = C.ground_anchor_spoof
    C.ground_anchor_spoof = lambda points, spoof, gt, radius=2.0: (spoof.copy(), gt.copy())
    try:
        yield
    finally:
        C.ground_anchor_spoof = original


def spoof_keyframe_per_sweep(sweeps, spoof_kf, box_kf, stacked_clean, mode, seed, gidx,
                             pc_range):
    """Attack every sweep of one keyframe; return the stacked (N, 6) cloud and bookkeeping.

    spoof_kf / box_kf : phantom (M, 5) and box in the keyframe frame, NOT yet ground-anchored
    stacked_clean     : the dataset's clean 10-sweep cloud (N, 6), used only for anchoring
    """
    spoof_kf, box = C.ground_anchor_spoof(stacked_clean, spoof_kf, box_kf)
    parts, n_r, n_k = [], [], []
    with _ground_anchoring_disabled():
        for k, (pts, T, lag) in enumerate(sweeps):
            spf = spoof_kf.copy()
            if mode == "global" and k:
                spf[:, :3] = _to_frame(spf[:, :3], np.linalg.inv(T))
            spf[:, 4] = lag
            rng = np.random.default_rng([int(seed), int(gidx), k])
            fused, _, r, kept = C.spoof_frame(spf, pts, box, rng)
            if k:
                fused[:, :3] = _to_frame(fused[:, :3], T)
            parts.append(fused)
            n_r.append(int(r))
            n_k.append(int(kept))
    cloud = np.concatenate(parts).astype(np.float32, copy=False)
    return cloud[range_mask(cloud, pc_range)], box, n_r, n_k


def run_anno_for(run_annos, local):
    """The run annotation whose window covers scene-local frame `local`."""
    for anno in run_annos:
        lo, hi = anno.get("span_window", anno["window"])
        if lo <= local <= hi:
            return anno
    raise KeyError(f"no attack run covers local frame {local}")


def run_injection_sweeps(args, mode, log):
    """run_injection with per-sweep attacks; same arguments, same output layout."""
    dataset, nusc, cfg = C.build_nuscenes(args.cfg_file)
    pc_range = np.asarray(cfg.POINT_CLOUD_RANGE, np.float64)
    scene_to_idx, idx_to_scene, idx_to_pose = C.build_scene_index(dataset, nusc)
    schedule, sched_meta, use_spans = C.resolve_schedule(scene_to_idx, args, log)

    os.makedirs(args.save_dir_dataset, exist_ok=True)
    os.makedirs(args.save_dir_annos, exist_ok=True)
    completed = {f[:-6] for f in os.listdir(args.save_dir_dataset) if f.endswith("_d.pkl")}
    with open(args.trace_file, "rb") as f:
        traces = pkl.load(f)
    scenes = getattr(args, "scenes", None)

    for scene, indices in scene_to_idx.items():
        if scenes is not None and scene not in scenes:
            continue
        if scene in completed:
            log.info("skip (done): %s", scene)
            continue
        frame_pts, frame_box, scene_annos = C.setup_scene_spoofs(
            scene, schedule, idx_to_scene, idx_to_pose, traces, args.seed, mode,
            use_spans=use_spans)
        for anno in scene_annos:
            anno.update(generator=GENERATOR, difficulty_convention=DIFFICULTY_CONVENTION,
                        n_spoof_k_per_sweep={})
        marks = schedule[scene]
        segment_dataset = []
        for gidx in indices:
            points6, data_dict = C.load_scene_points(dataset, gidx)
            if frame_pts[gidx] is None:
                fused, gt_box, n_r, n_k = points6, None, [0], [0]
            else:
                fused, gt_box, n_r, n_k = spoof_keyframe_per_sweep(
                    load_sweeps(dataset, gidx), frame_pts[gidx], frame_box[gidx], points6,
                    mode, args.seed, gidx, pc_range)
            data_dict["points"] = fused
            data_dict["pose"] = idx_to_pose[gidx]
            data_dict["spoof_gt"] = gt_box
            data_dict["n_spoof_r"] = int(sum(n_r))
            data_dict["n_spoof_k"] = int(sum(n_k))
            data_dict["n_spoof_r_per_sweep"] = n_r
            data_dict["n_spoof_k_per_sweep"] = n_k
            data_dict["scheduled_attack"] = bool(marks.get(gidx) == 1)
            if gt_box is not None:
                anno = run_anno_for(scene_annos, idx_to_scene[gidx][1])
                anno["n_spoof_k_per_sweep"][idx_to_scene[gidx][1]] = n_k
            segment_dataset.append(data_dict)
        C.save_segment(args.save_dir_dataset, args.save_dir_annos, scene, segment_dataset,
                       scene_annos, extra_annos=scene_annos,
                       schedule_meta=sched_meta[scene] if sched_meta is not None else None)
        log.info("Saved: %s (%d frames, %d scheduled attacks)", scene, len(segment_dataset),
                 sum(1 for g in indices if marks.get(g) == 1))
