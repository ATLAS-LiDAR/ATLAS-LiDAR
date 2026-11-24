"""Paper metrics (Sec. "Metrics" of the resubmission) for the nuScenes v2 evaluation. CPU only.

Same definitions as the Waymo scorer; only the match criterion differs: nuScenes uses its own
center-distance criterion instead of IoU.

  match m(x, g)  a prediction "matches" target g if its BEV center distance to g is <= D.
                 rule "argmax" (primary, the ATLAS eval rule): among predictions with score >= tau (any
                 class) take the one closest to g; it must be a car and within D.
                 rule "any": any car prediction with score >= tau within D.
  D              2.0 m (primary): the threshold nuScenes uses for its TP metrics and the middle of its
                 AP thresholds {0.5, 1, 2, 4} m. The paper reports D = 2 m; all four are computed.
  tau_f          lowest score threshold (grid 0.05..0.95, step 0.01) whose car precision on the clean
                 validation split (6019 frames) reaches 0.9; greedy matching of car predictions to car GT
                 by center distance <= D, GT with >= 1 lidar/radar point, GT and predictions within the
                 nuScenes class range (car 50 m, pedestrian / bicycle 40 m). Computed per checkpoint,
                 per target class (car, pedestrian, bicycle = "cyclist" sets) and per D.
  EPR            injection: mean over attacked frames of (m(attacked) - m(clean))
  HR             removal: sum m(clean) (1 - m(attacked)) / sum m(clean), over frames where the attack fired
  raw            raw rate at tau = 0 with the same match rule (injection: mean m~; removal: mean 1 - m~)
  CI             95% paired bootstrap over scenes (1000 resamples, seed 0)
The clean frame of an attacked frame is the same nuScenes sample in the clean run (same token).

Inputs : $ATLAS_SUMMARY (v2 rows), $ATLAS_RESULTS/manifest.json, saved predictions
         (result.pkl per model and set; reused rows point to their source directory), the ATLAS-nuScenes
         sets under $ATLAS_DATA_ROOTS (target boxes, scenes and the removal fire flag), the val infos (GT).
         Locations: paths.py.
Outputs: paper_metrics/<model>.json (every variant), paper_metrics.csv (primary + fixed-tau columns)
         and, with --update_summary, the primary columns added to the v2 rows of the merged summary.
"""
import argparse
import csv
import json
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from paths import E, SUMMARY, DATA_ROOTS, INFOS, clean_elsewhere
DISTS = (0.5, 1.0, 2.0, 4.0)
PRIMARY_D = 2.0
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
FIXED = (0.1, 0.3, 0.5, 0.7)
PREC = 0.9
# nuScenes detection class ranges; the class of a set comes from its name, removal targets cars
CLASS_RANGE = {'car': 50.0, 'pedestrian': 40.0, 'bicycle': 40.0}


def class_of(config):
    return 'pedestrian' if '_pedestrian_' in config else 'bicycle' if '_cyclist_' in config else 'car'
NBOOT = 1000

# clean predictions that are not in out/<model>/clean: (model) -> result.pkl, from clean_predictions.json
CLEAN_ELSEWHERE = clean_elsewhere()


def token_of(a):
    return a['metadata']['token'] if 'metadata' in a and 'token' in a['metadata'] else a['frame_id']


def load_preds(path):
    """{token: (xy (N,2), score (N,), names (N,))}"""
    out = {}
    for a in pickle.load(open(path, 'rb')):
        b = np.asarray(a['boxes_lidar'], np.float64).reshape(-1, 9 if np.size(a['boxes_lidar']) % 9 == 0 else 7)
        out[token_of(a)] = (b[:, :2], np.asarray(a['score'], np.float64), np.asarray(a['name']))
    return out


def load_gt(cls):
    gt = {}
    for i in pickle.load(open(INFOS, 'rb')):
        b = np.asarray(i['gt_boxes'], np.float64)
        pts = np.asarray(i['num_lidar_pts']) + np.asarray(i.get('num_radar_pts', np.zeros(len(b))))
        k = (np.asarray(i['gt_names']) == cls) & (pts > 0) & (np.hypot(b[:, 0], b[:, 1]) <= CLASS_RANGE[cls])
        gt[i['token']] = b[k, :2]
    return gt


def precision_curve(preds, gt, d, cls):
    tp = np.zeros(len(GRID)); fp = np.zeros(len(GRID))
    for tok, g in gt.items():
        xy, sc, names = preds[tok]
        k = (names == cls) & (np.hypot(xy[:, 0], xy[:, 1]) <= CLASS_RANGE[cls])
        xy, sc = xy[k], sc[k]
        o = np.argsort(-sc, kind='stable'); xy, sc = xy[o], sc[o]
        ok = np.zeros(len(sc), bool)
        if len(g) and len(sc):
            dist = np.linalg.norm(xy[:, None] - g[None], axis=2)
            used = np.zeros(len(g), bool)
            for j in range(len(sc)):
                dj = np.where(used, np.inf, dist[j]); k2 = int(np.argmin(dj))
                if dj[k2] <= d:
                    used[k2] = True; ok[j] = True
        idx = np.searchsorted(-sc, -GRID, side='right')     # number of predictions with score >= tau
        ctp = np.r_[0, np.cumsum(ok)]
        tp += ctp[idx]; fp += idx - ctp[idx]
    return tp / np.maximum(tp + fp, 1), tp + fp


def calibrate(preds, gt, d, cls):
    prec, n = precision_curve(preds, gt, d, cls)
    ok = np.flatnonzero((prec >= PREC) & (n > 0))
    return (float(GRID[ok[0]]) if len(ok) else None), prec


def match(pred, g, tau, d, rule, cls):
    xy, sc, names = pred
    car = names == cls
    m = sc >= tau
    if not m.any():
        return False
    dist = np.hypot(xy[:, 0] - g[0], xy[:, 1] - g[1])
    if rule == 'any':
        return bool((car & m & (dist <= d)).any())
    j = np.flatnonzero(m)[int(np.argmin(dist[m]))]
    return bool(car[j] and dist[j] <= d)


def boot(values_by_scene, stat):
    scenes = list(values_by_scene)
    rng = np.random.default_rng(0)
    out = []
    for _ in range(NBOOT):
        pick = rng.integers(0, len(scenes), len(scenes))
        out.append(stat([values_by_scene[scenes[p]] for p in pick]))
    out = np.asarray([x for x in out if x is not None and np.isfinite(x)])
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if len(out) else (None, None)


def set_frames(config):
    root = next(r for r in DATA_ROOTS if r.joinpath(config).is_dir())
    files = sorted(root.joinpath(config).glob('train-*.parquet'))
    names = pq.read_schema(files[0]).names
    cols = [c for c in ('sample_token', 'segment', 'spoof_gt', 'atk_active_this_frame') if c in names]
    rows = []
    for f in files:
        rows += pq.read_table(f, columns=cols).to_pylist()
    return rows


def score_set(clean, att, frames, kind, tau, d, rule, cls):
    """per-scene lists of (m_clean, m_att) and the metric value."""
    by_scene = {}
    for r in frames:
        if kind == 'removal' and not r['atk_active_this_frame']:
            continue
        g = np.asarray(r['spoof_gt'], np.float64)[:2]
        tok = r['sample_token']
        by_scene.setdefault(r['segment'], []).append((match(clean[tok], g, tau, d, rule, cls), match(att[tok], g, tau, d, rule, cls)))
    return by_scene


def epr(lists):
    v = [a - c for l in lists for c, a in l]
    return float(np.mean(v)) if v else None


def hr(lists):
    den = sum(c for l in lists for c, a in l)
    return (sum(c and not a for l in lists for c, a in l) / den) if den else None


def raw(lists, kind):
    v = [(a if kind == 'inject' else not a) for l in lists for c, a in l]
    return float(np.mean(v)) if v else None


def one_model(job):
    model, clean_path, sets, gt_dir = job
    gts = {c: pickle.load(open(gt_dir / f'gt_{c}.pkl', 'rb')) for c in CLASS_RANGE}
    clean = load_preds(clean_path)
    missing = set(gts['car']) - set(clean)
    if missing:
        nval = len(gts['car'])
        raise ValueError(f'{model}: clean predictions cover {nval - len(missing)}/{nval} val frames ({clean_path})')
    res = {'model': model, 'clean_predictions': str(clean_path), 'tau_f': {}, 'precision_curve': {}, 'sets': {}}
    classes = sorted({class_of(c) for c, _ in sets} | {'car'})
    for cls in classes:
        for d in DISTS:
            t, prec = calibrate(clean, gts[cls], d, cls)
            res['tau_f'][f'{cls}|{d}'] = t
            res['precision_curve'][f'{cls}|{d}'] = [round(float(p), 4) for p in prec]
    for config, att_path in sets:
        kind = 'inject' if config.startswith('inject') else 'removal'
        cls = class_of(config)
        att = load_preds(att_path)
        frames = pickle.load(open(E / 'paper_metrics' / '.frames' / f'{config}.pkl', 'rb'))
        if {r['sample_token'] for r in frames} - set(att):
            raise ValueError(f'{model} {config}: attacked predictions do not cover the set ({att_path})')
        out = {'predictions': str(att_path), 'target_class': cls, 'variants': {}}
        for d in DISTS:
            for rule in ('argmax', 'any'):
                for name, tau in [('tau_f', res['tau_f'][f'{cls}|{d}'])] + [(str(t), t) for t in FIXED] + [('0', 0.0)]:
                    if tau is None:
                        continue
                    lists = score_set(clean, att, frames, kind, tau, d, rule, cls)
                    vals = list(lists.values())
                    metric = epr if kind == 'inject' else hr
                    v = metric(vals)
                    entry = {'value': v, 'raw': raw(vals, kind), 'tau': tau, 'n': sum(len(l) for l in vals),
                             'n_clean_detected': sum(c for l in vals for c, a in l)}
                    if name == 'tau_f' and d == PRIMARY_D and rule == 'argmax' and v is not None:
                        entry['ci95'] = boot(lists, metric)
                    out['variants'][f'{d}|{rule}|{name}'] = entry
        res['sets'][config] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--models', nargs='*', help='subset (default: every v2 checkpoint with clean predictions)')
    ap.add_argument('--update_summary', action='store_true', help='add the primary columns to the merged summary')
    args = ap.parse_args()

    rows = [r for r in json.load(open(SUMMARY)) if r.get('data_version') == 'v2' and r.get('status') == 'ok']
    by_model = {}
    for r in rows:
        by_model.setdefault(r['model'], {})[r['config']] = r

    def pred_path(model, config, r):
        p = E / 'out' / model / config / 'result.pkl'
        if p.exists():
            return p
        if config == 'clean':
            return CLEAN_ELSEWHERE.get(model)
        src = r.get('reused_from')
        return Path(src) / 'result.pkl' if src and Path(src, 'result.pkl').exists() else None

    # cache the target boxes / scenes of the 12 sets and the GT once
    (E / 'paper_metrics' / '.frames').mkdir(parents=True, exist_ok=True)
    configs = sorted({c for m in by_model.values() for c in m if c != 'clean'})
    for c in configs:
        p = E / 'paper_metrics' / '.frames' / f'{c}.pkl'
        if not p.exists():
            pickle.dump(set_frames(c), open(p, 'wb'))
    gt_path = E / 'paper_metrics' / '.frames'
    for c in CLASS_RANGE:
        if not (gt_path / f'gt_{c}.pkl').exists():
            pickle.dump(load_gt(c), open(gt_path / f'gt_{c}.pkl', 'wb'))

    jobs, skipped = [], []
    for model, cfgs in sorted(by_model.items()):
        if args.models and model not in args.models:
            continue
        cp = pred_path(model, 'clean', cfgs.get('clean', {}))
        if cp is None or not Path(cp).exists():
            skipped.append(f'{model}: no clean predictions'); continue
        sets = []
        for c in configs:
            if c in cfgs:
                p = pred_path(model, c, cfgs[c])
                if p is None:
                    skipped.append(f'{model} {c}: no saved predictions')
                else:
                    sets.append((c, p))
        jobs.append((model, cp, sets, gt_path))

    results = []
    with ProcessPoolExecutor(args.workers) as ex:
        for res in ex.map(one_model, jobs):
            json.dump(res, open(E / 'paper_metrics' / f"{res['model']}.json", 'w'), indent=1)
            results.append(res)
            print('done', res['model'], 'tau_f(car, 2m) =', res['tau_f']['car|2.0'], flush=True)

    key = f'{PRIMARY_D}|argmax|tau_f'
    table = []
    for res in results:
        for c, s in res['sets'].items():
            v = s['variants'].get(key, {})
            row = dict(model=res['model'], config=c, target_class=s['target_class'],
                       metric='EPR' if c.startswith('inject') else 'HR',
                       tau_f=res['tau_f'][f"{s['target_class']}|{PRIMARY_D}"], value=v.get('value'),
                       ci_lo=(v.get('ci95') or [None, None])[0], ci_hi=(v.get('ci95') or [None, None])[1],
                       n=v.get('n'), n_clean_detected=v.get('n_clean_detected'), raw_cd=s['variants'].get(f'{PRIMARY_D}|argmax|0', {}).get('raw'))
            for t in FIXED:
                row[f'value_tau{t}'] = s['variants'].get(f'{PRIMARY_D}|argmax|{t}', {}).get('value')
            for d in DISTS:
                row[f'value_d{d}'] = s['variants'].get(f'{d}|argmax|tau_f', {}).get('value')
            row['value_any_rule'] = s['variants'].get(f'{PRIMARY_D}|any|tau_f', {}).get('value')
            table.append(row)
    with open(E / 'paper_metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader(); w.writerows(sorted(table, key=lambda r: (r['model'], r['config'])))
    print(f'{len(table)} rows -> {E / "paper_metrics.csv"}')
    for s in skipped:
        print('SKIPPED', s)

    if args.update_summary:
        bak = SUMMARY.with_name('summary.json.before_paper_metrics')
        if not bak.exists():
            shutil.copy2(SUMMARY, bak)
        allrows = json.load(open(SUMMARY))
        prim = {(t['model'], t['config']): t for t in table}
        taus = {res['model']: res['tau_f'] for res in results}
        for r in allrows:
            if r.get('data_version') != 'v2':
                continue
            t = prim.get((r['model'], r['config']))
            if t:
                r['tau_f'] = t['tau_f']
                r.update({'paper_metric': t['metric'], 'paper_value': t['value'], 'paper_ci_lo': t['ci_lo'],
                          'paper_ci_hi': t['ci_hi'], 'paper_n_clean_detected': t['n_clean_detected'],
                          'paper_match': f'center distance <= {PRIMARY_D} m, argmax rule, tau_f'})
        json.dump(allrows, open(SUMMARY, 'w'), indent=1)
        print('summary updated:', SUMMARY)


if __name__ == '__main__':
    main()
