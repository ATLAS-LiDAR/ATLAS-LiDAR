"""RQ1 / RQ3 aggregates for nuScenes with paired scene bootstrap CIs. CPU only.

Per-frame match flags come from the same scorer as paper_metrics.csv (paper_metrics_nuscenes.py:
BEV center distance <= 2 m, argmax rule, tau_f of the checkpoint and phantom class), so the point
estimates reproduce paper_metrics.csv exactly. One set of 1000 scene resamples (seed 0, 150 val
scenes) is shared by every checkpoint, set and class: differences, regressions and pooled means are
computed inside each replicate (paired bootstrap, paper Sec. Metrics). Clean mAP is held fixed (the
nuScenes mAP is not decomposable per scene).

  V(ckpt, class)   mean over the 6 injection settings of the class (EPR); mean over the 6 removal
                   azimuths (HR, car)
  Table 7          Delta = c in V = a + b * mAP + c * 1[GT], least squares over all checkpoints of a pair
                   (1/4, 1/2, 3/4, final); 95% CI = 2.5 / 97.5 percentiles over replicates.
                   Pooled row: mean over the pairs of the final-checkpoint values and of Delta.
  Fig. 5a          Delta for car / pedestrian / cyclist phantoms per pair, against the class's
                   paste ratio (paste_ratio.json, paste_ratio_nuscenes.py).
  Fig. 3           every Tier A detector (standard-recipe checkpoint) and Tier B checkpoint (GT / no-GT pair): clean mAP vs car EPR and HR; linear
                   trend V^(a) = alpha + beta * a fitted over all points, 95% band from the replicates;
                   effective robustness ER_f = V^(a_f) - V_f (Eq. er) for every point.

  python gt_effect_bootstrap.py [--workers 16]
Outputs (this directory): gt_effect.json, gt_effect.csv, fig_acc_vs_robustness_nuscenes.csv,
fig_acc_vs_robustness_trend_nuscenes.csv, fig_dose_response_nuscenes.csv, .boot/<model>.npz (cache).
"""
import argparse
import csv
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import paper_metrics_nuscenes as PM

E = PM.E
NB = PM.NBOOT
CLS_CFG = {k: [f'inject_{m}_{k}_{d}' for m in ('global', 'relative') for d in ('easy', 'medium', 'hard')]
           for k in ('car', 'pedestrian', 'cyclist')}
REM = [f'removal_az{a}' for a in (10, 20, 30, 40, 50, 60)]
TIER_A = [('PointPillars', 'pointpillar_official'), ('CenterPoint-PP', 'centerpoint_pp_official'),
          ('SECOND', 'second_official'), ('VoxelNeXt', 'voxelnext_official'),
          ('TransFusion-L', 'transfusion_l_official'), ('CenterPoint', 'centerpoint_gt_ep20'),
          ('CenterFormer', 'centerformer_gt_ep20'), ('DSVT', 'dsvt_gt_ep20'), ('LION', 'lion_gt_ep36'),
          ('PHiM', 'phim_bevfix_gt_ep36'), ('BEVFusion', 'bevfusion_official')]
PAIRS = [('PointPillars', 'pointpillar_gt', 'pointpillar_no_gt'), ('CenterPoint-PP', 'centerpoint_pp_gt', 'centerpoint_pp_no_gt'),
         ('SECOND', 'second_gt', 'second_no_gt'),
         ('VoxelNeXt', 'voxelnext_gt', 'voxelnext_no_gt'), ('TransFusion-L', 'transfusion_l_gt', 'transfusion_l_no_gt'),
         ('CenterPoint', 'centerpoint_gt_self', 'centerpoint_no_gt'), ('CenterFormer', 'centerformer_gt', 'centerformer_no_gt'),
         ('DSVT', 'dsvt_gt_self', 'dsvt_no_gt'), ('LION', 'lion_gt_self', 'lion_no_gt'),
         ('PHiM', 'phim_bevfix_gt', 'phim_bevfix_no_gt'), ('BEVFusion', 'bevfusion_gt', 'bevfusion_no_gt')]
EXTRA_PAIRS = []   # pairs reported but not pooled (none: all 11 nuScenes pairs are pooled)
BOOT = E / 'paper_metrics' / '.boot'


def scenes_and_weights():
    """Fixed scene order and the (NB, n_scenes) multiplicity matrix shared by everything."""
    frames = pickle.load(open(E / 'paper_metrics' / '.frames' / f'{CLS_CFG["car"][0]}.pkl', 'rb'))
    scenes = sorted({r['segment'] for r in frames})
    rng = np.random.default_rng(0)
    w = np.stack([np.bincount(rng.integers(0, len(scenes), len(scenes)), minlength=len(scenes)) for _ in range(NB)])
    return scenes, w


def per_scene(model, scenes):
    """{config: (num[n_scenes], den[n_scenes])}: EPR = sum num / sum den, HR likewise."""
    out_p = BOOT / f'{model}.npz'
    res = json.load(open(E / 'paper_metrics' / f'{model}.json'))
    if out_p.exists() and out_p.stat().st_mtime > (E / 'paper_metrics' / f'{model}.json').stat().st_mtime:
        z = np.load(out_p)
        return {k[:-4]: (z[k], z[k[:-4] + '_den']) for k in z.files if k.endswith('_num')}
    idx = {s: i for i, s in enumerate(scenes)}
    clean = PM.load_preds(res['clean_predictions'])
    arrays = {}
    for config, s in res['sets'].items():
        cls = s['target_class']
        tau = res['tau_f'].get(f'{cls}|{PM.PRIMARY_D}')
        if tau is None:
            continue
        att = PM.load_preds(s['predictions'])
        frames = pickle.load(open(E / 'paper_metrics' / '.frames' / f'{config}.pkl', 'rb'))
        kind = 'inject' if config.startswith('inject') else 'removal'
        by = PM.score_set(clean, att, frames, kind, tau, PM.PRIMARY_D, 'argmax', cls)
        num, den = np.zeros(len(scenes)), np.zeros(len(scenes))
        for sc, l in by.items():
            i = idx[sc]
            if kind == 'inject':
                num[i] = sum(a - c for c, a in l); den[i] = len(l)
            else:
                num[i] = sum(c and not a for c, a in l); den[i] = sum(c for c, a in l)
        arrays[config] = (num, den)
    np.savez(out_p, **{f'{k}_num': v[0] for k, v in arrays.items()}, **{f'{k}_den': v[1] for k, v in arrays.items()})
    return arrays


def job(args):
    model, scenes = args
    return model, per_scene(model, scenes)


def metric(arrays, configs, w):
    """point value and (NB,) replicates of the mean over configs; None if any config is missing."""
    if any(c not in arrays for c in configs):
        return None, None
    pt = np.mean([arrays[c][0].sum() / arrays[c][1].sum() for c in configs])
    with np.errstate(invalid='ignore', divide='ignore'):
        rep = np.mean([(w @ arrays[c][0]) / (w @ arrays[c][1]) for c in configs], axis=0)
    return float(pt), rep


def ci(rep):
    rep = np.asarray(rep, float)
    rep = rep[np.isfinite(rep)]
    return [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))] if len(rep) else [None, None]


def regress(maps, gts, V):
    """c (and b) of V = a + b mAP + c GT; V is (n,) or (n, NB)."""
    X = np.column_stack([np.ones(len(maps)), maps, gts])
    coef = np.linalg.lstsq(X, V, rcond=None)[0]
    return coef[2], coef[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    BOOT.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(E / 'manifest.json'))
    clean = {r['model']: r['mAP'] for r in json.load(open(PM.SUMMARY))
             if r.get('data_version') == 'v2' and r['config'] == 'clean' and r.get('status') == 'ok'}
    bases = {b for _, g, n in PAIRS + EXTRA_PAIRS for b in (g, n)}
    models = sorted({m for _, m in TIER_A} | {m for m, v in meta.items() if v.get('base_model') in bases and not v.get('probe')})
    models = [m for m in models if m in clean and (E / 'paper_metrics' / f'{m}.json').exists()]
    scenes, w = scenes_and_weights()
    data = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for m, arr in ex.map(job, [(m, scenes) for m in models]):
            data[m] = arr
    print(len(data), 'checkpoints,', len(scenes), 'scenes,', NB, 'replicates', flush=True)

    V = {}   # (model, quantity) -> (point, replicates); quantity in car / pedestrian / cyclist / hr
    for m in data:
        for k, cfgs in CLS_CFG.items():
            V[m, k] = metric(data[m], cfgs, w)
        V[m, 'hr'] = metric(data[m], REM, w)

    # ---- Table 7 + Fig. 5a: GT effect at matched accuracy ----
    out = {'protocol': __doc__.split('\n\n')[1], 'pairs': {}, 'pooled': {}}
    rows = []
    reps_by_q = {}
    for label, gt, nogt in PAIRS + EXTRA_PAIRS:
        ck = [(m, 1) for m, v in meta.items() if v.get('base_model') == gt and m in data] + \
             [(m, 0) for m, v in meta.items() if v.get('base_model') == nogt and m in data]
        fin = {g: max(((meta[m]['epoch'], m) for m, gg in ck if gg == g), default=(None, None))[1] for g in (1, 0)}
        pr = {'checkpoints': sorted(m for m, _ in ck), 'final_gt': fin[1], 'final_no_gt': fin[0],
              'clean_mAP_gt': clean.get(fin[1]), 'clean_mAP_no_gt': clean.get(fin[0])}
        for q in ('car', 'pedestrian', 'cyclist', 'hr'):
            use = [(m, g) for m, g in ck if V[m, q][0] is not None]
            entry = {'n_checkpoints': len(use), 'dropped': sorted(m for m, g in ck if V[m, q][0] is None)}
            for g, nm in ((1, 'gt'), (0, 'no_gt')):
                f = fin[g]
                if f and V[f, q][0] is not None:
                    entry[f'final_{nm}'] = V[f, q][0]; entry[f'final_{nm}_ci'] = ci(V[f, q][1])
            if sum(g for _, g in use) >= 2 and sum(1 - g for _, g in use) >= 2:
                maps = np.array([clean[m] for m, _ in use]); gts = np.array([g for _, g in use])
                c, b = regress(maps, gts, np.array([V[m, q][0] for m, _ in use]))
                crep, _ = regress(maps, gts, np.stack([V[m, q][1] for m, _ in use]))
                entry.update(delta=float(c), delta_ci=ci(crep), slope_b=float(b))
                if label in [p[0] for p in PAIRS]:
                    reps_by_q.setdefault(q, {})[label] = (float(c), crep, entry)
            pr[q] = entry
            rows.append(dict(pair=label, quantity=q, n_checkpoints=len(use), final_gt=entry.get('final_gt'),
                             final_no_gt=entry.get('final_no_gt'), delta=entry.get('delta'),
                             delta_lo=(entry.get('delta_ci') or [None])[0],
                             delta_hi=(entry.get('delta_ci') or [None, None])[1], slope_b=entry.get('slope_b')))
        out['pairs'][label] = pr

    for q, d in reps_by_q.items():
        labels = sorted(d)
        pooled_rep = np.nanmean(np.stack([d[l][1] for l in labels]), axis=0)
        fg = [out['pairs'][l][q].get('final_gt') for l in labels]
        fn = [out['pairs'][l][q].get('final_no_gt') for l in labels]
        out['pooled'][q] = {'pairs': labels, 'delta': float(np.mean([d[l][0] for l in labels])),
                            'delta_ci': ci(pooled_rep),
                            'final_gt': float(np.mean([x for x in fg if x is not None])),
                            'final_no_gt': float(np.mean([x for x in fn if x is not None]))}
        rows.append(dict(pair='pooled', quantity=q, n_checkpoints=len(labels), final_gt=out['pooled'][q]['final_gt'],
                         final_no_gt=out['pooled'][q]['final_no_gt'], delta=out['pooled'][q]['delta'],
                         delta_lo=out['pooled'][q]['delta_ci'][0], delta_hi=out['pooled'][q]['delta_ci'][1], slope_b=None))
    labels7 = [p[0] for p in PAIRS]
    out['pooled']['clean_mAP_gt'] = float(np.mean([out['pairs'][l]['clean_mAP_gt'] for l in labels7]))
    out['pooled']['clean_mAP_no_gt'] = float(np.mean([out['pairs'][l]['clean_mAP_no_gt'] for l in labels7]))

    json.dump(out, open(E / 'gt_effect.json', 'w'), indent=1)
    with open(E / 'gt_effect.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

    # ---- Fig. 5a data ----
    pr_file = E / 'paste_ratio.json'
    ratios = json.load(open(pr_file))['pairs'] if pr_file.exists() else {}
    with open(E / 'fig_dose_response_nuscenes.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['pair', 'phantom_class', 'paste_ratio', 'paste_recipe', 'delta_epr', 'ci_lo', 'ci_hi',
                     'n_checkpoints', 'final_epr_gt', 'final_epr_no_gt'])
        for label, _, _ in PAIRS + EXTRA_PAIRS:
            for q in ('car', 'pedestrian', 'cyclist'):
                e = out['pairs'][label][q]
                r = ratios.get(label, {})
                wr.writerow([label, q, r.get(q), r.get('recipe'), e.get('delta'), *(e.get('delta_ci') or [None, None]),
                             e['n_checkpoints'], e.get('final_gt'), e.get('final_no_gt')])

    # ---- Fig. 3 data: trend over Tier A + every Tier B checkpoint ----
    tier_a = {m: l for l, m in TIER_A}
    pair_of = {b: (l, 'gt' if b == g else 'no_gt') for l, g, n in PAIRS + EXTRA_PAIRS for b in (g, n)}
    pts = [m for m in data if V[m, 'car'][0] is not None and V[m, 'hr'][0] is not None]
    a = np.array([clean[m] for m in pts])
    X = np.column_stack([np.ones(len(a)), a])
    grid = np.linspace(a.min(), a.max(), 50)
    trend = {}
    with open(E / 'fig_acc_vs_robustness_nuscenes.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['model', 'detector', 'tier', 'arm', 'epoch', 'total_epochs', 'clean_mAP',
                     'epr_car', 'epr_lo', 'epr_hi', 'er_epr', 'er_epr_lo', 'er_epr_hi',
                     'hr', 'hr_lo', 'hr_hi', 'er_hr', 'er_hr_lo', 'er_hr_hi'])
        fits = {}
        for q in ('car', 'hr'):
            y = np.array([V[m, q][0] for m in pts]); Y = np.stack([V[m, q][1] for m in pts])
            coef = np.linalg.lstsq(X, y, rcond=None)[0]; crep = np.linalg.lstsq(X, Y, rcond=None)[0]
            fits[q] = (coef, crep)
            band = np.column_stack([np.ones(len(grid)), grid]) @ crep
            trend[q] = dict(alpha=float(coef[0]), beta=float(coef[1]), beta_ci=ci(crep[1]),
                            r=float(np.corrcoef(a, y)[0, 1]), n_points=len(pts),
                            grid=grid.tolist(), fit=(coef[0] + coef[1] * grid).tolist(),
                            lo=np.percentile(band, 2.5, axis=1).tolist(), hi=np.percentile(band, 97.5, axis=1).tolist())
        for m in sorted(pts, key=lambda m: (tier_a.get(m, ''), m)):
            v = meta[m]; base = v.get('base_model')
            det, arm = (tier_a[m], 'gt') if m in tier_a else pair_of.get(base, (base, v.get('arm')))
            tier = 'A' + ('+B' if base in pair_of else '') if m in tier_a else 'B'
            row = [m, det, tier, arm, v.get('epoch'), v.get('total_epochs'), clean[m]]
            for q in ('car', 'hr'):
                coef, crep = fits[q]
                pt, rep = V[m, q]
                er = coef[0] + coef[1] * clean[m] - pt
                er_rep = crep[0] + crep[1] * clean[m] - rep
                row += [pt, *ci(rep), er, *ci(er_rep)]
            wr.writerow(row)
    with open(E / 'fig_acc_vs_robustness_trend_nuscenes.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['clean_mAP', 'epr_fit', 'epr_lo', 'epr_hi', 'hr_fit', 'hr_lo', 'hr_hi'])
        for i, g in enumerate(grid):
            wr.writerow([g, trend['car']['fit'][i], trend['car']['lo'][i], trend['car']['hi'][i],
                         trend['hr']['fit'][i], trend['hr']['lo'][i], trend['hr']['hi'][i]])
    out['fig3_trend'] = {q: {k: v for k, v in t.items() if k not in ('grid', 'fit', 'lo', 'hi')} for q, t in trend.items()}
    json.dump(out, open(E / 'gt_effect.json', 'w'), indent=1)

    print(f"{'pair':15s} {'car Delta [CI]':28s} {'HR Delta [CI]':28s} ped Delta  cyc Delta")
    for label in [p[0] for p in PAIRS] + ['pooled']:
        g = out['pooled'] if label == 'pooled' else out['pairs'][label]
        f = lambda q: (f"{g[q]['delta']:+.3f} [{g[q]['delta_ci'][0]:+.3f},{g[q]['delta_ci'][1]:+.3f}]"
                       if q in g and g[q].get('delta') is not None else '-')
        print(f'{label:15s} {f("car"):28s} {f("hr"):28s} {f("pedestrian"):28s} {f("cyclist")}')
    for q, t in out['fig3_trend'].items():
        print(f"Fig3 {q}: beta {t['beta']:+.3f} [{t['beta_ci'][0]:+.3f},{t['beta_ci'][1]:+.3f}] per unit mAP, r = {t['r']:+.2f}, {t['n_points']} points")


if __name__ == '__main__':
    main()
