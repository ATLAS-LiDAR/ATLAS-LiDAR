"""E6: Table 7 (GT effect at matched accuracy) with the recipe's final GT checkpoint replaced by the
no-fade continuation for the five detectors whose recipe fades GT sampling (TransFusion-L, CenterFormer,
DSVT, LION, PHiM). Same estimator, checkpoints and bootstrap replicates as gt_effect_bootstrap.py:
Delta = c in V = a + b * mAP + c * 1[GT] over the pair's 1/4, 1/2, 3/4 and final checkpoints.
  recipe   Table 7 as published (final GT checkpoint = recipe with fade)
  nofade   final GT checkpoint = <gt>_nofade (GT sampling kept on through the last epoch)
Pooled = mean over the 11 nuScenes pairs (paired replicates).  Writes gt_effect_nofade.{json,csv}.
Usage: python gt_effect_nofade.py [--workers 16]"""
import argparse, csv, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import gt_effect_bootstrap as G

NOFADE = {'TransFusion-L': 'transfusion_l_gt_nofade_ep20', 'CenterFormer': 'centerformer_gt_nofade_ep20',
          'DSVT': 'dsvt_gt_nofade_ep20', 'LION': 'lion_gt_nofade_ep36', 'PHiM': 'phim_bevfix_gt_nofade_ep36'}
Q = ('car', 'pedestrian', 'cyclist', 'hr')

ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=16); args = ap.parse_args()
meta = json.load(open(G.E / 'manifest.json'))
clean = {r['model']: r['mAP'] for r in json.load(open(G.PM.SUMMARY))
         if r.get('data_version') == 'v2' and r['config'] == 'clean' and r.get('status') == 'ok'}
miss = [m for m in NOFADE.values() if m not in clean]
assert not miss, f'no clean mAP for {miss}'
scenes, w = G.scenes_and_weights()
pairs = {}
for label, gt, nogt in G.PAIRS:
    ck = [(m, 1) for m, v in meta.items() if v.get('base_model') == gt and not v.get('probe')] + \
         [(m, 0) for m, v in meta.items() if v.get('base_model') == nogt and not v.get('probe')]
    ck = [(m, g) for m, g in ck if m in clean and (G.E / 'paper_metrics' / f'{m}.json').exists()]
    pairs[label] = ck
need = sorted({m for ck in pairs.values() for m, _ in ck} | set(NOFADE.values()))
data = {}
with ProcessPoolExecutor(args.workers) as ex:
    for m, arr in ex.map(G.job, [(m, scenes) for m in need]):
        data[m] = arr
V = {(m, q): G.metric(data[m], G.REM if q == 'hr' else G.CLS_CFG[q], w) for m in need for q in Q}


def delta(ck, q):
    use = [(m, g) for m, g in ck if V[m, q][0] is not None]
    if sum(g for _, g in use) < 2 or sum(1 - g for _, g in use) < 2:
        return None
    maps = np.array([clean[m] for m, _ in use]); gts = np.array([g for _, g in use])
    c, b = G.regress(maps, gts, np.array([V[m, q][0] for m, _ in use]))
    crep, _ = G.regress(maps, gts, np.stack([V[m, q][1] for m, _ in use]))
    return float(c), crep


out, rows, reps = {}, [], {}
for label, ck in pairs.items():
    fin_gt = max((meta[m]['epoch'], m) for m, g in ck if g == 1)[1]
    variants = {'recipe': ck}
    if label in NOFADE:
        variants['nofade'] = [(NOFADE[label], 1) if m == fin_gt else (m, g) for m, g in ck]
    for var, c in variants.items():
        fg = NOFADE[label] if var == 'nofade' else fin_gt
        fn = max((meta[m]['epoch'], m) for m, g in c if g == 0)[1]
        for q in Q:
            d = delta(c, q)
            if d is None:
                continue
            reps.setdefault((var, q), {})[label] = d
            row = dict(pair=label, variant=var, quantity=q, final_gt_ckpt=fg, final_gt=V[fg, q][0],
                       final_no_gt=V[fn, q][0], mAP_gt=clean[fg], mAP_no_gt=clean[fn],
                       delta=d[0], delta_lo=G.ci(d[1])[0], delta_hi=G.ci(d[1])[1])
            rows.append(row); out.setdefault(label, {}).setdefault(var, {})[q] = row
# pooled over the 11 nuScenes pairs: nofade variant uses recipe values for the 6 non-fading pairs
for var in ('recipe', 'nofade'):
    for q in Q:
        d = {l: reps.get((var, q), {}).get(l) or reps[('recipe', q)][l] for l in reps[('recipe', q)]}
        pt = float(np.mean([v[0] for v in d.values()])); rep = np.nanmean(np.stack([v[1] for v in d.values()]), axis=0)
        rows.append(dict(pair='pooled', variant=var, quantity=q, delta=pt, delta_lo=G.ci(rep)[0], delta_hi=G.ci(rep)[1]))
        out.setdefault('pooled', {}).setdefault(var, {})[q] = rows[-1]
    for subset, labels in (('pooled_fading5', list(NOFADE)),):
        for q in Q:
            d = [(reps.get((var, q), {}).get(l) or reps[('recipe', q)][l]) for l in labels]
            rep = np.nanmean(np.stack([v[1] for v in d]), axis=0)
            rows.append(dict(pair=subset, variant=var, quantity=q, delta=float(np.mean([v[0] for v in d])),
                             delta_lo=G.ci(rep)[0], delta_hi=G.ci(rep)[1]))
json.dump(out, open(G.E / 'gt_effect_nofade.json', 'w'), indent=1, default=str)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(G.E / 'gt_effect_nofade.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
fmt = lambda r: f"{r['delta']:+.3f} [{r['delta_lo']:+.3f},{r['delta_hi']:+.3f}]"
print(f"{'pair':16s} {'variant':7s} " + ' '.join(f'{q:>24s}' for q in Q))
for r0 in [r for r in rows if r['quantity'] == 'car']:
    l, var = r0['pair'], r0['variant']
    cells = [next((fmt(r) for r in rows if r['pair'] == l and r['variant'] == var and r['quantity'] == q), '-') for q in Q]
    print(f"{l:16s} {var:7s} " + ' '.join(f'{c:>24s}' for c in cells))
