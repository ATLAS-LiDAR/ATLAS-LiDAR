"""E1 / E2 vs the fade probe checkpoints. EPR at tau_f with paired scene bootstrap CIs (gt_effect_bootstrap
replicates); cyclist also at fixed tau = 0.1 (point). Gaps are vs the no-GT run's final checkpoint.
  E1  <det>_gt_e1ft_ep4: fade-final GT ckpt + 4 epochs without GT sampling, constant LR
  E2  phim_bevfix_gt_fadegtonly_ep36: PHiM recipe with the fade turning off only gt_sampling
Usage: python e1e2_compare.py  (skips checkpoints not evaluated yet)"""
import csv, json
import numpy as np
import gt_effect_bootstrap as G

SETS = {'LION': [('noGT', 'lion_no_gt_ep36'), ('nofade', 'lion_gt_nofade_ep36'), ('fade', 'lion_gt_self_ep36'),
                 ('E1', 'lion_gt_e1ft_ep4')],
        'PHiM': [('noGT', 'phim_bevfix_no_gt_ep36'), ('nofade', 'phim_bevfix_gt_nofade_ep36'), ('fade', 'phim_bevfix_gt_ep36'),
                 ('E2', 'phim_bevfix_gt_fadegtonly_ep36'), ('E1', 'phim_bevfix_gt_e1ft_ep4')]}
summ = json.load(open(G.PM.SUMMARY))
MAP = {r['model']: r['mAP'] for r in summ if r.get('config') == 'clean' and r.get('status') == 'ok'}
rows = list(csv.DictReader(open(G.E / 'paper_metrics.csv')))
scenes, w = G.scenes_and_weights()
for det, ms in SETS.items():
    ms = [(k, m) for k, m in ms if (G.E / 'paper_metrics' / f'{m}.json').exists()]
    D = {k: G.per_scene(m, scenes) for k, m in ms}
    print(f'\n=== {det}')
    print('  mAP     ' + '  '.join(f'{k}={100 * MAP[m]:.1f}' if m in MAP else f'{k}=?' for k, m in ms))
    c01 = {k: np.mean([float(r['value_tau0.1']) for r in rows if r['model'] == m and r['target_class'] == 'bicycle' and r['metric'] == 'EPR'] or [np.nan]) for k, m in ms}
    print('  cyc@0.1 ' + '  '.join(f'{k}={v:.3f}' for k, v in c01.items()))
    for q in ('car', 'pedestrian', 'cyclist'):
        V = {k: G.metric(D[k], G.CLS_CFG[q], w) for k, _ in ms}
        print(f'  {q:10s} ' + '  '.join(f'{k}={V[k][0]:.3f}' for k, _ in ms))
        print(f'  {"":10s} gap vs noGT: ' + '  '.join(
            f'{k} {V[k][0] - V["noGT"][0]:+.3f} [{G.ci(V[k][1] - V["noGT"][1])[0]:+.3f},{G.ci(V[k][1] - V["noGT"][1])[1]:+.3f}]'
            for k, _ in ms if k != 'noGT'))
