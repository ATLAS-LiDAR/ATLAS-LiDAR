"""Fade probe across the five fading detectors. CPU only. Usage: python fade_probe.py
Per detector: GT run at the last pre-fade epoch (pre), first post-fade epoch (post) and final epoch
(fade, the recipe's checkpoint); the no-fade continuation's final epoch (nofade); the no-GT run at the
same epochs. EPR at tau_f (paper metric) with paired scene bootstrap CIs (same replicates as
gt_effect_bootstrap.py); cyclist EPR also at fixed tau = 0.1 (point estimate, paper_metrics.csv).
  gap_pre   GT_pre - noGT_pre                 vulnerability before the fade
  DiD       (GT_post-GT_pre)-(noGT_post-noGT_pre)   effect of one epoch without GT sampling
  gap_fin   GT_fade - noGT_final              what the recipe's checkpoint still carries
  gap_nof   GT_nofade - noGT_final            GT sampling kept on to the end
  repair    GT_fade - GT_nofade               what the fade removes (same epoch count)
"""
import csv, json
import numpy as np
import gt_effect_bootstrap as G

DET = [('TransFusion-L', 'transfusion_l_gt', 'transfusion_l_gt_nofade', 'transfusion_l_no_gt', 15, 16, 20),
       ('CenterFormer', 'centerformer_gt', 'centerformer_gt_nofade', 'centerformer_no_gt', 15, 16, 20),
       ('DSVT', 'dsvt_gt_self', 'dsvt_gt_nofade', 'dsvt_no_gt', 16, 17, 20),
       ('LION', 'lion_gt_self', 'lion_gt_nofade', 'lion_no_gt', 32, 33, 36),
       ('PHiM', 'phim_bevfix_gt', 'phim_bevfix_gt_nofade', 'phim_bevfix_no_gt', 31, 32, 36)]
Q = [('car', G.CLS_CFG['car']), ('pedestrian', G.CLS_CFG['pedestrian']), ('cyclist', G.CLS_CFG['cyclist'])]
rows = list(csv.DictReader(open(G.E / 'paper_metrics.csv')))
summ = json.load(open(G.PM.SUMMARY))
MAP = {r['model']: r.get('mAP') for r in summ if r.get('config') == 'clean' and r.get('status') == 'ok'}


def cyc01(m):
    v = [float(r['value_tau0.1']) for r in rows if r['model'] == m and r['target_class'] == 'bicycle' and r['metric'] == 'EPR']
    return np.mean(v) if len(v) == 6 else np.nan


def taucyc(m):
    return json.load(open(G.E / 'paper_metrics' / f'{m}.json'))['tau_f'].get('bicycle|2.0')


scenes, w = G.scenes_and_weights()
f = lambda x, r: f'{x:+.3f} [{G.ci(r)[0]:+.3f},{G.ci(r)[1]:+.3f}]'
out = {}
for name, gt, nf, ng, pre, post, fin in DET:
    ms = {'GT_pre': f'{gt}_ep{pre}', 'GT_post': f'{gt}_ep{post}', 'GT_fade': f'{gt}_ep{fin}', 'GT_nofade': f'{nf}_ep{fin}',
          'noGT_pre': f'{ng}_ep{pre}', 'noGT_post': f'{ng}_ep{post}', 'noGT_final': f'{ng}_ep{fin}'}
    D = {k: G.per_scene(m, scenes) for k, m in ms.items()}
    print(f'\n=== {name}  (pre ep{pre}, post ep{post}, final ep{fin})')
    print('  mAP        ' + '  '.join(f'{k}={100 * MAP[m]:.1f}' if MAP.get(m) else f'{k}=?' for k, m in ms.items()))
    print('  cyc tau_f  ' + '  '.join(f'{k}={taucyc(m)}' for k, m in ms.items()))
    print('  cyc@0.1    ' + '  '.join(f'{k}={cyc01(m):.3f}' for k, m in ms.items()))
    for q, cfgs in Q:
        V = {k: G.metric(D[k], cfgs, w) for k in ms}
        p = {k: v[0] for k, v in V.items()}; r = {k: v[1] for k, v in V.items()}
        print(f'  {q:10s} ' + '  '.join(f'{k}={p[k]:.3f}' for k in ms))
        d = lambda a, b: (p[a] - p[b], r[a] - r[b])
        did = (p['GT_post'] - p['GT_pre'] - p['noGT_post'] + p['noGT_pre'], r['GT_post'] - r['GT_pre'] - r['noGT_post'] + r['noGT_pre'])
        print(f'  {"":10s} gap_pre {f(*d("GT_pre", "noGT_pre"))}  DiD {f(*did)}  gap_fin {f(*d("GT_fade", "noGT_final"))}'
              f'  gap_nof {f(*d("GT_nofade", "noGT_final"))}  repair {f(*d("GT_fade", "GT_nofade"))}')
