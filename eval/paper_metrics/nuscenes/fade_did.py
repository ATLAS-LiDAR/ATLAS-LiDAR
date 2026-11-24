"""Fade difference-in-differences for TransFusion-L: (GT ep_b - GT ep_a) - (noGT ep_b - noGT ep_a),
paired scene bootstrap (same replicates as gt_effect_bootstrap.py). Usage: python fade_did.py"""
import numpy as np
import gt_effect_bootstrap as G
scenes, w = G.scenes_and_weights()
ms = [f'transfusion_l_{a}_ep{e}' for a in ('gt', 'no_gt') for e in (15, 16, 20)]
D = {m: G.per_scene(m, scenes) for m in ms}
Q = {'car': G.CLS_CFG['car'], 'pedestrian': G.CLS_CFG['pedestrian'], 'cyclist': G.CLS_CFG['cyclist'], 'hr': G.REM}
for a, b in ((15, 16), (15, 20)):
    print(f'epoch {a} -> {b}')
    for q, cfgs in Q.items():
        V = {m: G.metric(D[m], cfgs, w) for m in ms}
        dg = V[f'transfusion_l_gt_ep{b}'][0] - V[f'transfusion_l_gt_ep{a}'][0]
        dn = V[f'transfusion_l_no_gt_ep{b}'][0] - V[f'transfusion_l_no_gt_ep{a}'][0]
        rg = V[f'transfusion_l_gt_ep{b}'][1] - V[f'transfusion_l_gt_ep{a}'][1]
        rn = V[f'transfusion_l_no_gt_ep{b}'][1] - V[f'transfusion_l_no_gt_ep{a}'][1]
        f = lambda x, r: f'{x:+.3f} [{G.ci(r)[0]:+.3f}, {G.ci(r)[1]:+.3f}]'
        print(f'  {q:10s} GT {f(dg, rg)}   noGT {f(dn, rn)}   DiD {f(dg - dn, rg - rn)}')
