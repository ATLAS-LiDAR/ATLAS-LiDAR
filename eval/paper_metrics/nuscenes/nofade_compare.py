"""TransFusion-L final checkpoints: GT without fade vs no-GT, and GT with fade vs no-GT (EPR / HR at
tau_f, paired scene bootstrap, same replicates as gt_effect_bootstrap.py)."""
import gt_effect_bootstrap as G
scenes, w = G.scenes_and_weights()
ms = ['transfusion_l_gt_nofade_ep20', 'transfusion_l_gt_ep20', 'transfusion_l_no_gt_ep20']
D = {m: G.per_scene(m, scenes) for m in ms}
Q = {'car': G.CLS_CFG['car'], 'pedestrian': G.CLS_CFG['pedestrian'], 'cyclist': G.CLS_CFG['cyclist'], 'hr': G.REM}
for q, cfgs in Q.items():
    V = {m: G.metric(D[m], cfgs, w) for m in ms}
    f = lambda a, b: (f'{V[a][0] - V[b][0]:+.3f} [{G.ci(V[a][1] - V[b][1])[0]:+.3f}, {G.ci(V[a][1] - V[b][1])[1]:+.3f}]')
    print(f'{q:10s} noFade-noGT {f(ms[0], ms[2])}   fade-noGT {f(ms[1], ms[2])}   noFade-fade {f(ms[0], ms[1])}')
