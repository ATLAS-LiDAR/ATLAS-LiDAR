"""Fill the nuScenes rows of the paper tables from the v2 results (re-runnable).

  tabs/resub_nuscenes_main.tex  Table "ATLAS-nuScenes main results": clean mAP / NDS, car injection
                                EPR (global / relative x easy / medium / hard), removal HR (10-60 deg).
                                Pedestrian / cyclist EPR at the class's own tau_f.
  tabs/resub_gt_sampling.tex    nuScenes rows of the GT-sampling table: clean mAP, mean EPR, mean HR of
                                the GT and no-GT final checkpoints, and Delta at matched accuracy =
                                coefficient c of V = a + b * mAP + c * 1[GT] over the pair's
                                checkpoints (1/4, 1/2, 3/4, final of training), with the 95% paired
                                scene-bootstrap CI from gt_effect.json (gt_effect_bootstrap.py; without
                                that file the point estimate alone). Pooled row: mean over the nuScenes
                                pairs (Waymo pairs to be added). Unfinished pairs keep their placeholders.
  tabs/resub_models.tex         nuScenes tier columns A / B (C: not done).

Metric: EPR / HR at tau_f, BEV center distance <= 2 m, argmax rule (paper_metrics_nuscenes.py).
Tier A = standard-recipe checkpoint (official release where one exists, else our GT run).
Tier B = the GT / no-GT pairs trained from scratch (all checkpoints of both runs).

  python make_paper_tables.py --paper /path/to/overleaf
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from paths import E, SUMMARY
INJ = [f'inject_{m}_car_{d}' for m in ('global', 'relative') for d in ('easy', 'medium', 'hard')]
PEDCYC = [f'inject_{m}_{c}_{d}' for c in ('pedestrian', 'cyclist') for m in ('global', 'relative')
          for d in ('easy', 'medium', 'hard')]       # table column order: Pedestrian G/R x E/M/H, Cyclist
REM = [f'removal_az{a}' for a in (10, 20, 30, 40, 50, 60)]

TIER_A = [('PointPillars', 'pointpillar_official'), ('CenterPoint-PP', 'centerpoint_pp_official'),
          ('SECOND', 'second_official'), ('VoxelNeXt', 'voxelnext_official'),
          ('TransFusion-L', 'transfusion_l_official'), ('CenterPoint', 'centerpoint_gt_ep20'),
          ('CenterFormer', 'centerformer_gt_ep20'), ('DSVT', 'dsvt_gt_ep20'), ('LION', 'lion_gt_ep36'),
          ('PHiM', 'phim_bevfix_gt_ep36'), ('BEVFusion', 'bevfusion_official')]
# GT-sampling pairs: (row label, GT base_model, no-GT base_model)
PAIRS = [('PointPillars', 'pointpillar_gt', 'pointpillar_no_gt'), ('CenterPoint-PP', 'centerpoint_pp_gt', 'centerpoint_pp_no_gt'),
         ('SECOND', 'second_gt', 'second_no_gt'),
         ('VoxelNeXt', 'voxelnext_gt', 'voxelnext_no_gt'), ('TransFusion-L', 'transfusion_l_gt', 'transfusion_l_no_gt'),
         ('CenterPoint', 'centerpoint_gt_self', 'centerpoint_no_gt'), ('CenterFormer', 'centerformer_gt', 'centerformer_no_gt'),
         ('DSVT', 'dsvt_gt_self', 'dsvt_no_gt'), ('LION', 'lion_gt_self', 'lion_no_gt'),
         ('PHiM', 'phim_bevfix_gt', 'phim_bevfix_no_gt'), ('BEVFusion', 'bevfusion_gt', 'bevfusion_no_gt')]
EXTRA_PAIRS = []


def load():
    pm = {(r['model'], r['config']): float(r['value']) for r in csv.DictReader(open(E / 'paper_metrics.csv'))
          if r['value'] not in ('', 'None')}
    clean, meta = {}, {}
    for r in json.load(open(SUMMARY)):
        if r.get('data_version') == 'v2' and r['config'] == 'clean' and r.get('status') == 'ok':
            clean[r['model']] = (r['mAP'], r['NDS'])
    for m, v in json.load(open(E / 'manifest.json')).items():
        meta[m] = v
    return pm, clean, meta


def fmt(x, d=3):
    return r'\phasr' if x is None else f'{x:.{d}f}'


def mark(values, lower_better):
    """\\textbf best, \\underline second best (ties share the mark)."""
    ok = sorted({v for v in values if v is not None}, reverse=not lower_better)
    best, second = (ok + [None, None])[:2]
    return [('b' if v is not None and v == best else 'u' if v is not None and v == second else '') for v in values]


def styled(s, m):
    return rf'\textbf{{{s}}}' if m == 'b' else rf'\underline{{{s}}}' if m == 'u' else s


def replace_row(text, label, new_cells, multicol=False):
    """Replace the cells after `<label>~\\cite{..}` on the first matching row that still has placeholders."""
    pat = re.compile(r'^(\s*&?\s*' + re.escape(label) + r'~\\cite\{[^}]*\}\s*)&(.*?)\\\\\s*$', re.M)
    for m in pat.finditer(text):
        if ('multicolumn' in m.group(2)) != multicol:
            continue
        return text[:m.start()] + m.group(1) + '& ' + ' & '.join(new_cells) + r' \\' + text[m.end():], True
    return text, False


def restore_placeholders(text):
    """Re-running on an already filled table: put every detector row back to placeholders first."""
    out = []
    for line in text.split('\n'):
        m = re.match(r'^(\s*[A-Za-z-]+~\\cite\{[^}]*\}\s*)&(.*)\\\\\s*$', line)
        if m and 'multicolumn' in m.group(2):
            line = m.group(1) + '& \\multicolumn{2}{c}{} & ' + ' & '.join([r'\multicolumn{3}{c}{\phasr}'] * 6) + r' \\'
        elif m:
            line = m.group(1) + '& \\phnus & \\phnus & ' + ' & '.join([r'\phasr'] * 18) + r' \\'
        out.append(line)
    return '\n'.join(out)


def main_table(text, pm, clean):
    cols = {}
    for _, m in TIER_A:
        cols[m] = ([clean.get(m, (None, None))[0], clean.get(m, (None, None))[1]]
                   + [pm.get((m, c)) for c in INJ] + [pm.get((m, c)) for c in PEDCYC] + [pm.get((m, c)) for c in REM])
    n = len(next(iter(cols.values())))
    marks = {m: [''] * n for m in cols}
    for j in range(n):
        vals = [cols[m][j] for m in cols]
        for m, mk in zip(cols, mark(vals, lower_better=j >= 2)):
            marks[m][j] = mk
    for label, m in TIER_A:
        v, mk = cols[m], marks[m]
        inj = [styled(fmt(x), k) for x, k in zip(v[2:20], mk[2:20])]
        cells = [styled(fmt(v[0]), mk[0]), styled(fmt(v[1]), mk[1])] + inj
        text, ok = replace_row(text, label, cells)
        assert ok, f'injection row {label} not found'
        rem = [rf'\multicolumn{{3}}{{c}}{{{styled(fmt(x), k)}}}' for x, k in zip(v[20:], mk[20:])]
        text, ok = replace_row(text, label, [r'\multicolumn{2}{c}{}'] + rem, multicol=True)
        assert ok, f'removal row {label} not found'
    return text


def matched_delta(pm, clean, meta, gt, nogt, configs):
    """c in V = a + b * mAP + c * GT over all checkpoints of the pair (needs >= 2 per arm)."""
    X, y = [], []
    for base, g in ((gt, 1), (nogt, 0)):
        for m, v in meta.items():
            if v.get('base_model') != base or m not in clean or v.get('probe'):
                continue
            vals = [pm.get((m, c)) for c in configs]
            if None in vals:
                continue
            X.append([1, clean[m][0], g]); y.append(np.mean(vals))
    X, y = np.asarray(X), np.asarray(y)
    if len(X) < 4 or X[:, 2].sum() < 2 or (1 - X[:, 2]).sum() < 2:
        return None
    return float(np.linalg.lstsq(X, y, rcond=None)[0][2])


def final_of(meta, base):
    c = [(v['epoch'], m) for m, v in meta.items() if v.get('base_model') == base]
    return max(c)[1] if c else None


def cell_ci(x, lo_hi):
    if x is None:
        return r'\phdelta'
    if not lo_hi or lo_hi[0] is None:
        return f'{x:+.3f}'
    return rf'{x:+.3f}\,{{\scriptsize[{lo_hi[0]:+.3f}, {lo_hi[1]:+.3f}]}}'


POOLED = r'\multicolumn{2}{l}{\textit{Pooled over all pairs}}'
POOLED_NUS = r'\multicolumn{2}{l}{\textit{Pooled over nuScenes pairs}}'


def gt_table(text, pm, clean, meta):
    boot = json.load(open(E / 'gt_effect.json')) if (E / 'gt_effect.json').exists() else None
    nus = text.index(r'\multirow{11}{*}{nuScenes}')
    head, tail = text[:nus], text[nus:]
    filled = []
    for label, gt, nogt in PAIRS:
        fg, fn = final_of(meta, gt), final_of(meta, nogt)
        done = (fg and fn and meta[fg]['epoch'] == meta[fg]['total_epochs'] and fg in clean and fn in clean
                and all((fg, c) in pm for c in INJ + REM))
        if not done:
            continue
        e = [np.mean([pm[(m, c)] for c in INJ]) for m in (fg, fn)]
        h = [np.mean([pm[(m, c)] for c in REM]) for m in (fg, fn)]
        de, dh = matched_delta(pm, clean, meta, gt, nogt, INJ), matched_delta(pm, clean, meta, gt, nogt, REM)
        b = boot['pairs'].get(label) if boot else None
        if b:
            assert abs(b['car']['delta'] - de) < 1e-9 and abs(b['hr']['delta'] - dh) < 1e-9, label
        cells = [f'{100 * clean[fg][0]:.1f}', f'{100 * clean[fn][0]:.1f}', fmt(e[0]), fmt(e[1]),
                 cell_ci(de, b and b['car'].get('delta_ci')), fmt(h[0]), fmt(h[1]),
                 cell_ci(dh, b and b['hr'].get('delta_ci'))]
        tail, ok = replace_row(tail, label, cells)
        assert ok, f'GT row {label} not found'
        filled.append(label)
    # pooled row (nuScenes pairs only until the Waymo pairs are in)
    tail = re.sub(r'^.*Pooled over (?:all|nuScenes) pairs.*$\n?', '', tail, flags=re.M)
    if boot and len(filled) == len(PAIRS):
        P = boot['pooled']
        row = (f"{POOLED_NUS} & {100 * P['clean_mAP_gt']:.1f} & {100 * P['clean_mAP_no_gt']:.1f} & "
               f"{fmt(P['car']['final_gt'])} & {fmt(P['car']['final_no_gt'])} & {cell_ci(P['car']['delta'], P['car']['delta_ci'])} & "
               f"{fmt(P['hr']['final_gt'])} & {fmt(P['hr']['final_no_gt'])} & {cell_ci(P['hr']['delta'], P['hr']['delta_ci'])} \\\\")
    else:
        row = POOLED + r' & \phmap & \phmap & \phasr & \phasr & \phdelta & \phasr & \phasr & \phdelta \\'
    i = tail.index(r'\bottomrule')
    tail = (tail[:i] + '% Pooled: mean over the nuScenes pairs; add a "Pooled over all pairs" row with the Waymo pairs\n'
            + row + '\n' + tail[i:]) if 'Pooled: mean over' not in tail else tail[:i] + row + '\n' + tail[i:]
    return head + tail, filled


def models_table(text, meta, clean, pairs_done):
    nus = text.index(r'\multirow{11}{*}{nuScenes}')
    head, tail = text[:nus], text[nus:]
    for label, m in TIER_A:
        cell = r'(?:\\phtxt|\\checkmark|--)'
        pat = re.compile(r'^(\s*&\s*' + re.escape(label) + r'~\\cite\{[^}]*\}.*?)& ' + cell + ' & ' + cell + ' & ' + cell + r' \\\\', re.M)
        b = r'\checkmark' if label in pairs_done else '--'
        tail, n = pat.subn(lambda mm: mm.group(1) + rf'& \checkmark & {b} & -- \\', tail, count=1)
        assert n == 1, f'models row {label} not found'
    return head + tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paper', required=True)
    args = ap.parse_args()
    P = Path(args.paper)
    pm, clean, meta = load()
    t = (P / 'tabs/resub_nuscenes_main.tex').read_text()
    t = restore_placeholders(t)
    (P / 'tabs/resub_nuscenes_main.tex').write_text(main_table(t, pm, clean))
    t = (P / 'tabs/resub_gt_sampling.tex').read_text()
    t, done = gt_table(t, pm, clean, meta)
    (P / 'tabs/resub_gt_sampling.tex').write_text(t)
    t = (P / 'tabs/resub_models.tex').read_text()
    # Tier B pairs that are complete but have no Table 7 row (CenterPoint-PP)
    extra = [l for l, g, n in EXTRA_PAIRS if (fg := final_of(meta, g)) and (fn := final_of(meta, n))
             and meta[fg]['epoch'] == meta[fg]['total_epochs'] and fg in clean and fn in clean]
    (P / 'tabs/resub_models.tex').write_text(models_table(t, meta, clean, done + extra))
    print('main table: 11 detectors filled (car / pedestrian / cyclist EPR, removal HR, clean mAP/NDS)')
    print('GT table pairs filled:', ', '.join(done))
    print('GT table pairs pending:', ', '.join(l for l, _, _ in PAIRS if l not in done))


if __name__ == '__main__':
    main()
