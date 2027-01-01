#!/usr/bin/env python3
"""Aggregate results/*.json -> results/tab_*.tex, results/numbers.tex and figures/*.pdf
Usage:  python make_tables.py --results results --figures figures
Every number in the paper's new tables/figures comes from here; nothing is typed by hand."""
import argparse, glob, json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); ap.add_argument('--figures', default='figures')
A = ap.parse_args(); os.makedirs(A.figures, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.grid': True, 'grid.alpha': .3, 'savefig.bbox': 'tight',
                     'axes.spines.top': False, 'axes.spines.right': False})

R = {}
for f in sorted(glob.glob(os.path.join(A.results, '*.json'))):
    j = json.load(open(f)); R.setdefault(j['name'], []).append(j)


def have(n): return n in R


def get(n, path):
    """returns (mean over seeds of the per-image mean, mean per-image SD, SD of seed means)"""
    v = []
    for j in R[n]:
        d = j
        for p in path: d = d[p]
        v.append(d)
    v = np.array(v, dtype=float)
    if v.ndim == 1: return float(v.mean()), 0.0, float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return float(v[:, 0].mean()), float(v[:, 1].mean()), float(v[:, 0].std(ddof=1)) if len(v) > 1 else 0.0


def fmt(n, path, d=2, sd=True):
    if not have(n): return r'\tbd'
    m, s, _ = get(n, path); return f'{m:.{d}f}' + (f' $\\pm$ {s:.{d}f}' if sd and s > 0 else '')


def scalar(n, path, d=2, scale=1.0):
    if not have(n): return r'\tbd'
    return f'{get(n, path)[0] * scale:.{d}f}'


def write(name, s): open(os.path.join(A.results, name), 'w').write(s)


T = lambda *p: ('test',) + p
# ---------------------------------------------------------------- main table
rows = [('Stego PSNR (dB)', 'psnr_st', 2), ('Stego SSIM', 'ssim_st', 4), ('Stego NCC', 'ncc_st', 4),
        ('Decoded PSNR (dB)', 'psnr_de', 2), ('Decoded PSNR, MRI foreground (dB)', 'psnr_de_roi', 2),
        ('Decoded SSIM', 'ssim_de', 4), ('Decoded NCC', 'ncc_de', 4),
        ('Mean $|I_{stego}-C|$ (grey levels$/255$)', 'res_mean', 4), ('Spectral distortion $SD_{all}$', 'sd_all', 4),
        ('Spectral distortion, high bands $SD_{high}$', 'sd_high', 4), ('Spectral correlation $SC$', 'sc', 5),
        ('$|H_{cover}-H_{stego}|$ (bits)', 'dH', 4)]
s = '\\begin{tabular}{lc}\n\\toprule\nMetric & Mean $\\pm$ SD (test set)\\\\\n\\midrule\n'
for lab, k, d in rows: s += f'{lab} & {fmt("full", ("test", k), d)}\\\\\n'
s += '\\bottomrule\n\\end{tabular}\n'; write('tab_main.tex', s)

# ---------------------------------------------------------------- ablation
abl = [('full', 'Full QIWSN'), ('no_wlat', 'w/o Haar latent'), ('no_wloss', 'w/o wavelet loss'), ('no_wavelet', 'w/o both wavelet parts'),
       ('no_quantum', 'w/o quantum-inspired map'), ('gauss_quantum', 'Gaussian (non-orthogonal) map'),
       ('no_adv', 'w/o adversarial loss'), ('no_resid', 'direct generation (no residual)'), ('no_attn', 'w/o CBAM attention')]
s = '\\begin{tabular}{lccccc}\n\\toprule\nVariant & Params (M) & Stego PSNR & Dec.\\ PSNR & Dec.\\ PSNR (ROI) & Steg.\\ $P_E$\\\\\n\\midrule\n'
for n, lab in abl:
    s += (f'{lab} & {scalar(n, ("efficiency", "params"), 3, 1e-6)} & {fmt(n, T("psnr_st"), 2, False)} & {fmt(n, T("psnr_de"), 2, False)} & '
          f'{fmt(n, T("psnr_de_roi"), 2, False)} & {scalar(n, ("steganalysis", "pe"), 3)}\\\\\n')
s += '\\bottomrule\n\\end{tabular}\n'; write('tab_ablation.tex', s)

# ---------------------------------------------------------------- pareto / efficiency
par = [('b8', 'QIWSN, $b{=}8$'), ('full', 'QIWSN, $b{=}16$'), ('b32', 'QIWSN, $b{=}32$'), ('b64', 'QIWSN, $b{=}64$'), ('ddh', 'DDH-style baseline')]
s = '\\begin{tabular}{lccccccc}\n\\toprule\nModel & Params (M) & GFLOPs & Latency (ms) & Peak mem (MB) & Stego PSNR & Dec.\\ PSNR & Dec.\\ SSIM\\\\\n\\midrule\n'
for n, lab in par:
    s += (f'{lab} & {scalar(n, ("efficiency", "params"), 2, 1e-6)} & {scalar(n, ("efficiency", "gflops"), 2)} & {scalar(n, ("efficiency", "latency_ms"), 1)} & '
          f'{scalar(n, ("efficiency", "peak_mem_mb"), 0)} & {fmt(n, T("psnr_st"), 2, False)} & {fmt(n, T("psnr_de"), 2, False)} & {fmt(n, T("ssim_de"), 4, False)}\\\\\n')
s += '\\bottomrule\n\\end{tabular}\n'; write('tab_pareto.tex', s)

# ---------------------------------------------------------------- steganalysis
st = [('full', 'QIWSN (full)'), ('no_adv', 'QIWSN w/o adversarial loss'), ('no_wavelet', 'QIWSN w/o wavelet parts'),
      ('no_quantum', 'QIWSN w/o quantum-inspired map'), ('ddh', 'DDH-style baseline')]
s = '\\begin{tabular}{lccc}\n\\toprule\nGenerator & Accuracy & AUC & $P_E$\\\\\n\\midrule\n'
for n, lab in st:
    s += f'{lab} & {scalar(n, ("steganalysis", "acc"), 3)} & {scalar(n, ("steganalysis", "auc"), 3)} & {scalar(n, ("steganalysis", "pe"), 3)}\\\\\n'
s += '\\bottomrule\n\\end{tabular}\n'; write('tab_steg.tex', s)

# ---------------------------------------------------------------- robustness
keys = [('jpeg_95', 'JPEG QF=95'), ('jpeg_90', 'JPEG QF=90'), ('jpeg_75', 'JPEG QF=75'), ('jpeg_50', 'JPEG QF=50'),
        ('noise_1', 'Gauss. $\\sigma$=1'), ('noise_2', 'Gauss. $\\sigma$=2'), ('noise_4', 'Gauss. $\\sigma$=4'), ('noise_8', 'Gauss. $\\sigma$=8'),
        ('blur_0.5', 'Blur $\\sigma$=0.5'), ('blur_1.0', 'Blur $\\sigma$=1.0'), ('resize_0.75', 'Resize 0.75'), ('resize_0.5', 'Resize 0.5')]
s = '\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Standard training} & \\multicolumn{2}{c}{Noise-aware training}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nDistortion & PSNR (dB) & NCC & PSNR (dB) & NCC\\\\\n\\midrule\n'
s += f'None (clean) & {scalar("full", T("psnr_de"))} & {scalar("full", T("ncc_de"), 4)} & {scalar("robust", T("psnr_de"))} & {scalar("robust", T("ncc_de"), 4)}\\\\\n'
for k, lab in keys:
    s += (f'{lab} & {scalar("full", ("robust", k, "psnr"))} & {scalar("full", ("robust", k, "ncc"), 4)} & '
          f'{scalar("robust", ("robust", k, "psnr"))} & {scalar("robust", ("robust", k, "ncc"), 4)}\\\\\n')
s += '\\bottomrule\n\\end{tabular}\n'; write('tab_robust.tex', s)

# ---------------------------------------------------------------- numbers.tex (macros used in abstract / text)
M = {'PSNRst': scalar('full', T('psnr_st')), 'PSNRde': scalar('full', T('psnr_de')), 'PSNRroi': scalar('full', T('psnr_de_roi')),
     'SSIMst': scalar('full', T('ssim_st'), 4), 'SSIMde': scalar('full', T('ssim_de'), 4), 'NCCst': scalar('full', T('ncc_st'), 4),
     'NCCde': scalar('full', T('ncc_de'), 4), 'PEfull': scalar('full', ('steganalysis', 'pe'), 3), 'AUCfull': scalar('full', ('steganalysis', 'auc'), 3),
     'ParamsM': scalar('full', ('efficiency', 'params'), 2, 1e-6), 'GFLOPs': scalar('full', ('efficiency', 'gflops'), 2),
     'Latency': scalar('full', ('efficiency', 'latency_ms'), 1), 'NTEST': str(R['full'][0]['test']['n_test']) if have('full') else r'\tbd',
     'PSNRstSD': f"{get('full', T('psnr_st'))[1]:.2f}" if have('full') else r'\tbd'}
write('numbers.tex', ''.join(f'\\renewcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))

# ---------------------------------------------------------------- figures
if have('full'):
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    groups = [('jpeg', [95, 90, 75, 50], 'JPEG quality factor'), ('noise', [1, 2, 4, 8], 'Gaussian noise $\\sigma$ (of 255)'), ('blur', [0.5, 1.0], 'Gaussian blur $\\sigma$')]
    for a, (g, lv, xl) in zip(ax, groups):
        for n, lab, c in (('full', 'Standard training', '#c0392b'), ('robust', 'Noise-aware training', '#1f4e79')):
            if have(n): a.plot(range(len(lv)), [get(n, ('robust', f'{g}_{l}', 'psnr'))[0] for l in lv], 'o-', c=c, label=lab)
        a.set_xticks(range(len(lv)), [str(l) for l in lv]); a.set_xlabel(xl); a.set_ylabel('Decoded PSNR (dB)')
    ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(A.figures, 'fig_robustness.pdf')); plt.close()

    fig, ax = plt.subplots(figsize=(3.4, 3.2)); ax.plot([0, 1], [0, 1], 'k:', lw=.8)
    for n, lab in (('full', 'QIWSN'), ('no_adv', 'w/o adv.'), ('ddh', 'DDH-style')):
        if have(n): ax.plot(R[n][0]['steganalysis']['roc_fpr'], R[n][0]['steganalysis']['roc_tpr'], label=f"{lab} (AUC {R[n][0]['steganalysis']['auc']:.2f})")
    ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate'); ax.legend(fontsize=7); plt.savefig(os.path.join(A.figures, 'fig_roc.pdf')); plt.close()

    fig, ax = plt.subplots(figsize=(4, 3))
    for n, lab in par:
        if have(n):
            ax.scatter(get(n, ('efficiency', 'params'))[0] / 1e6, get(n, T('psnr_de_roi'))[0], s=40); ax.annotate(lab.replace('$', ''), (get(n, ('efficiency', 'params'))[0] / 1e6, get(n, T('psnr_de_roi'))[0]), fontsize=7, xytext=(3, 3), textcoords='offset points')
    ax.set_xscale('log'); ax.set_xlabel('Parameters (M, log)'); ax.set_ylabel('Decoded PSNR, MRI foreground (dB)'); plt.savefig(os.path.join(A.figures, 'fig_pareto.pdf')); plt.close()

    f = glob.glob(os.path.join(A.results, 'samples_full_seed0.npz'))
    if f:
        z = np.load(f[0]); n = z['cover'].shape[0]; cols = ['cover', 'secret', 'stego', 'rec', 'residual10x']
        tt = ['Cover', 'Secret', 'Stego', 'Recovered', 'Residual $\\times$10']
        fig, ax = plt.subplots(n, 5, figsize=(8, 1.7 * n))
        for i in range(n):
            for j, c in enumerate(cols):
                ax[i, j].imshow(np.transpose(z[c][i], (1, 2, 0)).clip(0, 1)); ax[i, j].axis('off')
                if i == 0: ax[i, j].set_title(tt[j], fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(A.figures, 'fig_samples.pdf')); plt.close()
print('tables and figures written; runs found:', {k: len(v) for k, v in R.items()})
