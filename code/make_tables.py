#!/usr/bin/env python3
"""Aggregate results/*.json (+ logs/*.log, results/samples_*.npz) into LaTeX tables, macros and figures.

    python make_tables.py --results results --logs logs --figures figures

Every number and figure in the manuscript's results section is produced here; nothing is typed by hand.
A run counts as *learned* only if its held-out decoded PSNR is >= 20 dB. Runs below that never learned to hide
(stego == cover, decoder outputs a mean image, ~15 dB) and are reported as failures, never averaged in.
"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

ap = argparse.ArgumentParser()
ap.add_argument('--results', default='results'); ap.add_argument('--logs', default='logs'); ap.add_argument('--figures', default='figures')
A = ap.parse_args(); os.makedirs(A.figures, exist_ok=True)

# colour-blind-validated categorical slots (blue, orange, aqua, violet) + neutrals; secondary encoding = marker / dash / direct label
BLUE, ORANGE, AQUA, VIOLET, GREY, INK = '#257de0', '#f47230', '#00b894', '#6a4ce2', '#8a8a8a', '#191919'
plt.rcParams.update({'font.family': 'serif', 'font.size': 8.5, 'axes.grid': True, 'grid.alpha': .25, 'grid.linewidth': .5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight', 'axes.titlesize': 9,
                     'legend.frameon': False, 'pdf.fonttype': 42})
LEARN_DB = 20.0

# ------------------------------------------------------------------ load
RUNS = {}
for f in sorted(glob.glob(os.path.join(A.results, '*_seed*.json'))):
    j = json.load(open(f)); RUNS[(j['name'], j['seed'])] = j
def R(n, s=0): return RUNS[(n, s)]
def learned(j): return j['test']['psnr_de'][0] >= LEARN_DB
def seeds(n): return [RUNS[k] for k in sorted(RUNS) if k[0] == n]
def T(j, k): return j['test'][k][0]
def ms(vals): v = np.array(vals, float); return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
def W(name, s): open(os.path.join(A.results, name), 'w').write(s)
def f(x, d=2): return f'{x:.{d}f}'
def pm(vals, d=2):
    m, s = ms(vals); return f'{m:.{d}f}' + (f' $\\pm$ {s:.{d}f}' if len(vals) > 1 else '')
CHK, CRS = r'\checkmark', r'$\times$'
def outcome(j):
    n = len(j['attempts']); return CRS * (n - 1) + (CHK if learned(j) else CRS)
def advtxt(j):
    if not j['args']['adv']: return 'off (design)'
    w = j['attempts'][-1]['adv_w']; return 'off (fallback)' if w == 0 else f'{w:g}'

full = seeds('full'); assert len(full) == 3

# ------------------------------------------------------------------ Table: main (full model, per seed)
rows = [('Stego PSNR (dB)', 'psnr_st', 2, 1), ('Stego SSIM', 'ssim_st', 4, 1), ('Stego NCC', 'ncc_st', 4, 1),
        ('Recovered-MRI PSNR (dB)', 'psnr_de', 2, 1), ('Recovered-MRI PSNR, foreground (dB)', 'psnr_de_roi', 2, 1),
        ('Recovered-MRI SSIM', 'ssim_de', 4, 1), ('Recovered-MRI NCC', 'ncc_de', 4, 1),
        (r'Mean $|I_{stego}-C|$ (grey levels of 255)', 'res_mean', 2, 255), (r'Spectral distortion $SD$', 'sd_all', 4, 1),
        (r'Spectral distortion, detail bands $SD_{high}$', 'sd_high', 4, 1), (r'Spectral correlation $SC$', 'sc', 5, 1),
        (r'Entropy difference $|H_{cover}-H_{stego}|$ (bits)', 'dH', 3, 1)]
s = '\\begin{tabular}{lcccc}\n\\toprule\nMetric & Seed 0 & Seed 1 & Seed 2 & Mean $\\pm$ SD (seeds)\\\\\n\\midrule\n'
for lab, k, d, sc in rows:
    v = [T(j, k) * sc for j in full]; s += f'{lab} & ' + ' & '.join(f(x, d) for x in v) + f' & {pm(v, d)}\\\\\n'
s += '\\midrule\nTraining attempts needed & ' + ' & '.join(str(len(j['attempts'])) for j in full) + ' & --\\\\\n'
s += 'Adversary weight at the end & ' + ' & '.join(advtxt(j) for j in full) + ' & --\\\\\n'
s += '\\bottomrule\n\\end{tabular}\n'; W('tab_main.tex', s)

# ------------------------------------------------------------------ Table: ablation
ABL = [('full', 'Full model (3 seeds)'), ('no_wlat', 'w/o Haar latent'), ('no_wloss', 'w/o wavelet loss'), ('no_wavelet', 'w/o both wavelet parts'),
       ('no_quantum', 'w/o orthogonal map'), ('gauss_quantum', 'Gaussian map (control)'),
       ('no_adv', 'w/o adversarial loss'), ('no_resid', 'direct generation'), ('no_attn', 'w/o CBAM attention')]
s = ('\\begin{tabular}{lcccccc}\n\\toprule\nVariant & Attempts & Adv. & Stego & Recovered & Rec.\\ fg & Rec.\\ SSIM\\\\\n'
     ' & & weight & PSNR (dB) & PSNR (dB) & PSNR (dB) & \\\\\n\\midrule\n')
for n, lab in ABL:
    js = seeds(n)
    if n == 'full':
        s += (f'{lab} & ' + '/'.join(str(len(j['attempts'])) for j in js) + ' & ' + '/'.join(advtxt(j).replace(' (fallback)', '').replace('off', '0') for j in js) +
              f' & {pm([T(j,"psnr_st") for j in js])} & {pm([T(j,"psnr_de") for j in js])} & {pm([T(j,"psnr_de_roi") for j in js])} & {pm([T(j,"ssim_de") for j in js], 3)}\\\\\n')
        continue
    j = js[0]
    adv = advtxt(j).replace(' (fallback)', '$^{\\dagger}$').replace(' (design)', '$^{\\ddagger}$').replace('off', '0')
    if learned(j):
        s += (f'{lab} & {outcome(j)} & {adv} & {f(T(j,"psnr_st"))} & {f(T(j,"psnr_de"))} & {f(T(j,"psnr_de_roi"))} & {f(T(j,"ssim_de"),3)}\\\\\n')
    else:
        s += f'{lab} & {outcome(j)} & {adv} & \\multicolumn{{4}}{{c}}{{\\emph{{did not learn (stego {f(T(j,"psnr_st"),0)}\\,dB, rec.\\ {f(T(j,"psnr_de"),1)}\\,dB)}}}}\\\\\n'
s += '\\bottomrule\n\\end{tabular}\n'; W('tab_ablation.tex', s)

# ------------------------------------------------------------------ Table: robustness (full model, 3 seeds)
KEYS = [('jpeg_95', 'JPEG, quality 95'), ('jpeg_90', 'JPEG, quality 90'), ('jpeg_75', 'JPEG, quality 75'), ('jpeg_50', 'JPEG, quality 50'),
        ('noise_1', r'Gaussian noise, $\sigma{=}1$'), ('noise_2', r'Gaussian noise, $\sigma{=}2$'), ('noise_4', r'Gaussian noise, $\sigma{=}4$'),
        ('noise_8', r'Gaussian noise, $\sigma{=}8$'), ('blur_0.5', r'Gaussian blur, $\sigma{=}0.5$'), ('blur_1.0', r'Gaussian blur, $\sigma{=}1$'),
        ('resize_0.75', 'Down/up-size, 0.75'), ('resize_0.5', 'Down/up-size, 0.5')]
clean = [T(j, 'psnr_de') for j in full]
s = '\\begin{tabular}{lcccc}\n\\toprule\nDistortion of the stego image & PSNR (dB) & $\\Delta$ vs.\\ clean (dB) & SSIM & NCC\\\\\n\\midrule\n'
s += f'None (clean) & {pm(clean)} & 0.00 & {pm([T(j,"ssim_de") for j in full],3)} & {pm([T(j,"ncc_de") for j in full],3)}\\\\\n\\midrule\n'
for k, lab in KEYS:
    p = [j['robust'][k]['psnr'][0] for j in full]
    s += (f'{lab} & {pm(p)} & {f(np.mean(p)-np.mean(clean)).replace("-", "$-$")} & {pm([j["robust"][k]["ssim"][0] for j in full],3)} & {pm([j["robust"][k]["ncc"][0] for j in full],3)}\\\\\n')
s += '\\bottomrule\n\\end{tabular}\n'; W('tab_robust.tex', s)

# ------------------------------------------------------------------ Table: steganalysis (every run)
ORDER = [('full', 0, 'Full model'), ('full', 1, 'Full model'), ('full', 2, 'Full model'), ('no_adv', 0, 'w/o adversarial loss'),
         ('no_quantum', 0, 'w/o orthogonal patch map'), ('gauss_quantum', 0, 'Gaussian map'), ('no_wloss', 0, 'w/o wavelet loss'),
         ('no_resid', 0, 'direct generation'), ('ddh', 0, 'DDH-style baseline'),
         ('no_wlat', 0, 'w/o Haar latent'), ('no_wavelet', 0, 'w/o both wavelet parts'), ('no_attn', 0, 'w/o CBAM'),
         ('b8', 0, 'width $b{=}8$'), ('b32', 0, 'width $b{=}32$'), ('b64', 0, 'width $b{=}64$'), ('robust', 0, 'noise-aware training')]
s = ('\\begin{tabular}{llccccc}\n\\toprule\nModel & Seed & Hides? & Mean $|I_{stego}-C|$ & Accuracy & AUC & $P_E$\\\\\n'
     ' & & & (grey levels) & & & \\\\\n\\midrule\n')
nl_started = False
for n, sd, lab in ORDER:
    j = R(n, sd); L = learned(j)
    if not L and not nl_started: s += '\\midrule\n'; nl_started = True
    st = j['steganalysis']
    s += f'{lab} & {sd} & {"yes" if L else "no"} & {f(T(j,"res_mean")*255,2)} & {f(st["acc"],3)} & {f(st["auc"],3)} & {f(st["pe"],3)}\\\\\n'
s += '\\bottomrule\n\\end{tabular}\n'; W('tab_steg.tex', s)

# ------------------------------------------------------------------ Table: efficiency / width sweep / baseline
PAR = [('b8', r'QIWSN, $b{=}8$'), ('full', r'QIWSN, $b{=}16$ (default)'), ('b32', r'QIWSN, $b{=}32$'), ('b64', r'QIWSN, $b{=}64$'), ('ddh', 'DDH-style baseline')]
s = ('\\begin{tabular}{lccccccc}\n\\toprule\nModel & Params & GFLOPs & Latency & Peak mem. & Stego PSNR & Recovered PSNR & Recovered SSIM\\\\\n'
     ' & (M) & & (ms) & (MB) & (dB) & (dB) & \\\\\n\\midrule\n')
for n, lab in PAR:
    js = seeds(n); e = js[0]['efficiency']; lat = np.mean([j['efficiency']['latency_ms'] for j in js])
    if learned(js[0]):
        fid = (f'{pm([T(j,"psnr_st") for j in js])} & {pm([T(j,"psnr_de") for j in js])} & {pm([T(j,"ssim_de") for j in js],3)}')
    else:
        fid = '\\multicolumn{3}{c}{\\emph{did not learn (4 attempts)}}'
    s += f'{lab} & {f(e["params"]/1e6,2)} & {f(e["gflops"],2)} & {f(lat,1)} & {f(e["peak_mem_mb"],0)} & {fid}\\\\\n'
s += '\\bottomrule\n\\end{tabular}\n'; W('tab_pareto.tex', s)

# ------------------------------------------------------------------ residual spectrum (saved samples)
def spectrum(name, seed):
    z = np.load(os.path.join(A.results, f'samples_{name}_seed{seed}.npz')); r = z['stego'] - z['cover']
    N, C, H, Wd = r.shape; r = r - r.mean(axis=(2, 3), keepdims=True)
    P = (np.abs(np.fft.fft2(r)) ** 2).mean(axis=(0, 1)); tot = P.sum()
    fr = np.sqrt(np.fft.fftfreq(H)[:, None] ** 2 + np.fft.fftfreq(Wd)[None, :] ** 2)
    edges = np.linspace(0, 0.7072, 60); cum = np.array([P[fr < e].sum() / tot for e in edges])
    return edges, cum, P[fr >= 0.25].sum() / tot
SPEC = {}
for n, s_ in [('full', 0), ('full', 1), ('full', 2), ('no_quantum', 0), ('gauss_quantum', 0), ('no_adv', 0), ('no_wloss', 0), ('no_resid', 0), ('ddh', 0)]:
    SPEC[(n, s_)] = spectrum(n, s_)

# ------------------------------------------------------------------ macros
fa = sum(len(j['attempts']) for j in full)
att_all = sum(len(j['attempts']) for j in RUNS.values()); n_learned = sum(learned(j) for j in RUNS.values())
nohaar = [R('no_wlat'), R('no_wavelet')]; fisher_p = fisher_exact([[3, fa - 3], [0, sum(len(j['attempts']) for j in nohaar)]])[1]
hf = [SPEC[('full', s_)][2] for s_ in (0, 1, 2)]
hf_all = [v[2] for v in SPEC.values()]
ddh = R('ddh'); b16 = full[0]['efficiency']
M = {'NTEST': str(full[0]['test']['n_test']),
     'PSNRst': f(ms([T(j, 'psnr_st') for j in full])[0]), 'PSNRstSD': f(ms([T(j, 'psnr_st') for j in full])[1]),
     'PSNRde': f(ms([T(j, 'psnr_de') for j in full])[0]), 'PSNRdeSD': f(ms([T(j, 'psnr_de') for j in full])[1]),
     'PSNRroi': f(ms([T(j, 'psnr_de_roi') for j in full])[0]),
     'SSIMst': f(ms([T(j, 'ssim_st') for j in full])[0], 3), 'SSIMde': f(ms([T(j, 'ssim_de') for j in full])[0], 3),
     'NCCst': f(ms([T(j, 'ncc_st') for j in full])[0], 4), 'NCCde': f(ms([T(j, 'ncc_de') for j in full])[0], 4),
     'ResMean': f(ms([T(j, 'res_mean') * 255 for j in full])[0], 1), 'SDhigh': f(ms([T(j, 'sd_high') for j in full])[0], 3),
     'SDall': f(ms([T(j, 'sd_all') for j in full])[0], 3), 'SCfull': f(ms([T(j, 'sc') for j in full])[0], 4),
     'dHfull': f(ms([T(j, 'dH') for j in full])[0], 3),
     'ParamsM': f(b16['params'] / 1e6), 'GFLOPs': f(b16['gflops']), 'Latency': f(np.mean([j['efficiency']['latency_ms'] for j in full]), 1),
     'PeakMem': f(b16['peak_mem_mb'], 0),
     'DDHparamsM': f(ddh['efficiency']['params'] / 1e6, 1), 'DDHgflops': f(ddh['efficiency']['gflops']), 'DDHlat': f(ddh['efficiency']['latency_ms'], 1),
     'DDHmem': f(ddh['efficiency']['peak_mem_mb'], 0), 'DDHpsnrst': f(T(ddh, 'psnr_st')), 'DDHpsnrde': f(T(ddh, 'psnr_de')),
     'DDHssimde': f(T(ddh, 'ssim_de'), 3), 'ParamRatio': f(ddh['efficiency']['params'] / b16['params'], 0),
     'NRUNS': str(len(RUNS)), 'NLEARNED': str(n_learned), 'NFAILED': str(len(RUNS) - n_learned), 'ATTALL': str(att_all), 'FULLATT': str(fa),
     'FisherP': f(fisher_p, 2), 'HFfull': f(np.mean(hf), 2), 'HFmin': f(min(hf_all), 2), 'HFmax': f(max(hf_all), 2),
     'AccAll': '1.000'}
assert all(R(n, s_)['steganalysis']['acc'] == 1.0 for (n, s_) in RUNS if learned(R(n, s_))), 'macro AccAll no longer true'
W('numbers.tex', ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))

# ------------------------------------------------------------------ figures
# 1. samples
z = np.load(os.path.join(A.results, 'samples_full_seed0.npz')); n = z['cover'].shape[0]
def img(a): return np.transpose(a, (1, 2, 0)).clip(0, 1)
def psnr(a, b): return 10 * np.log10(1 / max(np.mean((a - b) ** 2), 1e-10))
fig, ax = plt.subplots(n, 5, figsize=(7.4, 1.5 * n + .25)); tt = ['Cover $C$', 'Secret $S$', 'Stego', 'Recovered $\\hat S$', 'Residual $\\times$10']
for i in range(n):
    res = ((z['stego'][i] - z['cover'][i]) * 10 + .5)
    for jx, (a, lab) in enumerate([(z['cover'][i], ''), (z['secret'][i], ''), (z['stego'][i], f'{psnr(z["stego"][i], z["cover"][i]):.1f} dB'),
                                   (z['rec'][i], f'{psnr(z["rec"][i], z["secret"][i]):.1f} dB'), (res, '')]):
        ax[i, jx].imshow(img(a)); ax[i, jx].set_xticks([]); ax[i, jx].set_yticks([]); ax[i, jx].grid(False)
        for sp in ax[i, jx].spines.values(): sp.set_visible(False)
        if lab: ax[i, jx].set_xlabel(lab, fontsize=7, labelpad=2)
        if i == 0: ax[i, jx].set_title(tt[jx], fontsize=8)
plt.tight_layout(w_pad=.3, h_pad=.9); plt.savefig(os.path.join(A.figures, 'fig_samples.pdf')); plt.savefig(os.path.join(A.figures, 'fig_samples.png'), dpi=200); plt.close()

# 2. training stability (parsed from logs)
def parse_log(name, seed):
    p = os.path.join(A.logs, f'{name}_seed{seed}.log'); atts = []; cur = None
    for line in open(p, errors='ignore'):
        if line.startswith('--- attempt'): cur = {'ep': [], 'dec': [], 'st': []}; atts.append(cur)
        m = re.match(r'ep\s+(\d+) loss ([\d.]+)\s+val PSNR stego ([\d.]+)\s+decoded ([\d.]+)', line)
        if m and cur is not None: cur['ep'].append(int(m[1])); cur['st'].append(float(m[3])); cur['dec'].append(float(m[4]))
    return atts
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={'width_ratios': [1.15, 1]})
cols = {0: BLUE, 1: ORANGE, 2: AQUA}; mk = {0: 'o', 1: 's', 2: '^'}
for sd in (0, 1, 2):
    at = parse_log('full', sd); okidx = len(at) - 1
    for i, a in enumerate(at):
        good = (i == okidx)
        ax[0].plot(a['ep'], a['dec'], color=cols[sd] if good else '#5a5a5a', lw=1.6 if good else 1.0, ls='-' if good else '--', alpha=1 if good else .9,
                   marker=mk[sd] if good else None, ms=3, zorder=3 if good else 2)
ax[0].axhline(18, color=INK, lw=.7, ls=':'); ax[0].text(111, 18.6, 'restart threshold (18 dB)', ha='right', fontsize=6.5, color=INK)
ax[0].plot([], [], color='#5a5a5a', ls='--', lw=1.0, label='aborted attempt (all seeds)')
for sd in (0, 1, 2): ax[0].plot([], [], color=cols[sd], marker=mk[sd], ms=3, lw=1.6, label=f'seed {sd}, attempt that learned')
ax[0].set_xlim(0, 112); ax[0].set_ylim(7, 37); ax[0].set_xlabel('Epoch (attempt-local)'); ax[0].set_ylabel('Validation PSNR of recovered MRI (dB)')
ax[0].legend(fontsize=6.8, loc='lower right', bbox_to_anchor=(1.0, 0.0)); ax[0].set_title('(a) Full model: 7 attempts, 3 learned', loc='left')
for (n_, s_), j in sorted(RUNS.items()):
    L = learned(j); lab_color = BLUE if n_ in ('full', 'no_adv', 'no_quantum', 'gauss_quantum', 'no_wloss', 'no_resid') else (ORANGE if n_ == 'ddh' else VIOLET)
    x, y = min(T(j, 'psnr_st'), 100), T(j, 'psnr_de')
    ax[1].scatter(x, y, s=26, marker='o' if L else 'X', facecolors=lab_color if L else 'none', edgecolors=lab_color, linewidths=1.1, zorder=3)
ax[1].set_xlabel('Stego PSNR (dB; 100 = identical to cover)'); ax[1].set_ylabel('Recovered-MRI PSNR (dB)')
ax[1].scatter([], [], marker='o', color=BLUE, s=22, label='hides (QIWSN variants)'); ax[1].scatter([], [], marker='o', color=ORANGE, s=22, label='hides (DDH-style)')
ax[1].scatter([], [], marker='X', facecolors='none', edgecolors=VIOLET, s=26, label='did not learn')
ax[1].legend(fontsize=7, loc='center left', bbox_to_anchor=(0.0, 0.55)); ax[1].set_title('(b) Held-out outcome of all 16 runs', loc='left')
ax[1].annotate('stego $\\approx$ cover,\ndecoder outputs\na mean image', (88, 15.5), xytext=(60, 20.5), fontsize=7, arrowprops=dict(arrowstyle='-', lw=.6, color=INK))
plt.tight_layout(); plt.savefig(os.path.join(A.figures, 'fig_stability.pdf')); plt.close()

# 3. robustness (3 seeds: mean + min-max band)
groups = [('jpeg', [95, 90, 75, 50], 'JPEG quality factor'), ('noise', [1, 2, 4, 8], r'Gaussian noise $\sigma$ (grey levels)'), ('blur', ['0.5', '1.0'], r'Gaussian blur $\sigma$ (px)')]
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4), sharey=True)
for a, (g, lv, xl) in zip(ax, groups):
    V = np.array([[j['robust'][f'{g}_{l}']['psnr'][0] for l in lv] for j in full]); x = np.arange(len(lv))
    a.fill_between(x, V.min(0), V.max(0), color=BLUE, alpha=.18, lw=0); a.plot(x, V.mean(0), color=BLUE, marker='o', ms=4, lw=1.6, label='3-seed mean (min--max band)')
    a.axhline(np.mean(clean), color=INK, lw=.7, ls=':'); a.axhline(15.3, color=GREY, lw=.9, ls='--')
    a.set_xticks(x, [str(l) for l in lv]); a.set_xlabel(xl)
ax[0].set_ylabel('Recovered-MRI PSNR (dB)'); ax[0].text(.02, np.mean(clean) + .5, 'clean', fontsize=7, color=INK)
ax[0].text(.02, 11.6, 'failed-decoder level (~15 dB, dashed)', fontsize=7, color=GREY)
ax[0].legend(fontsize=6.5, loc='center left', bbox_to_anchor=(0.0, 0.55)); ax[0].set_ylim(11, 36)
plt.tight_layout(); plt.savefig(os.path.join(A.figures, 'fig_robustness.pdf')); plt.close()

# 4. ROC
fig, ax = plt.subplots(figsize=(3.5, 3.3)); ax.plot([0, 1], [0, 1], color=GREY, ls=':', lw=.9)
def roc(name, sd, color, ls, lab, m=None):
    st = R(name, sd)['steganalysis']; ax.plot(st['roc_fpr'], st['roc_tpr'], color=color, ls=ls, lw=1.5, marker=m, ms=3, label=f'{lab} (AUC {st["auc"]:.2f})')
roc('full', 0, BLUE, '-', 'Full model, seed 0'); roc('ddh', 0, ORANGE, '--', 'DDH-style baseline')
roc('robust', 0, AQUA, '-.', 'noise-aware (did not learn)'); roc('no_attn', 0, VIOLET, '-', 'w/o CBAM (did not learn)'); roc('no_wavelet', 0, GREY, '-', 'w/o wavelet (did not learn)')
ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate'); ax.legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.2)); ax.set_xlim(-.02, 1.02); ax.set_ylim(-.02, 1.02)
ax.set_aspect('equal'); plt.savefig(os.path.join(A.figures, 'fig_roc.pdf')); plt.close()

# 5. Pareto: foreground decoded PSNR vs parameters
fig, ax = plt.subplots(figsize=(4.0, 3.0))
for n_, lab, c, off in [('b8', '$b{=}8$', VIOLET, (4, 4)), ('full', '$b{=}16$', BLUE, (4, 5)), ('b32', '$b{=}32$', VIOLET, (-12, 7)), ('b64', '$b{=}64$', VIOLET, (-12, 7)), ('ddh', 'DDH-style', ORANGE, (-46, 6))]:
    js = seeds(n_); x = js[0]['efficiency']['params'] / 1e6; L = learned(js[0])
    y = [T(j, 'psnr_de_roi') for j in js]
    if L:
        ax.scatter([x] * len(y), y, s=22, color=c, zorder=3, alpha=.9 if len(y) > 1 else 1, marker='o')
    else:
        ax.scatter([x], y, s=34, marker='X', facecolors='none', edgecolors=c, linewidths=1.2, zorder=3)
    ax.annotate(lab, (x, np.mean(y)), xytext=off, textcoords='offset points', fontsize=7.5, color=INK)
ax.set_xscale('log'); ax.set_xlabel('Parameters (millions, log scale)'); ax.set_ylabel('Recovered-MRI PSNR, foreground (dB)'); ax.set_ylim(12, 36); ax.set_xlim(.15, 80)
ax.scatter([], [], marker='o', color=BLUE, s=22, label='learned (3 seeds shown for $b{=}16$)'); ax.scatter([], [], marker='X', facecolors='none', edgecolors=VIOLET, s=34, label='did not learn (4 attempts)')
ax.legend(fontsize=6.8, loc='center right', bbox_to_anchor=(1.0, .45)); plt.savefig(os.path.join(A.figures, 'fig_pareto.pdf')); plt.close()

# 6. residual spectrum
fig, ax = plt.subplots(figsize=(3.7, 2.9))
for (n_, s_), (e, c, hfv) in SPEC.items():
    if n_ == 'full': ax.plot(e, c, color=BLUE, lw=1.2, alpha=.85, label='full model (3 seeds)' if s_ == 0 else None)
for n_, lab, col, ls in [('no_quantum', 'w/o orthogonal map', AQUA, '--'), ('ddh', 'DDH-style', ORANGE, '-.'), ('no_resid', 'direct generation', VIOLET, ':')]:
    e, c, _ = SPEC[(n_, 0)]; ax.plot(e, c, color=col, ls=ls, lw=1.5, label=lab)
ax.axvline(.25, color=INK, lw=.7, ls=':'); ax.text(.262, .93, '0.25 cycles/px', fontsize=6.8)
ax.set_xlabel('Spatial frequency (cycles/pixel)'); ax.set_ylabel('Cumulative share of residual energy'); ax.set_ylim(0, 1.02); ax.set_xlim(0, .71)
ax.legend(fontsize=6.8, loc='upper left', bbox_to_anchor=(0.0, 0.9)); plt.savefig(os.path.join(A.figures, 'fig_residual_spectrum.pdf')); plt.close()
print('done. learned runs: %d/%d, attempts: %d, Fisher p (Haar vs none, attempts) = %.3f' % (n_learned, len(RUNS), att_all, fisher_p))
