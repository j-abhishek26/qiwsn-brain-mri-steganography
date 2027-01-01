#!/usr/bin/env python3
"""Plain-text summary of every finished run -> RESULTS_SUMMARY.txt (read this first; send it to your prof with results/ and figures/)."""
import glob, json, os, sys
res = sys.argv[1] if len(sys.argv) > 1 else 'results'
rows = []
for f in sorted(glob.glob(os.path.join(res, '*.json'))):
    j = json.load(open(f)); t = j['test']; s = j['steganalysis']; at = j.get('attempts', [])
    rows.append((j['name'], j['seed'], t['n_test'], t['psnr_st'][0], t['psnr_de'][0], t['ssim_st'][0], t['ssim_de'][0],
                 s['acc'], s['auc'], s['pe'], j['best_epoch'], len(at), j['train_time_s'] / 60, j['efficiency']['params']))
H = f"{'run':<15}{'seed':>4}{'n':>4}{'stegoPSNR':>10}{'decPSNR':>9}{'stegoSSIM':>10}{'decSSIM':>8}{'detACC':>7}{'AUC':>6}{'P_E':>6}{'bestEp':>7}{'tries':>6}{'min':>6}{'params':>10}"
L = ['QIWSN results summary (test set; detector columns come from the independent steganalyser)', H, '-' * len(H)]
for r in rows:
    L.append(f"{r[0]:<15}{r[1]:>4}{r[2]:>4}{r[3]:>10.2f}{r[4]:>9.2f}{r[5]:>10.4f}{r[6]:>8.4f}{r[7]:>7.2f}{r[8]:>6.2f}{r[9]:>6.2f}{r[10]:>7}{r[11]:>6}{r[12]:>6.1f}{r[13]:>10}")
L += ['', 'Checks:']
exp = ['full'] * 3 + ['no_wlat', 'no_wloss', 'no_wavelet', 'no_quantum', 'gauss_quantum', 'no_adv', 'no_resid', 'no_attn', 'b8', 'b32', 'b64', 'ddh', 'robust']
have = [r[0] for r in rows]
missing = [n for n in set(exp) if have.count(n) < exp.count(n)]
L.append(f"  runs finished: {len(rows)}/16" + (f"  MISSING: {missing}" if missing else '  (all present)'))
bad = [f"{r[0]}/{r[1]}" for r in rows if r[4] < 20]
L.append('  runs with decoded PSNR < 20 dB (did not learn to hide/reveal): ' + (', '.join(bad) or 'none'))
det = [f"{r[0]}/{r[1]}" for r in rows if r[7] >= 0.95 and r[4] >= 20]
L.append('  working runs whose stego images the independent detector separates from covers with >=95% accuracy (do NOT claim undetectability): ' + (', '.join(det) or 'none'))
retry = [f"{r[0]}/{r[1]} ({r[11]} tries)" for r in rows if r[11] > 1]
L.append('  runs that needed a restart (report this in the paper): ' + (', '.join(retry) or 'none'))
fb = []
for f in glob.glob(os.path.join(res, '*.json')):
    j = json.load(open(f))
    if any(a['adv_w'] == 0 and a['attempt'] > 1 for a in j.get('attempts', [])): fb.append(j['name'] + '/' + str(j['seed']))
L.append('  runs that fell back to NO adversary: ' + (', '.join(fb) or 'none'))
open('RESULTS_SUMMARY.txt', 'w').write('\n'.join(L)); print('\n'.join(L))
