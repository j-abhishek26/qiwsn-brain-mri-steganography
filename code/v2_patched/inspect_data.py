#!/usr/bin/env python3
"""Find the two datasets under /kaggle/input, report counts/sizes/duplicates, save a preview grid, write paths.env"""
import os, sys, hashlib, collections, random
from PIL import Image
EXT = ('png', 'jpg', 'jpeg', 'bmp', 'webp', 'tif', 'tiff')
root = sys.argv[1] if len(sys.argv) > 1 else '/kaggle/input'
def imgs(d):
    return [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.lower().endswith(EXT)]
def dirs(d, depth=0):
    out = []
    for x in sorted(os.listdir(d)):
        p = os.path.join(d, x)
        if os.path.isdir(p):
            out.append(p)
            if depth < 3: out += dirs(p, depth + 1)
    return out
tops = dirs(root)
print('Input folders found:', [os.path.relpath(t, root) for t in tops if t.count(os.sep) - root.count(os.sep) <= 2])
def pick(keys):
    for t in tops:
        if any(k in os.path.basename(t).lower() for k in keys): return t
cover, secret = pick(['rose']), pick(['brain', 'mri', 'tumor'])
print('COVER  (roses):', cover); print('SECRET (brain):', secret)
assert cover and secret, 'Could not find both datasets - check they are added to the notebook (Add Input).'
grid = []
for tag, d in (('cover', cover), ('secret', secret)):
    fs = imgs(d); h = collections.defaultdict(list)
    for f in fs: h[hashlib.md5(open(f, 'rb').read()).hexdigest()].append(f)
    uniq = [v[0] for v in h.values()]
    sizes = collections.Counter(); modes = collections.Counter(); bad = 0
    for f in uniq:
        try:
            im = Image.open(f); sizes[im.size] += 1; modes[im.mode] += 1
        except Exception: bad += 1
    folders = collections.Counter(os.path.relpath(os.path.dirname(f), d) for f in uniq)
    print(f'\n[{tag}] files={len(fs)}  unique(by content)={len(uniq)}  unreadable={bad}')
    print('  folders:', dict(folders)); print('  modes:', dict(modes)); print('  most common sizes:', sizes.most_common(4))
    random.seed(0); grid += random.sample(uniq, min(8, len(uniq)))
    globals()[tag + '_n'] = len(uniq)
n = min(cover_n, secret_n); ntr = int(.7 * n); nva = int(.8 * n) - ntr
print(f'\nPairs available = min(cover, secret) = {n}  ->  train {ntr} / val {nva} / test {n - ntr - nva}')
if cover_n < 100 or secret_n < 100: print('WARNING: very few images.')
W = Image.new('RGB', (8 * 128, 2 * 128))
for i, f in enumerate(grid[:16]):
    W.paste(Image.open(f).convert('RGB').resize((128, 128)), ((i % 8) * 128, (i // 8) * 128))
W.save('preview_grid.png'); print('saved preview_grid.png (top row = roses, bottom = brain MRI)')
open('paths.env', 'w').write(f'export COVER="{cover}"\nexport SECRET="{secret}"\n')
