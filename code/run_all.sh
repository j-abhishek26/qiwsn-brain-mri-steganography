#!/usr/bin/env bash
# Run every experiment reported in the paper, then build tables/figures.
# Kaggle: set the two paths below, enable GPU + Internet (VGG16 weights are downloaded once).
COVER=${COVER:-/kaggle/input/alzhemer/steganogrph_data/roses}
SECRET=${SECRET:-/kaggle/input/alzhemer/steganogrph_data/brain}
EP=${EP:-100}; OUT=${OUT:-results}
run () { name=$1; seed=$2; shift 2
  [ -f "$OUT/${name}_seed${seed}.json" ] && { echo "skip $name/$seed"; return; }
  python qiwsn.py --name "$name" --seed "$seed" --cover_dir "$COVER" --secret_dir "$SECRET" --epochs $EP --out "$OUT" "$@"; }
# main model, 3 seeds (mean +/- across-seed SD)
for s in 0 1 2; do run full $s; done
# ablations (seed 0)
run no_wlat 0 --wavelet 0
run no_wloss 0 --wave_w 0
run no_wavelet 0 --wavelet 0 --wave_w 0
run no_quantum 0 --quantum none
run gauss_quantum 0 --quantum gaussian
run no_adv 0 --adv 0
run no_resid 0 --residual 0
run no_attn 0 --attn 0
# capacity sweep + heavy baseline + noise-aware training
run b8 0 --base 8
run b32 0 --base 32
run b64 0 --base 64
run ddh 0 --arch ddh
run robust 0 --train_noise 4
python make_tables.py --results "$OUT" --figures figures
