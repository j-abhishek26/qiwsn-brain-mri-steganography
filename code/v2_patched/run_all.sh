#!/usr/bin/env bash
# Usage: COVER=<roses> SECRET=<brain> EP=100 EXTRA="..." [PART=all|A|B] bash run_all.sh
# PART=A / PART=B split the 16 runs into two halves so they can run on two GPUs at once.
COVER=${COVER:?set COVER}; SECRET=${SECRET:?set SECRET}
EP=${EP:-100}; OUT=${OUT:-results}; EXTRA=${EXTRA:-}; DRY=${DRY:-0}; PART=${PART:-all}
A_SET=" full no_wlat no_wloss no_wavelet no_quantum ddh "
B_SET=" gauss_quantum no_adv no_resid no_attn b8 b32 b64 robust "
mkdir -p "$OUT" logs; FAILED=""
want () { case "$PART" in all) return 0;; A) [[ "$A_SET" == *" $1 "* ]];; B) [[ "$B_SET" == *" $1 "* ]];; esac; }
run () { name=$1; seed=$2; shift 2
  want "$name" || return
  if [ -f "$OUT/${name}_seed${seed}.json" ]; then echo "skip $name/$seed (done)"; return; fi
  echo "=== $name seed $seed  ($(date +%H:%M:%S)) ==="
  cmd=(python -u qiwsn.py --name "$name" --seed "$seed" --cover_dir "$COVER" --secret_dir "$SECRET" --epochs "$EP" --out "$OUT" $EXTRA "$@")
  if [ "$DRY" = 1 ]; then echo "${cmd[@]}"; return; fi
  "${cmd[@]}" 2>&1 | tee "logs/${name}_seed${seed}.log"
  [ -f "$OUT/${name}_seed${seed}.json" ] || { FAILED="$FAILED ${name}/${seed}"; echo "!!! $name/$seed FAILED"; }
}
for s in 0 1 2; do run full $s; done
run no_wlat 0 --wavelet 0
run no_wloss 0 --wave_w 0
run no_wavelet 0 --wavelet 0 --wave_w 0
run no_quantum 0 --quantum none
run gauss_quantum 0 --quantum gaussian
run no_adv 0 --adv 0
run no_resid 0 --residual 0
run no_attn 0 --attn 0
run b8 0 --base 8
run b32 0 --base 32
run b64 0 --base 64
run ddh 0 --arch ddh
run robust 0 --train_noise 4
echo "PART $PART FINISHED. FAILED RUNS:${FAILED:- none}"
if [ "$DRY" != 1 ] && [ "$PART" = all ]; then python make_tables.py --results "$OUT" --figures figures; fi
