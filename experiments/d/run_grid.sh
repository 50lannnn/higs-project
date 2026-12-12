#!/bin/bash
# Part D: experiment grid, steps x CFG x method, SDXL, on the same RTX 3080 10GB as Part B.
#
#   bash experiments/d/run_grid.sh                      # everything (see docs/d/RUN_GRID.md)
#   N=300 bash experiments/d/run_grid.sh                # fewer prompts
#   METHODS="cfg higs" bash experiments/d/run_grid.sh   # first pass: only CFG vs paper HiGS
#   STEPS=20 CFGS="2.5 5" bash experiments/d/run_grid.sh
#   bash experiments/d/run_grid.sh score                # only (re)score + compare + table
#
# Cells: steps in $STEPS x CFG scale in $CFGS. Methods per cell:
#   cfg    plain CFG
#   higs   paper HiGS (Table 11: w 1.75, eta 1, t in (0.4, 1], alpha 0.5, Rc 0.05)
#   w2.75  paper HiGS with w = 2.75 (control for M1: same w, no adaptation)
#   m1     Part B's M1, w 2.75, beta 0.5 (configs/sdxl_temporal_m1.yaml); its per-step
#          reference ||dD|| is calibrated per cell on the dev set (see refs below)
# Prompts: HPSv2 benchmark, prompts.n=$N prompts.seed=0, image i uses seed i
#   -> with N=500 this is exactly Part B's test500 set.
# Every run in this grid must come from this one machine with these settings.
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export IR_PY=${IR_PY:-"conda run --no-capture-output -n higs-ir python"}
N=${N:-500}
STEPS=${STEPS:-"20 10 30"}     # 20 first: the paper's setting
CFGS=${CFGS:-"2.5 5 7.5"}      # low = paper setting, mid, high (Part C: 7.5 alone beats paper HiGS)
METHODS=${METHODS:-"cfg higs w2.75 m1"}
OFF=${OFF:-"sampling.batch_size=1 model.cpu_offload=true"}   # 10GB: VAE decode OOMs otherwise (same as B)
OUT=${OUT:-outputs/grid}
CAL=${CAL:-outputs/grid_cal}
RES=${RES:-results/d_grid_compare.csv}
REUSE_B=${REUSE_B:-1}          # link Part B's outputs/test500 runs for the s20_cfg2.5 cell
TEST="prompts.n=$N prompts.seed=0 $OFF"
DEV="prompts.n=100 prompts.seed=1 $OFF"
T=configs/sdxl_temporal.yaml   # all features off = paper HiGS, bit-identical
mkdir -p results

n_png() { ls "$1"/*.png 2>/dev/null | wc -l; }

# M1's reference table for one cell -> prints its path.
# B calibrated CFG 2.5 at 10/20/30 steps on this machine; other CFGs are calibrated here
# (paper HiGS + trace on the 100-prompt dev set, then analysis/b_trace.py).
refs() {
  local S=$1 G=$2
  local B=results/b_refs_sdxl_s${S}_dev100.json
  if [ "$G" = "2.5" ] && [ -f "$B" ]; then echo "$B"; return; fi
  local R=results/d_refs_sdxl_s${S}_cfg${G}_dev100.json
  if [ ! -f "$R" ]; then
    local C=$CAL/s${S}_cfg${G}
    rm -rf "$C"   # b_trace.py needs a fresh, uninterrupted run (generation g == image idx)
    echo "== calibrate M1 refs: steps $S, CFG $G" >&2
    $PY scripts/generate.py $T --set output.dir=$C higs.trace=$C/trace.csv \
        sampling.steps=$S sampling.cfg=$G $DEV >&2
    $PY analysis/b_trace.py $C > /dev/null
    cp $C/trace_refs.json "$R"
  fi
  echo "$R"
}

# gen <cell dir> <method> <steps> <cfg>
gen() {
  local D=$1 M=$2 S=$3 G=$4
  local d=$D/$M
  if [ "$REUSE_B" = 1 ] && [ "$S" = 20 ] && [ "$G" = 2.5 ] && [ "$N" = 500 ] && [ ! -e "$d" ]; then
    local b=$M; [ "$M" = m1 ] && b=m1_b0.5_w2.75
    if [ -d outputs/test500/$b ] && [ "$(n_png outputs/test500/$b)" = 500 ]; then
      mkdir -p "$D" && ln -s "$(realpath outputs/test500/$b)" "$d"
      echo "== reuse Part B: outputs/test500/$b -> $d"
    fi
  fi
  if [ "$(n_png $d)" = "$N" ]; then echo "== done $d"; return; fi
  local c r args=()
  case $M in
    cfg)   c=configs/sdxl_cfg.yaml ;;
    higs)  c=$T ;;
    w2.75) c=$T; args=(higs.w_higs=2.75) ;;
    m1)    r=$(refs $S $G); c=configs/sdxl_temporal_m1.yaml; args=(higs.norm_ref=$r) ;;
    *) echo "unknown method $M"; exit 1 ;;
  esac
  echo "== $(date '+%m-%d %H:%M') generate $d"
  $PY scripts/generate.py $c --set output.dir=$d sampling.steps=$S sampling.cfg=$G $TEST "${args[@]}"
}

score_cell() {
  local D=$1 tag=$2 dirs=()
  for M in $METHODS; do [ -d $D/$M ] && dirs+=($D/$M); done
  [ ${#dirs[@]} = 0 ] && return
  $PY -m eval.score_all "${dirs[@]}"
  for p in "cfg higs" "cfg m1" "higs w2.75" "higs m1" "w2.75 m1"; do
    set -- $p
    [ -f $D/$1/scores_all.csv ] && [ -f $D/$2/scores_all.csv ] &&
      $PY -m eval.compare_all $D/$1 $D/$2 --tag $tag --out $RES
  done
  return 0
}

for S in $STEPS; do
  for G in $CFGS; do
    tag=s${S}_cfg${G}; D=$OUT/$tag
    if [ "${1:-all}" != score ]; then
      for M in $METHODS; do gen $D $M $S $G; done
    fi
    score_cell $D $tag
  done
done
[ -f $RES ] && $PY -m eval.grid_table --compare $RES --out results/d_grid_table
echo "GRID_DONE $(date '+%m-%d %H:%M')"
