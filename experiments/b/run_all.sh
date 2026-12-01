#!/bin/bash
# Part B: reproduce every number in docs/b/PART_B.md (SDXL, RTX 3080 10GB: ~30 GPU hours).
#   bash experiments/b/run_all.sh [dev|test|steps|all]
# 10GB GPUs need model.cpu_offload=true (VAE decode OOM otherwise; same math, slower).
# With >=16GB drop it, but then re-run EVERY run you compare (same machine + settings).
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-python}
OFF=${OFF:-"sampling.batch_size=1 model.cpu_offload=true"}
DEV="prompts.n=100 prompts.seed=1 $OFF"
TEST="prompts.n=500 prompts.seed=0 $OFF"
HO="prompts.n=100 prompts.seed=0 $OFF"
REF=results/b_refs_sdxl_s20_dev100.json
M1="higs.norm_beta=0.5 higs.factor_min=0.5 higs.factor_max=2.0"
CLIP="higs.factor_min=0.5 higs.factor_max=2.0"

gen() {  # out_dir config overrides...
  local d=$1 c=$2; shift 2
  [ -f $d/scores_hpsv2.1.csv ] && { echo "skip $d"; return; }
  rm -f $d/trace.csv
  local tr=""; [[ $c == *temporal* ]] && tr="higs.trace=$d/trace.csv"
  $PY scripts/generate.py $c --set output.dir=$d $tr "$@"
  $PY -m eval.hpsv2_score $d --version v2.1
}
cmp() { $PY scripts/compare.py $1 $2 --scores scores_hpsv2.1.csv --out $3; }

dev() {
  local O=outputs/dev100 T=configs/sdxl_temporal.yaml
  gen $O/cfg configs/sdxl_cfg.yaml $DEV
  gen $O/higs $T $DEV
  cmp $O/cfg $O/higs results/b_dev100.csv
  # reference ||dD|| / change / cos per step, from the paper baseline on the DEV set
  $PY analysis/b_trace.py $O/higs --cfg $O/cfg && cp $O/higs/trace_refs.json $REF
  local runs=(
    "m1_b0.5 higs.norm_beta=0.5 higs.norm_ref=$REF $CLIP"
    "m2dev_g2 higs.cos_gamma=2.0 higs.cos_ref=$REF $CLIP"
    "biascorr higs.bias_correct=true"
    "m1_b1.0 higs.norm_beta=1.0 higs.norm_ref=$REF $CLIP"
    "alpha_chg_k1 higs.alpha_mode=change higs.change_ref=$REF higs.kappa=1.0"
    "w2.25 higs.w_higs=2.25" "w1.25 higs.w_higs=1.25"
    "sched_linear higs.schedule=linear" "sched_const higs.schedule=constant"
    "m2dev_g4 higs.cos_gamma=4.0 higs.cos_ref=$REF $CLIP"
    "m2raw_g0.5 higs.cos_gamma=0.5 $CLIP"
    "w2.75 higs.w_higs=2.75" "w3.25 higs.w_higs=3.25"
    "m1_b0.5_w2.25 higs.w_higs=2.25 higs.norm_beta=0.5 higs.norm_ref=$REF $CLIP"
    "alpha_chg_k1_w2.25 higs.w_higs=2.25 higs.alpha_mode=change higs.change_ref=$REF higs.kappa=1.0"
    "m1_b1.0_w2.25 higs.w_higs=2.25 higs.norm_beta=1.0 higs.norm_ref=$REF $CLIP"
    "m1_b0.5_w2.75 higs.w_higs=2.75 higs.norm_beta=0.5 higs.norm_ref=$REF $CLIP"
    "m1_b0.5_w3.25 higs.w_higs=3.25 higs.norm_beta=0.5 higs.norm_ref=$REF $CLIP"
    "m1_b1.0_w2.75 higs.w_higs=2.75 higs.norm_beta=1.0 higs.norm_ref=$REF $CLIP"
    "m1_b0.25_w2.75 higs.w_higs=2.75 higs.norm_beta=0.25 higs.norm_ref=$REF $CLIP"
    "m1_b0.5_w3.75 higs.w_higs=3.75 higs.norm_beta=0.5 higs.norm_ref=$REF $CLIP"
  )
  for r in "${runs[@]}"; do
    set -- $r; local n=$1; shift
    gen $O/$n $T $DEV "$@" && cmp $O/higs $O/$n results/b_dev100.csv
  done
  for p in "w2.25 m1_b0.5_w2.25" "w2.25 m1_b1.0_w2.25" "w2.25 alpha_chg_k1_w2.25" "w2.75 m1_b0.5_w2.75" \
           "w2.25 w2.75" "w2.75 m1_b1.0_w2.75" "w2.75 m1_b0.25_w2.75" "w3.25 m1_b0.5_w3.25" "m1_b0.5_w2.75 m1_b0.5_w3.25"; do
    set -- $p; cmp $O/$1 $O/$2 results/b_dev100_matched.csv
  done
  $PY analysis/b_strength.py results/b_dev100.csv $O
}

test_() {
  local O=outputs/test500 T=configs/sdxl_temporal.yaml
  gen $O/cfg configs/sdxl_cfg.yaml $TEST
  gen $O/higs $T $TEST
  gen $O/w2.75 $T $TEST higs.w_higs=2.75
  gen $O/m1_b0.5_w2.75 configs/sdxl_temporal_m1.yaml $TEST
  gen $O/w3.25 $T $TEST higs.w_higs=3.25
  gen $O/m1_b0.5_w3.25 configs/sdxl_temporal_m1.yaml $TEST higs.w_higs=3.25
  for p in "cfg higs" "higs w2.75" "higs m1_b0.5_w2.75" "w2.75 m1_b0.5_w2.75" "cfg m1_b0.5_w2.75" \
           "w3.25 m1_b0.5_w3.25" "higs w3.25"; do
    set -- $p; cmp $O/$1 $O/$2 results/b_test500.csv
  done
}

steps() {
  local T=configs/sdxl_temporal.yaml
  for S in 10 30; do
    local C=outputs/dev100_s$S/higs O=outputs/ho100_s$S R=results/b_refs_sdxl_s${S}_dev100.json
    gen $C $T $DEV sampling.steps=$S
    $PY analysis/b_trace.py $C > /dev/null && cp $C/trace_refs.json $R
    gen $O/cfg configs/sdxl_cfg.yaml $HO sampling.steps=$S
    gen $O/higs $T $HO sampling.steps=$S
    gen $O/w2.75 $T $HO sampling.steps=$S higs.w_higs=2.75
    gen $O/m1_b0.5_w2.75 configs/sdxl_temporal_m1.yaml $HO sampling.steps=$S higs.norm_ref=$R
    for p in "cfg higs" "higs w2.75" "higs m1_b0.5_w2.75" "w2.75 m1_b0.5_w2.75"; do
      set -- $p; cmp $O/$1 $O/$2 results/b_steps.csv
    done
  done
}

case ${1:-all} in
  dev) dev ;; test) test_ ;; steps) steps ;;
  all) dev; test_; steps; $PY analysis/b_figures.py ;;
esac
