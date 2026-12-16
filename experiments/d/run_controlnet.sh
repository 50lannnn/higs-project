#!/bin/bash
# Part D extension: does HiGS still help when ControlNet fixes the layout, and does it
# fight the control? SDXL + Canny ControlNet, RTX 3080 (same settings as the grid).
#
#   bash experiments/d/run_controlnet.sh            # 3 settings x {cfg, higs} x 100 prompts (~2.5 h)
#   N=8 bash experiments/d/run_controlnet.sh         # smoke test (~10 min)
#   bash experiments/d/run_controlnet.sh score       # only (re)score + compare
#
# Settings ("CFG:conditioning scale"): weak and strong control at the paper's CFG 2.5, and
# weak control at CFG 5. Edges come from the grid's outputs/grid/s20_cfg2.5/cfg images.
# Results: results/d_controlnet_compare.csv (HiGS - CFG for every metric, 95% CI).
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export IR_PY=${IR_PY:-"conda run --no-capture-output -n higs-ir python"}
N=${N:-100}
SETTINGS=${SETTINGS:-"2.5:0.5 2.5:1.0 5:0.5"}
SRC=${SRC:-outputs/grid/s20_cfg2.5/cfg}
OUT=${OUT:-outputs/controlnet}
RES=${RES:-results/d_controlnet_compare.csv}
mkdir -p results

[ -f $SRC/metadata.csv ] || { echo "no $SRC/metadata.csv: run the grid first (or set SRC)"; exit 1; }
$PY -c "import cv2" 2>/dev/null || { echo "installing opencv"; $PY -m pip install -q opencv-python-headless; }

for s in $SETTINGS; do
  G=${s%%:*}; C=${s##*:}; tag=cfg${G}_c${C}; D=$OUT/$tag
  if [ "${1:-all}" != score ]; then
    echo "== $(date '+%m-%d %H:%M') $tag"
    $PY scripts/controlnet_generate.py --src $SRC --out $D --cfg $G --cond-scale $C --n $N
  fi
  $PY -m eval.edge_f1 $D/cfg $D/higs
  $PY -m eval.score_all $D/cfg $D/higs
  $PY -m eval.compare_all $D/cfg $D/higs --tag $tag --out $RES
done
RES=$RES $PY - <<'EOF'
import os
import pandas as pd
d = pd.read_csv(os.environ["RES"])
d["ci"] = d.apply(lambda r: f"{r['diff']:+.4f} [{r.diff_lo:+.4f}, {r.diff_hi:+.4f}]" + ("*" if r.significant else ""), axis=1)
print(d.pivot(index="tag", columns="metric", values="ci").to_string())
EOF
echo "CONTROLNET_DONE $(date '+%m-%d %H:%M')"
