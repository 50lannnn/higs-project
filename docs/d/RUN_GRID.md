# Part D：評估與實驗網格

> 程式：`eval/`（評分）、`experiments/d/run_grid.sh`（網格）。機器：和 B 同一台 RTX 3080 10GB。

## 1. 評估：一個指令算全部指標

```bash
python -m eval.score_all outputs/grid/s20_cfg2.5/*        # HPSv2.1 + CLIP + ImageReward，合併成 scores_all.csv
python -m eval.compare_all outputs/grid/s20_cfg2.5/cfg outputs/grid/s20_cfg2.5/higs --tag s20_cfg2.5 --out results/d_grid_compare.csv
python -m eval.grid_table                                 # results/d_grid_table.{csv,md}、d_grid_table_means.csv
```

| 指標 | 欄位 | 說明 |
|---|---|---|
| HPSv2.1 | `hpsv21` | 主要指標。論文寫「HPSv2」但數字是 v2.1（A 的發現） |
| ImageReward | `imagereward` | 要另外的 `higs-ir` 環境（套件版本和主環境衝突），`score_all` 會自動用 `conda run -n higs-ir` 呼叫 |
| CLIP Score | `clip_cos` | **原始 cosine，和論文 Table 5 同一個尺度（~0.31）** |
| | `clipscore` | 2.5·max(cos, 0)（Hessel 2021 的 CLIP-S，C 報告裡的 ~0.83） |
| 過曝／死黑像素 | `clipped` | 越低越好；C 用它判斷推過頭 |
| 勝率 | `win_b` | 逐張比，平手算 0.5；每個指標都有 |

每個差值和勝率都附 paired bootstrap 95% CI（沿用 A 的 `scripts/compare.paired_stats`），`significant` = CI 不含 0。
已經算好的分數檔會直接沿用，中斷後重跑只會補缺的。

## 2. 實驗網格

- 步數 10 / 20 / 30 × CFG 2.5 / 5 / 7.5（低 = 論文設定；7.5 是 C 發現「單用 CFG 就贏論文 HiGS」的那一格）。
- 每格 4 個方法：`cfg`、`higs`（論文 Table 11）、`w2.75`（只把 w 調大）、`m1`（B 的方法，w 2.75、β 0.5）。
  `w2.75` 是 M1 的對照組：照 B 的建議，在相同 w 下比較。
- prompt：HPSv2 benchmark `prompts.n=500 prompts.seed=0`，第 i 張用 seed i，**和 B 的 test500 完全相同**。
- **s20_cfg2.5 這一格會直接連到 B 的 `outputs/test500/`**（同一台機器、同樣設定，省約 5.5 小時）。不想沿用就設 `REUSE_B=0`。
- **M1 的參考值要每格重新校準**：‖ΔD‖ 會隨步數和 CFG 改變。CFG 2.5 用 B 已經校準好的 `results/b_refs_sdxl_s{10,20,30}_dev100.json`；
  CFG 5、7.5 會先在 dev set（100 題，`prompts.seed=1`）上用論文 HiGS 跑一次，存成 `results/d_refs_sdxl_s*_cfg*_dev100.json`。
- 10GB 顯存要開 `model.cpu_offload=true`、batch 1（和 B 相同），所以**網格裡的數字只能和這台機器跑的結果比**。

## 3. 在學校 3080 上跑

```bash
ssh <學校伺服器>
cd higs-project && git pull                 # 先在自己電腦 push
conda activate higs                         # B 用的同一個環境
python -m pytest -q tests                   # 先確認測試都過
bash scripts/setup_ir_env.sh                # 第一次才需要：建 ImageReward 環境
ls outputs/test500                          # 確認 B 的圖還在（cfg higs w2.75 m1_b0.5_w2.75）

# 先用 8 題試跑整個流程（約 20 分鐘），確認沒問題
N=8 STEPS=20 CFGS=2.5 OUT=outputs/grid_smoke RES=results/d_grid_smoke.csv bash experiments/d/run_grid.sh

# 正式跑：用 tmux，SSH 斷線也不會停
tmux new -s grid
bash experiments/d/run_grid.sh 2>&1 | tee -a grid.log
# 離開：Ctrl-b 再按 d；回來：tmux attach -t grid
```

常用變數：`N`（題數）、`STEPS`、`CFGS`、`METHODS`、`OUT`、`IR_PY`（ImageReward 環境的 python）。
只重新評分、比較、出表：`bash experiments/d/run_grid.sh score`。

## 4. 時間估計（3080 + cpu_offload，B 的實測約 10 秒／張 @ 20 步）

| 範圍 | 張數 | 約略時間 |
|---|---|---|
| 一格 4 個方法（20 步，500 題） | 2000 | 5.5 小時 |
| 全部 9 格 × 4 方法（500 題，扣掉沿用 B 的一格） | 16000 | 約 45 小時 |
| M1 校準（6 格 × 100 題） | 600 | 約 1.5 小時 |
| 評分（三個指標） | | 每 2000 張約 15～20 分鐘 |

太久的話，建議分兩輪：先 `METHODS="cfg higs"` 跑完 9 格（約 23 小時，回答「HiGS 在哪些設定有用」），
再補 `METHODS="w2.75 m1"`。或用 `N=300`（約 6 成時間；但 M1 − w2.75 的差距只有 +0.0015，300 題可能測不出來）。

## 5. 輸出

| 檔案 | 內容 | 進 git？ |
|---|---|---|
| `outputs/grid/s<步數>_cfg<g>/<方法>/` | 圖、`metadata.csv`、`config.yaml`、各指標分數 | 否（圖放雲端硬碟） |
| `results/d_grid_compare.csv` | 每格每組比較每個指標：平均、差值、CI、勝率 | 是 |
| `results/d_grid_table.md` / `.csv` | 報告用的總表 | 是 |
| `results/d_grid_table_means.csv` | 每格每方法每指標的平均 | 是 |
| `results/d_refs_*.json` | M1 校準值 | 是 |

## 6. 延伸應用：HiGS + ControlNet

問題：ControlNet 用邊緣圖把構圖固定住之後，HiGS 還有沒有用？會不會和控制互相干擾？

- 控制條件：網格 `outputs/grid/s20_cfg2.5/cfg` 的圖抽 Canny 邊緣，同一題用同一張邊緣圖，不需要另外的資料集。
- 生成用新的 seed（10000 + 題號），讓 ControlNet 真的從邊緣重建，而不是沿用原本的雜訊。
- 每題用同一個 seed、同一張邊緣圖各生一張 CFG 和一張論文 HiGS。
- 設定（`CFG:控制強度`）：`2.5:0.5`、`2.5:1.0`、`5:0.5`，每個 100 題（從 500 題每 5 題取 1 題，四種風格平均）。
- 指標：原本的四個 + **邊緣 F1**（`eval/edge_f1.py`）：輸出圖的邊緣和控制邊緣在 2 px 內對上的比例，看控制有沒有被遵守。

```bash
N=8 OUT=outputs/controlnet_smoke RES=results/d_controlnet_smoke.csv bash experiments/d/run_controlnet.sh   # 試跑，約 10 分鐘
bash experiments/d/run_controlnet.sh 2>&1 | tee -a controlnet.log                                          # 正式，約 2.5 小時
```

第一次會下載 `diffusers/controlnet-canny-sdxl-1.0`（約 2.5 GB），需要 opencv（腳本會自動安裝 `opencv-python-headless`）。
結果：`results/d_controlnet_compare.csv`（每個設定 HiGS − CFG 的差值、95% CI、勝率）。
