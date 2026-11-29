# higs-project

重現並改進 **HiGS: History-Guided Sampling for Plug-and-Play Enhancement of Diffusion Models**（ICLR 2026）。

| 分工 | 內容 | 主要位置 |
|---|---|---|
| A | Baseline、diffusers 整合、config 系統、重現數字 | `higs/`、`pipelines/`、`configs/`、`scripts/` |
| B | 隨時間自適應的 α / w(t) | 繼承 `higs.HiGSGuidance`，覆寫 `weight_at` |
| C | 隨空間自適應的 w(x)、隨時間變化的 Rc | `weight_at` 回傳 `[B,1,H,W]`；覆寫 `filter_diff` |
| D | 評估、實驗網格、延伸應用 | `eval/`、`scripts/`、`pipelines/` |

## 環境（Linux / WSL）

```bash
conda create -n higs python=3.11 -y
conda activate higs
bash scripts/setup_env.sh        # torch cu128 + requirements + 修補 hpsv2 缺的 BPE 檔
python -m pytest -q tests        # CPU 單元測試
```

## 快速開始

```bash
# 產生圖片（輸出到 outputs/<name>/，圖片不進 git）
python scripts/generate.py configs/sdxl_cfg.yaml
python scripts/generate.py configs/sdxl_higs.yaml

# 任何參數都能從命令列覆寫
python scripts/generate.py configs/sdxl_higs.yaml --set sampling.steps=10 sampling.cfg=5 higs.w_higs=2.5 prompts.n=40

# HPSv2 評分與比較
python -m eval.hpsv2_score outputs/sdxl_cfg_s20_cfg2.5 outputs/sdxl_higs_s20_cfg2.5_w1.75
python scripts/compare.py outputs/sdxl_cfg_s20_cfg2.5 outputs/sdxl_higs_s20_cfg2.5_w1.75 --out results/xxx.csv

# 一鍵重現（500 個 HPS prompt：CFG 與 HiGS 各跑一次，再評分）
bash scripts/reproduce_hpsv2.sh
N=40 bash scripts/reproduce_hpsv2.sh    # 快速檢查
```

## 程式架構

```
higs/
  guidance.py      # 論文 Algorithm 2+3：project、平方根/線性/常數排程、DCT 高通、HistoryBuffer、HiGSGuidance
  dct.py           # 正交 DCT-II（矩陣實作，已與 scipy 比對）
  config.py        # YAML + base 繼承 + --set 覆寫 + {placeholder} 命名
pipelines/
  higs_scheduler.py  # enable_higs(pipe, guidance)：包裝 scheduler.step，適用任何 diffusers pipeline
  build.py           # 依 config 載入 SDXL / SD3 / SD3.5
eval/
  prompts.py       # HPSv2 benchmark prompt（固定 seed、依 4 種風格分層抽樣）
  hpsv2_score.py   # HPSv2 批次評分（模型只載入一次）
scripts/
  generate.py      # config -> 圖片 + metadata.csv + config.yaml + higs_stats.csv
  compare.py       # 兩個 run 的平均分數與逐張勝率
  reproduce_hpsv2.sh
configs/
  base_sdxl.yaml   # 共用預設值
  sdxl_cfg.yaml    # baseline：只用 CFG
  sdxl_higs.yaml   # 論文 Table 11 的 SDXL 參數
tests/test_higs.py
```

### HiGS 怎麼接進 diffusers

每個 diffusers pipeline 的每一步最後都會呼叫 `scheduler.step(noise_pred, t, latents)`，
傳進去的 `noise_pred` 已經做過 CFG。`enable_higs` 會攔截這個呼叫：

1. 轉成去噪預測：`D = z - σ·ε`（Euler / ε-prediction；FlowMatch 的 velocity 也是同一條式子）
2. `D' = D + HiGS(D, t)`，其中 `t = timestep / 1000 ∈ [0,1]`，1 代表純雜訊
3. 再轉回：`ε' = ε - Δ/σ`，然後交給原本的 `step`

所以 inpainting、ControlNet、img2img 都不用複製 pipeline 的程式碼，直接 `enable_higs(pipe, guidance)` 就能用（D 的延伸應用）。
每次呼叫 `set_timesteps`（也就是每次生成）都會自動清空歷史。

### 給 B / C 的擴充點

```python
from higs import HiGSGuidance

class AdaptiveHiGS(HiGSGuidance):
    def weight_at(self, t, diff, current_pred):
        # B：依 ‖ΔD‖ 隨時間調整，回傳 scalar 或 [B,1,1,1]
        # C：回傳 [B,1,H,W] 的空間權重圖
        return super().weight_at(t, diff, current_pred)

    def filter_diff(self, diff, t):
        # C：讓 Rc 隨 t 變化
        return super().filter_diff(diff, t)
```

`scheduler.higs_stats` 和輸出的 `higs_stats.csv` 會記錄每一步的 `t`、`sigma`、`scale`、`diff_norm`，
B 可以直接拿來分析 ‖ΔD‖ 的變化。

### 與論文實作一致的細節

- 歷史紀錄的是**做完 CFG 之後**的去噪預測（論文 §4.2 "Buffer input"）。
- EMA 跟 Algorithm 2 一樣從 0 開始，所以第一步不加 guidance，之後 `ema = α·D + (1-α)·ema`。
  若想從 D₀ 開始，設 `higs.init_with_first=true`。
- 投影以每張圖為單位，對 `[C,H,W]` 做正規化；DCT 遮罩為 `sigmoid(λ(R - Rc))`，`R = sqrt(u² + v²)`。
- 預設參數取自論文 Table 11（SDXL、Table 2）：20 步、wCFG 2.5、wHiGS 1.75、η 1、t∈(0.4, 1]、α 0.5、Rc 0.05。

## 結果

`results/` 只放 CSV（例如 `results/repro_sdxl_hps500.csv`）。圖片請上傳到雲端硬碟。

論文 Table 2，SDXL、HPS Prompts（3200 個 prompt）：CFG HPSv2 0.245 → HiGS 0.275，勝率 0.96。
