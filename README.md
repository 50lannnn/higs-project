# higs-project

重現並改進 **HiGS: History-Guided Sampling for Plug-and-Play Enhancement of Diffusion Models**（ICLR 2026）。

| 分工 | 內容 | 主要位置 |
|---|---|---|
| A | Baseline、diffusers 整合、config 系統、重現數字 | `higs/`、`pipelines/`、`configs/`、`scripts/` |
| B | 隨時間自適應的 α / w(t) | 繼承 `higs.HiGSGuidance`，覆寫 `weight_at` |
| C | 隨空間自適應的 w(x)、隨時間變化的 Rc | `weight_at` 回傳 `[B,1,H,W]`；覆寫 `filter_diff` |
| D | 評估、實驗網格、延伸應用 | `eval/`、`experiments/d/`；用法見 [docs/d/RUN_GRID.md](docs/d/RUN_GRID.md) |

## 環境（Linux / WSL）

```bash
conda create -n higs python=3.11 -y
conda activate higs
bash scripts/setup_env.sh        # torch cu128 + requirements + 修補 hpsv2 缺的 BPE 檔
# 舊一點的 GPU / driver：CUDA=cu124 bash scripts/setup_env.sh
python -m pytest -q tests        # CPU 單元測試
```

## 用 Docker（實驗室伺服器）

```bash
docker build -t higs:latest .
# 只用 0 號 GPU；程式碼掛在 /workspace，模型快取掛在 ~/hf_cache（不會每次重新下載）
docker run --rm -it --gpus '"device=0"' --shm-size=16g \
  --user $(id -u):$(id -g) -e HOME=/tmp \
  -v $PWD:/workspace -v $HOME/hf_cache:/hf \
  higs:latest bash
```

長時間的實驗改用 `docker run -d ... higs:latest bash scripts/reproduce_hpsv2.sh`，再用 `docker logs -f <名稱>` 看進度。

## 快速開始

```bash
# 產生圖片（輸出到 outputs/<name>/，圖片不進 git）
python scripts/generate.py configs/sdxl_cfg.yaml
python scripts/generate.py configs/sdxl_higs.yaml

# 任何參數都能從命令列覆寫
python scripts/generate.py configs/sdxl_higs.yaml --set sampling.steps=10 sampling.cfg=5 higs.w_higs=2.5 prompts.n=40

# HPSv2 評分與比較（勝率與差值都附 paired bootstrap 95% 信賴區間）
python -m eval.hpsv2_score outputs/sdxl_cfg_s20_cfg2.5 outputs/sdxl_higs_s20_cfg2.5_w1.75
python scripts/compare.py outputs/sdxl_cfg_s20_cfg2.5 outputs/sdxl_higs_s20_cfg2.5_w1.75 --out results/xxx.csv

# 一鍵重現（CFG 與 HiGS 各跑一次，再用 HPSv2 v2.0 / v2.1 評分）
bash scripts/reproduce_hpsv2.sh          # 全部 3200 個 HPS prompt（與論文 Table 2 相同）
N=500 bash scripts/reproduce_hpsv2.sh    # 分層抽樣 500 個
N=8 bash scripts/reproduce_hpsv2.sh      # 快速檢查
# 輸出在 outputs/repro_hps<N>/{cfg,higs}，結果在 results/repro_sdxl_hps<N>.csv
```

> **判斷 B/C 的改進是不是真的**：看 `compare.py` 印出的 `diff_ci95`，信賴區間包含 0 就不算有效的提升。
> 調參數時請用小的 dev set（例如 `--set prompts.n=100 prompts.seed=1`），最終數字才用完整的 prompt 集。

## 程式架構

```
higs/
  guidance.py      # 論文 Algorithm 2+3：project、平方根/線性/常數排程、DCT 高通、HistoryBuffer、HiGSGuidance
  dct.py           # 正交 DCT-II（矩陣實作，已與 scipy 比對）
  config.py        # YAML + base 繼承 + --set 覆寫 + {placeholder} 命名
  registry.py      # higs.type -> 對應的 class（B/C 的版本在 variants/ 註冊）
  variants/        # B/C 的改進版本，一個檔案一種方法
pipelines/
  higs_scheduler.py  # enable_higs(pipe, guidance)：包裝 scheduler.step，適用任何 diffusers pipeline
  build.py           # 依 config 載入 SDXL / SD3 / SD3.5
eval/
  prompts.py       # HPSv2 benchmark prompt（固定 seed、依 4 種風格分層抽樣）
  hpsv2_score.py   # HPSv2 批次評分（模型只載入一次）
scripts/
  generate.py      # config -> 圖片 + metadata.csv + config.yaml（含 GPU/套件版本）+ higs_stats.csv
  compare.py       # 兩個 run 的平均分數、差值與勝率（附 95% 信賴區間）
  reproduce_hpsv2.sh
configs/
  base_sdxl.yaml   # 共用預設值
  sdxl_cfg.yaml    # baseline：只用 CFG
  sdxl_higs.yaml   # 論文 Table 11 的 SDXL 參數
  base_sd35.yaml / sd35_cfg.yaml / sd35_higs.yaml   # SD3.5 Medium（MODEL=sd35）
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

**不用改任何共用的腳本**。在 `higs/variants/` 新增一個檔案（可以從 [higs/variants/_template.py](higs/variants/_template.py) 複製），用 `@register` 註冊：

```python
# higs/variants/temporal_adaptive.py
from higs import HiGSGuidance
from higs.registry import register

@register("temporal_adaptive")
class TemporalAdaptiveHiGS(HiGSGuidance):
    def weight_at(self, t, diff, current_pred):
        # B：依 ‖ΔD‖ 隨時間調整，回傳 scalar 或 [B,1,1,1]
        # C：回傳 [B,1,H,W] 的空間權重圖
        beta = self.extra.get("beta", 1.0)   # config 裡自訂的參數會放進 self.extra
        return super().weight_at(t, diff, current_pred)

    def filter_diff(self, diff, t):
        # C：讓 Rc 隨 t 變化
        return super().filter_diff(diff, t)
```

再寫一個 config 選擇它：

```yaml
# configs/sdxl_temporal.yaml
base: sdxl_higs.yaml
name: sdxl_temporal_s{sampling.steps}_cfg{sampling.cfg}
higs:
  type: temporal_adaptive   # 預設是 baseline（論文原版）
  beta: 0.5
```

`higs/variants/` 裡的檔案會自動載入，檔名以 `_` 開頭的除外。每人各自新增自己的檔案，就不會互相衝突。

`scheduler.higs_stats` 和輸出的 `higs_stats.csv` 會記錄每一步的 `t`、`sigma`、`scale`、`diff_norm`，
B 可以直接拿來分析 ‖ΔD‖ 的變化。

### 與論文實作一致的細節

- 歷史紀錄的是**做完 CFG 之後**的去噪預測（論文 §4.2 "Buffer input"）。
- EMA 跟 Algorithm 2 一樣從 0 開始，所以第一步不加 guidance，之後 `ema = α·D + (1-α)·ema`。
  若想從 D₀ 開始，設 `higs.init_with_first=true`。
- 投影以每張圖為單位，對 `[C,H,W]` 做正規化；DCT 遮罩為 `sigmoid(λ(R - Rc))`，`R = sqrt(u² + v²)`。
- 預設參數取自論文 Table 11（SDXL、Table 2）：20 步、wCFG 2.5、wHiGS 1.75、η 1、t∈(0.4, 1]、α 0.5、Rc 0.05。

## 待辦

- [x] SD3.5 Medium 重現（500 prompt，見下方結果）
  - 需要申請授權：先到 Hugging Face 的模型頁面同意條款，再執行 `hf auth login`
  - **16GB GPU：** T5 要量化（`model.t5: 4bit`）。8-bit 會用到 15.9GB 顯存並溢出（34 秒／張）；`cpu_offload` 在 16GB RAM 的電腦上會讓 WSL 卡死
  - **24GB 以上（例如 A30）：** 用 `--set model.t5=full`，最接近論文的設定
- [ ] SD3.5 全部 3200 個 prompt（約 9 小時）、或在 A30 上用完整 T5 再跑一次
- [ ] SD3（非 3.5）尚未測試

## 結果

`results/` 只放 CSV（例如 `results/repro_sdxl_hpsall.csv`）。圖片請上傳到雲端硬碟。

**生成的圖片：[Google Drive](https://drive.google.com/drive/folders/1eiYbrKjmfLnlN9ap-8_CEwnbiA5CAyJx?usp=sharing)**

| 檔案 | 內容 |
|---|---|
| `repro_sdxl_hpsall.zip`（10.6 GB） | SDXL，全部 3200 個 prompt，`cfg/` 與 `higs/` 各 3200 張 |
| `repro_sd35_hps500.zip`（1.6 GB） | SD3.5 Medium，分層抽樣 500 個 prompt，`cfg/` 與 `higs/` 各 500 張 |

解壓縮後放到 `outputs/` 下，就能直接用 `eval/`、`scripts/compare.py` 重新評分或比較（例如 B/C 的結果和 baseline 比）。
每個資料夾都附 `config.yaml`（完整設定與環境）、`metadata.csv`（每張圖的 prompt、風格、seed）和分數 CSV。
同一個檔名在 `cfg/` 和 `higs/` 中是同一個 prompt、同一個 seed，可以直接左右對照。

注意：不同 GPU 生成的圖會有些微差異，**互相比較的 run 要在同一台機器上跑**（`config.yaml` 的 `env` 有記錄 GPU 和套件版本）。

### A：重現論文 Table 2（SDXL、HPS Prompts、全部 3200 個 prompt）

設定：20 步 Euler、wCFG 2.5、wHiGS 1.75、η 1、t∈(0.4, 1]、α 0.5、Rc 0.05、1024×1024、seed = idx。RTX 5070 Ti，每張 4.9 秒（HiGS 沒有額外開銷）。

| | CFG | HiGS | 提升（95% CI） | HiGS 勝率（95% CI） |
|---|---|---|---|---|
| 論文 | 0.245 | 0.275 | +0.030 | 0.96 |
| **我們，HPSv2.1** | **0.2458** | **0.2724** | **+0.0266** [0.0260, 0.0272] | **0.952** [0.944, 0.959] |
| 我們，HPSv2.0 | 0.2704 | 0.2800 | +0.0096 [0.0094, 0.0098] | 0.927 [0.918, 0.935] |

各風格（HPSv2.1，CFG → HiGS）：anime 0.2605 → 0.2832、concept-art 0.2442 → 0.2718、paintings 0.2460 → 0.2749、photo 0.2327 → 0.2598。

**發現：論文寫的是「HPSv2」，但數字和 HPSv2.1 吻合**（CFG 差 0.0008、勝率差 0.008），HPSv2.0 的絕對分數與提升幅度都對不上。
因此本組**以 HPSv2.1 為主要指標**（`--version v2.1`，結果檔 `scores_hpsv2.1.csv`），HPSv2.0 僅供參考。

原始數字：[results/repro_sdxl_hpsall_v2.1.csv](results/repro_sdxl_hpsall_v2.1.csv)、[results/repro_sdxl_hpsall.csv](results/repro_sdxl_hpsall.csv)。

### A：重現論文 Table 2（SD3.5 Medium、HPS Prompts、分層抽樣 500 個 prompt）

設定：20 步 FlowMatch Euler（shift 3）、wCFG 2.5、wHiGS 1.75、η 1、t∈(0.4, 1]、α 0.5、Rc 0.05、1024×1024、bf16、seed = idx。
**T5 文字編碼器用 4-bit（nf4）量化**（16GB GPU 放不下完整 T5，見「待辦」），論文應該是用完整 T5。RTX 5070 Ti，每張約 10 秒。
`t = σ`，HiGS 在 20 步中的第 1～15 步啟動（SDXL 約 10 步）。

| | CFG | HiGS | 提升（95% CI） | HiGS 勝率（95% CI） |
|---|---|---|---|---|
| 論文（3200 prompt） | 0.274 | 0.289 | +0.015 | 0.82 |
| **我們，HPSv2.1** | **0.2752** | **0.2911** | **+0.0159** [0.0140, 0.0178] | **0.790** [0.752, 0.822] |
| 我們，HPSv2.0 | 0.2806 | 0.2880 | +0.0074 [0.0066, 0.0081] | 0.816 [0.780, 0.848] |

各風格（HPSv2.1，CFG → HiGS）：anime 0.2936 → 0.2988、concept-art 0.2789 → 0.2976、paintings 0.2762 → 0.2993、photo 0.2521 → 0.2687。

HPSv2.1 的分數與提升幅度都和論文接近（CFG 差 0.0012、HiGS 差 0.0021、提升幅度差 0.0009），論文的提升幅度 +0.015 和勝率 0.82 都落在我們的 95% 信賴區間內，再次確認論文用的是 HPSv2.1。
HiGS 在 SD3.5 上的提升約是 SDXL 的一半，與論文一致；anime 提升最小。

原始數字：[results/repro_sd35_hps500_v2.1.csv](results/repro_sd35_hps500_v2.1.csv)、[results/repro_sd35_hps500.csv](results/repro_sd35_hps500.csv)。

### B：隨時間自適應的 HiGS（M1：依 ‖ΔD‖ 正規化強度）

完整說明、消融、失敗嘗試與圖：**[docs/b/PART_B.md](docs/b/PART_B.md)**。程式 `higs/variants/temporal_adaptive.py`，最終設定 `configs/sdxl_temporal_m1.yaml`。

SDXL、20 步、wCFG 2.5、分層抽樣 500 個 prompt（`prompts.n=500 prompts.seed=0`）、HPSv2.1、RTX 3080 10GB（`cpu_offload`）。參數只在 dev set（`prompts.n=100 prompts.seed=1`）上調。

| | HPSv2.1 | 比 CFG | 比論文 HiGS（95% CI） | 勝率（95% CI） |
|---|---|---|---|---|
| CFG | 0.2459 | — | | |
| HiGS（論文，w = 1.75） | 0.2713 | +0.0253 [0.0239, 0.0268] | — | |
| HiGS，w = 2.75 | 0.2751 | +0.0292 | +0.0039 [0.0027, 0.0050] | 0.602 [0.558, 0.644] |
| **HiGS + M1，w = 2.75** | **0.2766** | **+0.0306** [0.0289, 0.0325] | **+0.0053** [0.0043, 0.0063] | **0.692** [0.650, 0.732] |

相同 w 下 M1 − 只調 w：w = 2.75 為 +0.0015 [0.0010, 0.0019]，w = 3.25 為 +0.0031 [0.0025, 0.0037]。原始數字：[results/b_test500.csv](results/b_test500.csv)。

### D：步數 × CFG 網格與 ControlNet 延伸

用法與完整說明：**[docs/d/RUN_GRID.md](docs/d/RUN_GRID.md)**。程式 `eval/`（HPSv2.1、ImageReward、CLIP、clipped pixels、Edge F1 與 paired bootstrap 比較）、`experiments/d/`、`scripts/controlnet_generate.py`。

**網格：** SDXL，步數 10/20/30 × CFG 2.5/5/7.5，每格 CFG、HiGS、HiGS + M1、HiGS w = 2.75 各 500 張（共 18,000 張），全部在同一台 RTX 3080 上跑、每個 prompt 用相同 seed。M1 的 r_k 每格都在 dev set 上重新量。

| HPSv2.1：HiGS − CFG | CFG 2.5 | CFG 5 | CFG 7.5 |
|---|---|---|---|
| 10 步 | +0.0369 | +0.0285 | +0.0208 |
| 20 步 | +0.0253 | +0.0179 | +0.0115 |
| 30 步 | +0.0201 | +0.0115 | +0.0083 |

九格全部顯著，步數越多、CFG 越大，增益越小。完整表格（含 ImageReward、CLIP、M1，附 95% CI）：[results/d_grid_table.md](results/d_grid_table.md)。在相同步數下，單純用 CFG 7.5 的 HPSv2.1 比論文設定（CFG 2.5 + HiGS）高 +0.0087 / +0.0131 / +0.0155：[results/d_cross_compare.csv](results/d_cross_compare.csv)。

**ControlNet：** SDXL Canny ControlNet，100 個 prompt（500 個中每隔 5 個取 1 個）。HiGS 在三種設定下都提高 HPSv2.1 與 Edge F1（例如 CFG 2.5、control scale 0.5：Edge F1 0.252 → 0.429），但主要是 recall 上升、precision 下降，代表多半來自圖變銳利。原始數字：[results/d_controlnet_compare.csv](results/d_controlnet_compare.csv)。
