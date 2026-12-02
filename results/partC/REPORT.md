# Part C 報告：HiGS 的「空間自適應權重」m(x, t)

> 分支：`feat/spatial-adaptive`（只在這個分支 commit，沒有 push、沒有開 PR）
> 模型：SDXL base 1.0（A 的預設），20 步 Euler、wCFG 2.5、wHiGS 1.75、η 1、t∈(0.4, 1]、α 0.5、Rc 0.05、1024×1024、seed = idx
> 硬體：RTX 3090 24GB，diffusers 0.43.0、torch 2.11.0+cu128
> 所有圖片在 `outputs/partC/`（被 .gitignore 排除，**沒有 commit**）；下面的圖片連結只在本機有效，要給組員看請上傳雲端硬碟。

## 一句話結論

**4 種空間權重沒有一種在整體分數上顯著贏過「全圖同一個權重」的原版 HiGS（uniform）。**
真正有統計意義的差異都是「變差」。最重要的發現是：遮罩的「總強度」比「分配方式」影響更大。
在總強度相同時，「變化大的地方推弱一點」（delta_suppress）比「推強一點」（delta_boost）好（HPSv2.1 +0.0062，95% CI [0.0041, 0.0086]），但也只是和 uniform 打平。

---

## 1. Step 0：先讀 repo、檢查 baseline

### 1.1 repo 結構與 HiGS 接在哪裡

| 項目 | 內容 |
|---|---|
| 模型 | A 的主要設定是 **SDXL**（`configs/sdxl_higs.yaml`，論文 Table 2 的 3200 prompt 重現也是 SDXL）。另有 SD3.5 設定，本次沒用。 |
| Scheduler | `EulerDiscreteScheduler`，`prediction_type=epsilon`、`timestep_spacing=leading`、`steps_offset=1` |
| HiGS 接點 | `pipelines/higs_scheduler.py` 的 `enable_higs()` 把 `scheduler.step` 包起來：每一步 UNet 算完、CFG 合併完之後，進 scheduler 之前，先把 ε 換成 D（x0 預測）→ 加上 HiGS 修正 → 再換回 ε。 |
| HiGS 本體 | `higs/guidance.py` 的 `HiGSGuidance.step()`：ΔD = D − EMA → 投影(η) → `weight_at()` 算 w·γ(t) → 更新 EMA → `filter_diff()`（DCT 高通）→ 回傳 `scale * diff` |
| 擴充方式 | `higs/variants/` 裡的檔案會自動註冊，config 寫 `higs.type: <名字>` 就能選 |

### 1.2 檢查結果

| 檢查項目 | 結果 | 證據 |
|---|---|---|
| HiGS 是否作用在 D（x0）空間 | ✅ 正確 | `higs_scheduler.py`：`x0 = sample − σ·ε`，加上 delta 後換回 `ε' = ε − delta/σ`，等同 `(x − D')/σ`。FlowMatch 用同一條式子，因為 SD3.5 的 t = σ，`D = x − σ·v` 也對。 |
| 用的是不是未經 `scale_model_input` 的 latents | ✅ 正確 | diffusers SDXL pipeline 第 1205 行只把 `latent_model_input`（UNet 的輸入副本）做 `scale_model_input`；第 1235 行 `scheduler.step(noise_pred, t, latents)` 傳的是原本的 `latents`。 |
| 換算是否用 float32 | ✅ 計算用 fp32 | `out32 = model_output.float()`、`sample.float()`。修正後的 ε 會轉回 fp16 再交給 scheduler。**這不是 bug**：UNet 輸出的 ε 本來就是 fp16，轉回去不會比原本更不精確。 |
| 權重為 0 的步數是否跳過 | ⚠️ 沒有跳過計算，但結果完全相同 | γ=0 的步數仍會算投影和 DCT，再乘上 0。`0·Δ` 讓 ε 不變，fp16 來回轉換也是精確的，所以圖不受影響（實測：CFG 5.68 s/張、HiGS 5.72 s/張，幾乎沒有額外成本）。EMA 在這些步數**仍會更新**，這是對的，因為歷史平均要涵蓋每一步。 |
| σ = 0 的最後一步 | ✅ 不會發生 | 20 步的 σ 是 `sigmas[0..19]`，最小 0.0413；`sigmas[20]=0` 只是終點，不會傳進 `step()`。程式也有 `if sigma > 0` 的保護。 |
| t_norm 的定義 | `t_norm = timestep / 1000`（**不是** σ-based） | 見下表 |

**每一步的 (step, t_norm, γ)**（完整表：[step0_schedule.csv](step0_schedule.csv)，由 `scripts/partC_step0.py` 產生）：

| step | timestep | t_norm | σ | γ(t) | w·γ | HiGS 有作用？ |
|---|---|---|---|---|---|---|
| 0 | 951 | 0.951 | 11.03 | 0.958 | 1.68 | ❌（EMA 還是空的，第一步固定不加） |
| 1 | 901 | 0.901 | 8.39 | 0.914 | 1.60 | ✅ |
| 2 | 851 | 0.851 | 6.51 | 0.867 | 1.52 | ✅ |
| 3 | 801 | 0.801 | 5.13 | 0.818 | 1.43 | ✅ |
| 4 | 751 | 0.751 | 4.12 | 0.765 | 1.34 | ✅ |
| 5 | 701 | 0.701 | 3.35 | 0.708 | 1.24 | ✅ |
| 6 | 651 | 0.651 | 2.76 | 0.647 | 1.13 | ✅ |
| 7 | 601 | 0.601 | 2.29 | 0.579 | 1.01 | ✅ |
| 8 | 551 | 0.551 | 1.92 | 0.502 | 0.88 | ✅ |
| 9 | 501 | 0.501 | 1.62 | 0.410 | 0.72 | ✅ |
| 10 | 451 | 0.451 | 1.38 | 0.292 | 0.51 | ✅ |
| 11 | 401 | 0.401 | 1.17 | 0.041 | 0.07 | ✅（但幾乎是 0） |
| 12–19 | 351…1 | ≤ 0.351 | ≤ 0.99 | 0 | 0 | ❌ |

**HiGS 實際作用的步數：11/20 = 55%**（第 11 步的權重只有 0.07，實質上約 10 步 = 50%）。
如果改用 σ-based 的 t（σ/σ_max），只剩 3 步有作用，差別很大。A 的重現數字和論文吻合（HPSv2.1 提升 +0.027 vs 論文 +0.030），這間接支持 `timestep/1000` 是對的。

### 1.3 其他觀察（沒有改 A 的程式碼，只回報）

1. **η = 1 時正交投影沒有作用**：`diff_orth + diff_par·η` 在 η=1 時就等於原本的 diff。這和論文 Table 11 的設定一致，不是 bug，但看程式碼的人可能會以為投影有在做事。
2. **`generate.run()` 重複使用同一個 pipe 時不會關掉 HiGS**：它只在 guidance 不是 None 時呼叫 `enable_higs`，不會 `disable_higs`。所以如果同一個 process 先跑 HiGS、再跑 CFG，**CFG 那一輪會偷偷帶著 HiGS**。A 自己的腳本每個 run 都是獨立 process，所以不受影響；我的 runner 每一輪前都先呼叫 `disable_higs(pipe)` 避開這個問題。
3. **README 建議 C 從 `weight_at` 回傳 `[B,1,H,W]`**：可行，但 `weight_at` 拿到的是 DCT **之前**的 ΔD。我改為覆寫 `filter_diff`，讓遮罩看到的是 DCT **之後**、真正要加進去的那個 ΔD（見待確認問題 1）。
4. 第一步的 EMA 從 0 開始，所以 step 0 不加 guidance（與論文 Algorithm 2 相同）。

### 1.4 對 A 檔案的改動：**0 行**

所有東西都是新檔案。hook 的方式是：
- 繼承 `HiGSGuidance`、只覆寫 `filter_diff`（A 的 `step()` 在 DCT 之後、`return scale * diff` 之前呼叫它），遮罩就剛好套在「DCT 之後、乘 w·γ 之前」。
- xattn 需要的 cross-attention，是在**我自己的腳本裡**於執行期替換 UNet 的 `attn2` processor，並包一層 `pipe.encode_prompt` 來記錄 prompt，沒有動 A 的檔案。

| 新檔案 | 用途 |
|---|---|
| `higs/spatial.py` | `SpatialMask(cfg).compute(delta_D, history_state, t_norm, extras) -> [B,1,h,w]`，5 種遮罩 + blur / 正規化 / clamp |
| `higs/variants/spatial_adaptive.py` | `higs.type: spatial`，把遮罩接進 A 的 HiGS |
| `higs/spatial_xattn.py` | SDXL cross-attention 收集與名詞 token 對應 |
| `configs/sdxl_spatial.yaml` | 接進 A 的 config 系統（繼承 `sdxl_higs.yaml`） |
| `tests/test_spatial.py` | 12 個 CPU 測試，含「uniform 與 baseline 逐位元相同」 |
| `scripts/partC_{step0,trace,run,eval,imagereward,figures}.py` | Step 0 表、smoke test + 逐步紀錄、主實驗、評分、圖 |

### 1.5 待確認問題（我選了預設值，但需要組員 / 老師確認）

| # | 問題 | 我選的預設 | 為什麼 |
|---|---|---|---|
| 1 | 遮罩根據哪一個 ΔD 計算？DCT 之前或之後？ | **DCT 之後**（真正要加進去的那個） | 遮罩乘的就是它；Rc=0.05 只去掉最低頻的部分，兩者差別不大 |
| 2 | clamp 會讓平均值不再是 1 | 「正規化 → clamp」重複 5 次 | 實測每步的 mask 平均值都是 1.000 |
| 3 | **「平均值 = 1」不代表總強度相同**（最重要） | 兩種都跑：`normalize: mean`（照規格）與 `normalize: energy`（‖m·ΔD‖ = ‖ΔD‖） | 實測 delta_boost 讓 HiGS 項的 L2 能量變成 **1.80 倍**，delta_suppress 變成 **0.77 倍**，所以 mean 版本比的其實包含「強度」，不只是「分配」 |
| 4 | blur_sigma 用多少？ | 3 個 latent 像素（= 24 個影像像素） | 沒有調參；夠消除接縫又保留物體尺度 |
| 5 | delta_suppress 的 ε | ε = 0.1 × 平均 \|ΔD\| | 用相對值才不受各張圖 ΔD 大小影響 |
| 6 | consistency 怎麼把 cosine 變成權重 | (1 + 平均 cos)/2；K=3 → 比較 2 對相鄰步 | 規格沒指定映射方式；這個映射讓「一致」=1、「相反」=0 |
| 7 | xattn 用哪些名詞、哪些層 | NLTK 詞性標註取名詞；64×64 與 32×32 的 cross-attn 層平均；只取 CFG 的 conditional 那一半；**只保留「局部」名詞**（佔畫面 ≤ 50%） | 見「失敗的嘗試」#2：場景名詞（forest、photo）會和物體名詞互相抵消 |
| 8 | batch size | Part C 全部用 **batch_size=1**（A 預設是 2） | 每張圖都能單獨重新生成（畫 heatmap 時要用）；Part C 內部的比較都用同一設定，所以公平 |
| 9 | t_norm 要用 timestep/1000 還是 σ-based？ | 沿用 A 的 timestep/1000 | 問 A / 對照論文程式碼；兩者作用步數差很多（11 步 vs 3 步） |
| 10 | 主要指標 | HPSv2.1（沿用 A 的發現：論文數字對應 v2.1）+ ImageReward + OCR | — |
| 11 | general 50 個 prompt 怎麼取 | A 的分層抽樣（seed 0），anime 13 / concept-art 13 / paintings 12 / photo 12 | A 的函式 n=50 只會給 48 個（50÷4 取整），所以取 n=52 再各刪一個 |

---

## 2. 每種遮罩在做什麼（白話）

先記住一件事：原版 HiGS 每一步會算「這一步的預測圖 D，和過去幾步的平均差多少」，叫 **ΔD**。它假設「從過去走到現在的方向是對的」，所以就**沿著這個方向再多推一點**。原版是整張圖推一樣的力道；Part C 讓每個位置有自己的力道 m(x)。所有遮罩都先模糊（避免接縫）、讓整張圖平均是 1（總量不變）、再限制在 0.25～3 倍之間。

| 遮罩 | 在做什麼 | 預期 |
|---|---|---|
| **uniform** | m = 1，就是原版 HiGS。拿來當對照組。 | 和 A 的 baseline 一模一樣（已驗證：最大像素差 **0**） |
| **delta_boost** | 哪裡 ΔD 大（這幾步還在大幅改變），就推得**更用力**。 | 正在成形的細節（邊緣、手指、文字）被強化得更快、更銳利；風險是過度銳化、出現光暈 |
| **delta_suppress** | 反過來，ΔD 大的地方推得**比較輕**（SAMG 的假設：變化大代表還不穩定，不該再推）。 | 減少不穩定區域的偽影；風險是重要細節反而沒被強化 |
| **consistency** | 看每個位置最近 3 步的 ΔD 方向是不是一致。一直往同一方向走 → 推大力；來回震盪 → 推小力。 | 只在「確定要去哪」的地方加速，避免在搖擺的地方放大雜訊 |
| **xattn** | 用 SDXL 內部的 cross-attention 找出 prompt 裡的物體名詞（例如 fox、hand）在畫面上的位置，物體的地方推大力、背景推小力（類似 S-CFG）。 | 主體更清楚，背景比較少多餘的紋理 |
| **@energy 版本** | 和 delta_boost / delta_suppress 一樣，只是改成讓「總推力（L2 能量）」和 uniform 相同。 | 拿來分辨效果是來自「分配」還是只是「總強度變了」 |

逐步的遮罩變化（4 個固定 prompt × 每種遮罩，每一步的 D 解碼圖 + heatmap）：`outputs/partC/trace/<prompt編號>_<遮罩>.png`；數值：[trace_stats.csv](trace_stats.csv)（每一步的 t_norm、γ、mean|ΔD|、遮罩的 min/max/std、能量比）。

遮罩實際長什麼樣（smoke test，HiGS 有作用的步數平均）：

| 遮罩 | 範圍 (min–max) | 標準差 | 能量比 ‖m·ΔD‖/‖ΔD‖ |
|---|---|---|---|
| uniform | 1.00–1.00 | 0 | 1.00 |
| delta_boost | 0.30–2.87 | 0.55 | **1.80** |
| delta_suppress | 0.37–2.10 | 0.36 | **0.77** |
| consistency | 0.72–1.10 | 0.065 | 1.00 |
| xattn | 0.54–1.78 | 0.27 | 1.10 |

---

## 3. 結果

### 3.1 實驗設定與耗時

- 90 個 prompt：general 50（HPSv2 benchmark）+ hands 20 + text 20（自己寫的：[prompts_hands.csv](prompts_hands.csv)、[prompts_text.csv](prompts_text.csv)）
- 8 種方法 × 90 = **720 張圖**，seed 固定（第 i 張 = seed i）
- **Smoke test**（4 prompt × 全部方法）：全部能跑。單張耗時（GPU 沒被佔用時，[smoke_timing_run1.csv](smoke_timing_run1.csv)）：CFG 5.68 s、HiGS 5.72 s、uniform 5.76 s、delta_boost 5.78 s、consistency 5.80 s、**xattn 6.08 s**（多算 attention 機率，+0.3 s）。遮罩本身的計算成本可以忽略。
- **時間估算**：720 張 × ~6.3 s ≈ 76 分 + 評分 ≈ 1.5 GPU-hours < 3 小時 → 依規則直接跑。
- **實際**：生成 79 分鐘（[timing.csv](timing.csv)；前兩個 run 時有一個遊戲同時佔用 GPU，所以是 9 s/張，之後是 6.1 s/張），評分約 10 分鐘。

### 3.2 主表（全部 90 個 prompt，差值 = 方法 − uniform，括號內是 paired bootstrap 95% CI）

**粗體 = CI 不包含 0（統計上顯著）**。勝率 = 這個方法贏 uniform 的圖片比例。

| 方法 | HPSv2.1 | 差值 vs uniform | 勝率 | ImageReward | 差值 vs uniform |
|---|---|---|---|---|---|
| CFG only | 0.2264 | **−0.0260** [−0.0293, −0.0226] | 0.03 | 0.168 | **−0.175** [−0.280, −0.075] |
| HiGS uniform | **0.2524** | — | — | 0.342 | — |
| delta_boost | 0.2506 | −0.0019 [−0.0046, +0.0009] | 0.46 | 0.335 | −0.008 [−0.084, +0.074] |
| delta_suppress | 0.2485 | **−0.0039** [−0.0054, −0.0023] | 0.30 | 0.306 | −0.037 [−0.094, +0.021] |
| consistency | 0.2522 | −0.0002 [−0.0007, +0.0004] | 0.46 | 0.356 | +0.013 [−0.012, +0.041] |
| xattn | 0.2524 | −0.0000 [−0.0018, +0.0018] | 0.51 | 0.337 | −0.005 [−0.057, +0.043] |
| delta_boost@energy | 0.2471 | **−0.0053** [−0.0073, −0.0035] | 0.26 | 0.361 | +0.018 [−0.050, +0.084] |
| delta_suppress@energy | **0.2533** | +0.0009 [−0.0006, +0.0023] | 0.51 | 0.359 | +0.017 [−0.029, +0.062] |

（檢查：uniform 比 CFG 在 general 上高 +0.0278，和 A 用 3200 prompt 重現的 +0.0266 一致。）

### 3.3 各子集

**HPSv2.1 差值 vs uniform**（* = 95% CI 不含 0）：

| 方法 | general (50) | hands (20) | text (20) |
|---|---|---|---|
| CFG | −0.0278* | −0.0179* | −0.0293* |
| delta_boost | −0.0038* | −0.0019 | +0.0029 |
| delta_suppress | −0.0031* | −0.0036* | −0.0063* |
| consistency | −0.0006 | −0.0001 | +0.0008 |
| xattn | −0.0005 | −0.0018 | +0.0030 |
| delta_boost@energy | −0.0071* | −0.0026 | −0.0035* |
| delta_suppress@energy | +0.0018 | −0.0007 | +0.0003 |

**ImageReward 差值 vs uniform**：

| 方法 | general | hands | text |
|---|---|---|---|
| CFG | −0.204* | −0.017 | −0.261* |
| delta_boost | −0.035 | +0.112 | −0.060 |
| delta_suppress | −0.062 | +0.040 | −0.048 |
| consistency | −0.005 | +0.033 | +0.038 |
| xattn | −0.020 | +0.088 | −0.060 |
| delta_boost@energy | −0.001 | +0.083 | +0.002 |
| delta_suppress@energy | −0.006 | **+0.118*** [0.011, 0.240] | −0.029 |

**text 子集的 OCR（easyocr）**：exact = 目標字串完整出現；sim = 字元相似度（0～1）。

| 方法 | OCR 完全正確 | 差值 | OCR 相似度 | 差值 [95% CI] |
|---|---|---|---|---|
| CFG | 3/20 | −0.10 | 0.475 | −0.130 [−0.278, +0.019] |
| uniform | 5/20 | — | 0.605 | — |
| delta_boost | 3/20 | −0.10 | 0.601 | −0.004 [−0.115, +0.096] |
| delta_suppress | **1/20** | **−0.20*** | 0.488 | **−0.116** [−0.192, −0.058] |
| consistency | 5/20 | 0 | 0.590 | −0.014 [−0.058, +0.026] |
| xattn | 5/20 | 0 | 0.587 | −0.018 [−0.103, +0.069] |
| delta_boost@energy | **6/20** | +0.05 | **0.635** | +0.030 [−0.009, +0.080] |
| delta_suppress@energy | 5/20 | 0 | 0.561 | −0.044 [−0.138, +0.041] |

**多重比較校正**（[multiple_comparisons.csv](multiple_comparisons.csv)）：上面一共做了 48 個「遮罩 vs uniform」的檢定，就算方法完全沒效，也會有約 2～3 個「剛好顯著」。用 Benjamini–Hochberg 校正（sign-flip permutation p 值）後，**只剩 2 個顯著，而且都是變差**：delta_boost@energy 在 general 的 HPSv2.1（q=0.002）、delta_suppress 在 text 的 OCR 相似度（q=0.035）。hands 上 delta_suppress@energy 的 ImageReward +0.118 校正後 q=0.29，**不能算數**。

**直接比較兩個假設**（[extra_pairs.csv](extra_pairs.csv)，在總強度相同的情況下）：
delta_suppress@energy − delta_boost@energy：HPSv2.1 **+0.0062** [0.0041, 0.0086]，勝率 74%（90 prompt）；ImageReward −0.002 [−0.075, +0.073]；OCR 相似度 **−0.075** [−0.159, −0.002]。

**遮罩改變圖片的程度**（和 uniform 的平均像素差，0～255；[pixel_distance_vs_uniform.csv](pixel_distance_vs_uniform.csv)）：CFG 18.5、delta_boost 15.4、delta_boost@energy 9.4、delta_suppress@energy 8.5、delta_suppress 8.1、xattn 7.4、consistency **2.3**。

所有原始數字：[summary.csv](summary.csv)、[per_image_scores.csv](per_image_scores.csv)。差值與 CI 的總覽圖：`outputs/partC/figures/summary_diffs.png`。

### 3.4 並排比較圖（每種方法一張）

每張圖由左到右：CFG｜HiGS uniform｜該遮罩｜遮罩 heatmap（HiGS 有作用的步數平均，紅 = 推得比原版強、藍 = 比原版弱）｜黃框局部放大（uniform vs 該遮罩）。所有範例都重新生成過，並確認和主實驗存下的圖完全相同（最大像素差 0；[figure_examples.csv](figure_examples.csv)）。

| 方法 | 範例 | 關鍵數字（vs uniform） | 圖 |
|---|---|---|---|
| delta_boost | hands#7「hands holding a smartphone」 | ΔHPSv2.1 **+0.056**、ΔIR +2.08 | `outputs/partC/figures/delta_boost_best.png` |
| delta_suppress | hands#9「peace sign」 | ΔHPSv2.1 +0.008、ΔIR +0.81 | `outputs/partC/figures/delta_suppress_best.png` |
| consistency | hands#9「peace sign」 | ΔHPSv2.1 +0.006、ΔIR +0.81 | `outputs/partC/figures/consistency_best.png` |
| xattn | general#46「motorcycles … street」 | ΔHPSv2.1 +0.030、ΔIR +0.33 | `outputs/partC/figures/xattn_best.png` |
| delta_boost@energy | general#40「man driving a motorcycle」 | ΔHPSv2.1 +0.018、ΔIR +0.67 | `outputs/partC/figures/delta_boost@energy_best.png` |
| delta_suppress@energy | general#16「girl with silver hair」 | ΔHPSv2.1 +0.017、ΔIR +0.60 | `outputs/partC/figures/delta_suppress@energy_best.png` |

⚠️ 看這些「最好的例子」要小心：很多不是局部變好，而是**整張圖的構圖變了**。例如 smartphone 那張，uniform 根本沒畫出手機（一堆彩色寶石），delta_boost 畫出了手和手機。早期幾步的小差異會被放大成完全不同的圖，所以單張圖的好壞有很大的運氣成分，**要看平均和信賴區間，不能只看例子**。

---

## 4. 失敗案例（每種遮罩至少一個）

| 遮罩 | 例子 | 數字（vs uniform） | 看到什麼 | 推測原因 |
|---|---|---|---|---|
| delta_boost | text#4「signpost … says "BEACH"」（`delta_boost_worst.png`） | ΔHPS −0.028、ΔIR −0.61、ΔOCR −0.17 | 招牌變成死黑的剪影、邊緣有黑色光暈，字變成「BEAICH」 | ΔD 大的地方幾乎都是邊緣，遮罩在招牌和木柱上推到約 3 倍。HiGS 本身就像在加強高頻細節，再乘 3 倍就**過度銳化**，對比爆掉、多長出筆畫 |
| delta_suppress | general#48「airplane … landing strip」（`delta_suppress_worst.png`） | ΔHPS −0.016、ΔIR −1.13 | uniform 的雲裡只有淡淡的影子，delta_suppress 長成了第二架畸形的螺旋槳飛機 | 遮罩在飛機正在成形的區域只有約 0.5 倍。推測：正在形成的結構得到的「修正」不夠，一個本來會消失的模糊形狀被保留下來並長成物體。另外 delta_suppress 讓 text 的 OCR 從 5/20 掉到 1/20：**字的筆畫正是 ΔD 大的地方**，推弱 = 字更糊 |
| consistency | general#49「jet engine on the wing」（`consistency_worst.png`） | ΔHPS −0.006、ΔIR −0.25 | 遮罩只在 0.83～1.11 之間，引擎的扇葉卻變成一個黑洞 | 遮罩幾乎是平的（整體只讓圖改變 2.3/255），所以**沒有系統性效果**；這張變差說明很小的擾動也能改掉細節，屬於隨機性 |
| xattn | text#18「laptop sticker that says "HELLO"」（`xattn_worst.png`） | ΔHPS −0.007、ΔIR −0.79、ΔOCR −0.20 | 遮罩約 2 倍集中在字上，字更粗更黑，但拼字更亂 | HiGS 加的是高頻細節，**字的形狀（拼字）在更早的步數、由文字編碼器決定**。推得再用力也只是讓錯字更清楚 |
| delta_boost@energy | general#48 同一架飛機（`delta_boost@energy_worst.png`） | ΔHPS −0.021、ΔIR −1.09 | 同上，出現多餘的飛機結構 | 同一個 prompt 在兩種遮罩下都失敗，表示這張圖的構圖本來就不穩定，任何擾動都可能讓它變差 |
| delta_suppress@energy | general#34「death metal album cover」（`delta_suppress@energy_worst.png`） | ΔHPS −0.012、ΔIR −0.59 | 主體骷髏頭的遮罩只有約 0.65 倍（藍色），骷髏的臉**融化**成一團垂直條紋，眼窩和牙齒的結構不見了；背景反而被推到 1.5～1.9 倍 | 主體正是 ΔD 最大（還在成形）的地方。推弱之後，主體的結構沒有得到 HiGS 的強化，能量反而被分到背景。這就是「推弱」假設的代價：**最重要的區域往往也是變化最大的區域** |

---

## 5. 結論

1. **沒有一種空間遮罩能「免費」贏過 uniform。** 90 個 prompt、兩個美學指標都沒有顯著提升；有意義的差異（校正後）全部是變差。
   信心：**中**。90 個 prompt 對 HPSv2.1 的 CI 半寬約 ±0.0015～0.002，比 uniform 相對 CFG 的提升（+0.026）小很多，所以能排除「大幅提升」；但小於 +0.002 的改善偵測不到。

2. **「推強」vs「推弱」：在總強度相同時，「推弱」比較有支持，但只限 HPSv2.1。**
   - 證據：delta_suppress@energy 比 delta_boost@energy 高 +0.0062 HPSv2.1（CI [0.0041, 0.0086]，74% 勝率）；delta_boost@energy 在 general 上顯著輸給 uniform（校正後仍顯著）。
   - 反證：ImageReward 看不出差別；**文字**正好相反，推弱讓 OCR 明顯變差，推強（@energy）的 OCR 最好（6/20 vs 5/20，不顯著）。
   - 解讀：ΔD 大的地方多半是邊緣和細節。HPSv2.1 不喜歡這些地方被過度銳化，但文字需要筆畫被強化。
   - 信心：**低到中**。排序對 HPSv2.1 是穩定的，但「推弱」也只是追平 uniform，沒有實際好處。

3. **一致性假設：這次的做法沒有真正測到。** 相鄰步 ΔD 的方向一致程度在整張圖上都差不多，遮罩只在 0.72～1.10 之間，圖片幾乎沒變（2.3/255）。結果是「無效」，**不能**解讀成「假設錯了」。信心：**低**。

4. **最大的教訓：要比較「分配」就必須控制「總強度」。** 規格的「平均值 = 1」會讓 delta_boost 的總推力多 80%、delta_suppress 少 23%。delta_suppress 在 mean 版本顯著變差（−0.0039），改成相同能量後就變成 +0.0009（和 uniform 打平），代表它的「變差」**主要是因為推得比較少**，不是分配方式本身的問題。

5. **xattn（物體區域推強）**：整體和 uniform 打平（HPS −0.0000、IR −0.005），手部 IR +0.088 有正向趨勢但不顯著（CI [−0.010, +0.184]），可以當下一步的候選。

**建議的下一步**（給期末前參考）：(a) 用 energy 正規化當預設；(b) 對 hands 子集加大樣本（20 → 100）驗證 xattn / suppress@energy 的趨勢；(c) consistency 改用「局部視窗」的 cosine 或把映射變得更陡（例如 ((1+cos)/2)^4），讓遮罩真的有對比；(d) 文字和一般圖用不同策略。

---

## 6. 失敗的嘗試（給期末簡報用）

1. **xattn 第一版遮罩幾乎是平的（0.95～1.05）**。debug 後發現 cross-attention 本身是對的（fox、rabbit 的 map 亮在動物身上），但「forest、snowy、photo」這些場景名詞亮在**背景**，平均之後和物體名詞互相抵消。修正方法：每個名詞的 map 先 min-max 正規化，只保留佔畫面 ≤ 50% 的「局部」名詞。修正後遮罩範圍變成 0.54～1.78。
   （另外發現 NLTK 會把 "snowy" 標成名詞，詞性標註並不完美。）
2. **「平均值 = 1」不等於「強度相同」**。smoke test 的 log 顯示 delta_boost 的能量比是 1.8 倍，於是加跑了 @energy 版本。這是這次最有價值的發現。
3. **consistency 遮罩幾乎沒作用**（std 0.065）：照規格做出來的遮罩太平，等於沒測到假設。沒有時間再調整映射方式。
4. **ImageReward 套件和主環境不相容**：它把 `timm` 降級（open_clip 需要 ≥ 1.0.30），而且和 transformers 5.x 不相容、還缺 `clip` 套件。最後另外開一個 conda 環境 `higs-ir` 專門算 ImageReward（`scripts/partC_imagereward.py`）。
5. **計時被污染**：主實驗前兩個 run 時有一個遊戲同時用 GPU，速度從 6.1 掉到 9.3 s/張；第二次 smoke test 也受影響。報告的單張耗時用的是 GPU 沒被佔用時的那次（`smoke_timing_run1.csv`）。
6. **「最好的例子」常常只是構圖剛好變好**：挑範例時發現 best/worst 很多是整張圖改變，而不是遮罩改善了局部。所以結論只依據平均值和信賴區間。

---

## 7. 需要自己理解的概念（看懂這份報告前要先搞懂的 8 個）

1. **Diffusion 的去噪過程與 x0 預測（D）**：模型每一步都會「猜」最後的乾淨圖片長什麼樣，這個猜測就是 D。HiGS 修改的就是 D。可以想成每一步都在描一張越來越清楚的草稿。
2. **CFG（Classifier-Free Guidance）**：同時算「有 prompt」和「沒 prompt」的預測，把兩者的差距放大，讓圖更貼近 prompt。HiGS 是疊在 CFG 之上的。
3. **EMA（指數移動平均）與 ΔD**：EMA 是「越近的步數權重越大」的平均，就像追蹤一個人最近的平均配速。ΔD = 現在的 D − 過去的平均，代表「最近往哪個方向改」。
4. **DCT 與高通濾波**：把圖拆成「大範圍的明暗變化（低頻）」和「細節、邊緣（高頻）」。HiGS 只保留高頻的那部分 ΔD，所以它主要在加強細節。
5. **Timestep、σ 與 γ(t) 排程**：t 從 1（純雜訊）走到 0（完成圖）。γ(t) 決定每一步推多大力，這裡只在前面約一半的步數有作用。t 怎麼定義（timestep/1000 或 σ）會大幅改變有作用的步數。
6. **空間遮罩的正規化：平均值 vs L2 能量**：「平均值 = 1」是讓每個位置權重的平均不變；「能量相同」是讓實際加進去的總推力不變。當遮罩和 ΔD 有關聯時，兩者不一樣，這次的結論很大部分取決於這一點。
7. **Paired bootstrap 95% 信賴區間、勝率、多重比較**：同一個 prompt、同一個 seed 的兩張圖配對比較，反覆重抽 prompt 來估計「差值可能落在哪裡」。CI 包含 0 = 不能說有差。比較次數一多，就算沒效果也會有幾個「剛好顯著」，所以要做校正（BH）。
8. **Cross-attention map**：UNet 在畫每個位置時，會「看」prompt 裡的每個字，看的比重就是 attention。把某個字（例如 fox）的比重畫成圖，就能知道模型認為狐狸在畫面哪裡。

---

## 附錄：如何重現

```bash
conda activate higs
python -m pytest -q tests                       # 含 Part C 的 12 個測試
python scripts/partC_step0.py                   # Step 0 的排程表
python scripts/partC_trace.py                   # smoke test + 逐步 heatmap + uniform==baseline 的 GPU 檢查
python scripts/partC_run.py --methods cfg uniform delta_boost delta_suppress consistency xattn \
       delta_boost@energy delta_suppress@energy # 主實驗（約 80 分鐘）
conda activate higs-ir && python scripts/partC_imagereward.py outputs/partC/*/*   # ImageReward（另一個環境，見檔頭）
conda activate higs && python scripts/partC_eval.py                               # HPSv2.1 + OCR + bootstrap
python scripts/partC_stats.py                   # 兩兩比較 + 多重比較校正
python scripts/partC_figures.py                 # 比較圖
```

單獨使用某種遮罩：`python scripts/generate.py configs/sdxl_spatial.yaml --set higs.mask_type=delta_boost`
