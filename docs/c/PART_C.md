# Part C：HiGS 的分數進步從哪裡來？

> 給組員（A / B / D）和組員的 AI 助理看。指標：HPSv2.1（主）、ImageReward、CLIPScore，比較一律附 paired bootstrap 95% 信賴區間（對 prompt 重抽）。
> 設定沿用 A：SDXL base 1.0、20 步 Euler、1024×1024、seed = prompt 在 500 題清單中的位置（和 B 的 test set 相同）。
> 原本分到的題目是「空間自適應的 HiGS 權重」和「隨時間變化的 Rc」，兩者都沒贏過原版（第 8 節）。這份報告改成回答：**HiGS 贏過 CFG 的分數，是怎麼來的？**

## 一句話結論

**HiGS 的分數進步，有一半以上可以用「整張圖調對比、銳利度和顏色」的後製補回來；把它和「調高 CFG」放在相同力道下比，原版 HiGS 的優勢大多消失。**
不重新生圖、只把 CFG 2.5 的圖修成和 HiGS 差不多的對比和顏色，就能補回 HiGS 在 HPSv2.1 上 53～64% 的進步、ImageReward 上 56～67% 的進步。
不用 HiGS、單純把 CFG 從 2.5 調到 7.5，HPSv2.1 就比原版 HiGS 高 +0.013、ImageReward 高 +0.42。
另外，我們在同一批題目上重跑了 B 的 M1：B 的數字完全重現，而且 ImageReward、CLIPScore 也確認 M1 比「只把 w 調大」好（第 6 節）。
這不代表 HiGS 沒用：修圖補不回來的那一部分，例圖上看得到 HiGS 也會改內容（第 3.2 節）；一人 60 題的盲測裡，HiGS 明顯勝過 CFG 2.5（9 : 1），但對上修圖過的 CFG 2.5 只有 3 : 4（3 題差不多），只能當參考（第 7 節）。

---

## 1. 怎麼做的（防止事後挑結果）

- **dev / test 分開**：dev = B 的 dev set（`prompts.n=100 prompts.seed=1`），用來選設定；test = B 的 test set（`n=500 seed=0`）去掉 dev 和 C 第一輪用過的 50 題，剩 **436 題**，每個設定只在 test 上跑一次。
- **預先登記**：每一批 test 之前，先把假設和「怎樣算成立」寫進 [results/partC_fdg/PLAN.md](../../results/partC_fdg/PLAN.md) 並 commit，判定程式 [scripts/partC_fdg_hypotheses.py](../../scripts/partC_fdg_hypotheses.py) 也在看到 test 分數前 commit。三個候選一起檢定時用 98.3% CI（Bonferroni）。
- **力道 w_eff**：最後加到 ε 上的 guidance，投影到 CFG 方向 (c − u) 上的倍數，對 20 步取平均（GA-Eval, arXiv 2602.22570 的 effective guidance scale）。純 CFG g 時 w_eff = g。HiGS 會把它從 2.5 拉到 2.96。B 的「強度」是同一個想法；這裡把 HiGS 和 CFG 放在同一把尺上。
- **硬體**：前 8 組在實驗室伺服器的 RTX 4090 上跑，其餘在 RTX 3090。用 3090 重跑兩組（cfg7.5+HiGS、cfg10+HiGS）各 436 張：HPSv2.1 平均差 −0.00003 和 −0.00027，ImageReward 差 +0.002，換卡不影響結論。

## 2. 分數主要跟著「推多重」走

![push](fig_push.png)

| 方法（test 436 題） | w_eff | HPSv2.1 | ImageReward | CLIPScore | 飽和度 |
|---|---|---|---|---|---|
| CFG 2.5 | 2.50 | 0.2465 | 0.313 | 0.825 | 0.172 |
| **HiGS（論文：CFG 2.5 + HiGS）** | 2.96 | 0.2718 | 0.476 | 0.834 | 0.223 |
| CFG 3.5 + HiGS | 4.27 | 0.2840 | 0.714 | 0.854 | 0.238 |
| CFG 7.5，**不用 HiGS** | 7.50 | 0.2850 | 0.896 | 0.871 | 0.241 |
| CFG 5 + HiGS | 6.26 | 0.2918 | 0.832 | 0.865 | 0.260 |
| CFG 7.5 + HiGS | 9.66 | 0.2966 | 0.922 | 0.872 | 0.293 |
| CFG 10 + HiGS | 13.16 | 0.2969 | 0.938 | 0.870 | 0.323 |

- **論文的 CFG 2.5 偏低。** 單純 CFG 7.5（不用 HiGS）比原版 HiGS：HPSv2.1 **+0.0132** [+0.0105, +0.0157]、ImageReward **+0.42** [+0.36, +0.48]、CLIPScore +0.037 [+0.032, +0.043]（假設 H4，成立）。
- **CFG 越高，HiGS 加的分越少。** HiGS 帶來的 HPSv2.1 進步：CFG 2.5 時 +0.0254，CFG 7.5 時 +0.0116（差 +0.0138 [+0.0120, +0.0155]）。ImageReward：CFG 2.5 時 +0.162 [+0.119, +0.206]，CFG 7.5 時只剩 +0.027 [−0.002, +0.056]（H3，勉強成立）。HiGS 論文本身也說好處在低 CFG 時最大，這點不算新發現，但我們量出了多少。
- 和 B 的觀察一致：B 發現「HPS 幾乎只由總共推多少決定」。這裡 HiGS 和 CFG 的力道放在同一把尺上，也看到同樣的事。

## 3. 修圖測試：不重新生圖，能補回多少？

![retouch](fig_retouch.png)

**做法**（[scripts/partC_saturation_test.py](../../scripts/partC_saturation_test.py)、[scripts/partC_retouch_fixed.py](../../scripts/partC_retouch_fixed.py)）：拿 CFG 的圖，只做整張圖的後製，調整四個量：亮度平均、對比（亮度標準差）、銳利度（σ = 1.5 px 細節的強度）、平均飽和度。

- **逐張對齊**：每張圖調成和同一題 HiGS 圖一樣的數值。這用到了 HiGS 圖的資訊，生圖時拿不到。
- **固定參數**：在 dev 上算一組固定的調整量（中位數：銳利度 ×1.77、對比 ×1.44、飽和度 ×1.28），原封不動套到每一張 test 圖，沒有看 test 的 HiGS 圖。

| 修圖方式（test 436 題） | HPSv2.1 補回比例 | ImageReward 補回比例 | CLIPScore 補回比例 |
|---|---|---|---|
| 只調飽和度 | 11% [10, 12] | 16% [11, 24] | 27% [14, 52] |
| 只調對比 | 32% [30, 35] | 20% [12, 31] | 13% [−5, 34] |
| 只調銳利度 | 14% [12, 15] | 25% [19, 35] | 31% [20, 59] |
| **三者都調，逐張對齊** | **53%** [49, 57] | **56%** [43, 77] | 62% [40, 110] |
| **三者都調，固定參數** | **64%** [60, 68] | **67%** [53, 91] | 77% [52, 136] |

補回比例 = (修圖後 − CFG 2.5) ÷ (HiGS − CFG 2.5)。CFG 7.5 → CFG 7.5 + HiGS：HPSv2.1 補回 62% [55, 69]（逐張）、72% [65, 81]（固定）。這時 HiGS 的 ImageReward 進步本身就不顯著（+0.027），修圖給了 +0.025（逐張）、+0.035（固定），比例不穩定，所以只列原始數字。

### 3.1 這個測試說明什麼、不說明什麼

- **說明**：HiGS 在三個自動指標上的進步，約一半到三分之二和「整張圖變得更有對比、更銳利、更鮮豔」是同一回事。三個指標（HPSv2.1 是微調過的 CLIP、ImageReward 是 BLIP、CLIPScore 是原版 CLIP）都吃這一套。
- **不說明「HiGS 只是在騙分數」**：對比和清晰度變好，人可能真的會比較喜歡。一人盲測（第 7 節）裡，修圖過的 CFG 2.5 和 HiGS 打成 3 : 4 : 3，表示這部分的變化人眼也看得出來；但只有一位評審，不能下結論。
- **偷看參考圖的疑慮**：固定參數版本沒有看 test 的 HiGS 圖，補回的反而更多，所以「逐張對齊」並沒有高估。
- **修圖的副作用**：修圖後過曝或死黑的像素變多（CFG 2.5 修圖後 4.0～5.0%，HiGS 只有 0.15%；CFG 7.5 修圖後 8.7～10.5%，CFG 7.5 + HiGS 是 1.0%）。也就是說，HiGS 得到類似的對比，卻幾乎沒有爆掉的像素，這是後製做不到的地方。

### 3.2 例圖

![examples](fig_examples.png)

test set 隨機抽 4 題（`numpy` seed 0，**沒有挑圖**，[fig_examples_prompts.csv](fig_examples_prompts.csv)）。左起：CFG 2.5、CFG 2.5 修圖（固定參數）、論文 HiGS、CFG 7.5（不用 HiGS）、CFG 10 + HiGS、FDG 10/5 + HiGS。

- 修圖只改色調，**不會改內容**；HiGS 會（例如第 4 列腳踏車的車輪和車架比 CFG 2.5 完整）。修圖補不回來的那部分，很可能就是這種結構上的改善。
- CFG 調高之後，構圖本身就變了（第 2 列從「椅子上的罐子」變成清楚的飲料包裝），這比 HiGS 的影響大得多。

## 4. HiGS 拆成兩部分

把 HiGS 在每一步加的量，拆成「和 CFG 同方向（平行 c − u）」與「垂直」兩部分，各自單獨用（CFG 5，[higs/fdg.py](../../higs/fdg.py) 的 `tweak_higs`）。

| 方法（test） | w_eff | HPSv2.1 | ImageReward | CLIPScore |
|---|---|---|---|---|
| CFG 5 + HiGS（完整） | 6.26 | 0.2918 | 0.832 | 0.865 |
| 只留垂直部分 | 5.00 | 0.2842 | 0.718 | 0.856 |
| 只留平行部分 | 6.30 | 0.2826 | 0.856 | 0.870 |

- 垂直部分不增加力道（w_eff 剛好 5.00），但 HPSv2.1 比平行部分略高（+0.0015 [−0.0002, +0.0032]，不顯著），ImageReward 明顯較低（−0.138 [−0.178, −0.097]）。預先登記的 H8 要求兩者都成立，所以**只成立一半**。
- dev 上有不加 HiGS 的 CFG 5（0.2689）：只留垂直部分就到 0.2826，等於 HiGS 在 CFG 5 時 HPS 進步的約 73%，而且沒有多推。可以解讀為：**HiGS 的 HPS 進步主要來自不在 CFG 方向上的那部分**，ImageReward 則比較看平行部分。這只是 dev 上的觀察。

## 5. 小改進：低頻推重的 FDG + HiGS

FDG（arXiv 2506.19713）把 CFG 拆成低頻、高頻兩個倍數。原論文的方向是低頻推輕、高頻推重（例如 低 5 / 高 10）。我們在 dev 上試了兩個方向，**反過來（低頻推重、高頻推輕）才和 HiGS 搭得好**。

| 方法（test） | w_eff | HPSv2.1 | ImageReward | 飽和度 |
|---|---|---|---|---|
| FDG 低 5 / 高 10 + HiGS（原論文方向） | 10.45 | 0.2920 | 0.849 | 0.268 |
| **FDG 低 10 / 高 5 + HiGS** | 8.89 | **0.2982** | **0.948** | 0.316 |
| CFG 10 + HiGS（3090 重跑） | 13.16 | 0.2967 | 0.940 | 0.323 |

- **判定（H6）**：在「相同力道」和「相同飽和度」兩把尺上都要贏過 CFG + HiGS（內插），三個候選裡只有它過：相同力道 +0.0027 [+0.0013, +0.0042]、相同飽和度 +0.0016 [+0.0005, +0.0028]（98.3% CI，參考組都用 3090 重跑的版本）。直接比 CFG 10 + HiGS（3090 重跑）：HPSv2.1 **+0.0016** [+0.0005, +0.0027]，ImageReward +0.008 [−0.015, +0.032]，CLIPScore −0.001 [−0.004, +0.002]（後兩者都不顯著）。
- **差距很小**：只有調高 CFG 那 +0.013 的八分之一，ImageReward 和 CLIPScore 看不出差別，顏色也一樣豔。這個候選是從 dev 上 19 個設定中選出來，再只在 test 上驗證一次。
- 原論文方向 低 5 / 高 10 + HiGS 在相同力道下**輸** CFG + HiGS（−0.0047 [−0.0060, −0.0033]，H2 不成立）。我們的猜測是 HiGS 本身已經在加高頻，再加高頻 CFG 就重疊了；**沒有驗證**。
- w_eff 為什麼 低 7.5 / 高 2.5 只有 5.55：(c − u) 的能量大多在高頻，從數據反推低頻只占約 34%，所以 w_eff 主要被高頻的倍數決定。這不是算錯。

## 6. 和 B 的 M1 同機比較

B 請組員用 ImageReward / CLIP 確認 w = 2.75 和 M1。我們用 B 的程式（`higs.type: temporal`、`configs/sdxl_temporal_m1.yaml` 的設定）在同一批 436 題、同一組 seed、同一張 3090 上重跑。

| 方法（test 436 題） | w_eff | HPSv2.1 | ImageReward | CLIPScore | 飽和度 | 過曝／死黑像素 |
|---|---|---|---|---|---|---|
| 論文 HiGS（w = 1.75） | 2.96 | 0.2718 | 0.476 | 0.834 | 0.223 | 0.15% |
| HiGS，w = 2.75 | 3.22 | 0.2758 | 0.448 | 0.828 | 0.283 | 3.8% |
| **HiGS + M1，w = 2.75（B）** | 3.13 | 0.2773 | 0.488 | 0.831 | 0.264 | 1.1% |

- **B 的數字重現了**：M1 比論文 HiGS +0.0054 [+0.0043, +0.0066]（B：+0.0053），只調 w +0.0039（B：+0.0039），M1 比只調 w +0.0015 [+0.0010, +0.0020]（B：+0.0015）。
- **B 擔心的「只調 w 是在迎合 HPS」，數據支持**：w = 2.75 的 HPS 變高，但 ImageReward −0.028 [−0.059, +0.003]、CLIPScore −0.006 [−0.009, −0.002] 反而變低，過曝像素從 0.15% 變成 3.8%。
- **M1 修掉了這個問題**：和只調 w 比，ImageReward **+0.040** [+0.024, +0.057]、CLIPScore +0.0025 [+0.0009, +0.0041]，飽和度較低，過曝像素只有 1.1%。所以 M1 不只是 HPS 較高，其他兩個指標也確認它比較好。
- 相同力道下，M1 也比 CFG + HiGS 內插高 +0.0039 [+0.0028, +0.0050]。
- 和第 2 節的關係：M1 和論文一樣固定在 CFG 2.5。單純 CFG 7.5 仍比 M1 高（HPS +0.0077、ImageReward +0.41），這是 CFG 2.5 這個基準本身的限制，不是 M1 的問題；M1 搭配較高的 CFG 會怎樣，我們沒有測。

## 7. 人眼盲測（一人、60 題）

**做法**：從 test 隨機抽 60 題（排除例圖的 4 題），6 組比較各 10 題。每組有 5 題左右對調，題目順序打亂，作答時看不到方法名稱。可以選「A 比較好」「差不多」「B 比較好」。評審只有一位（組員 C），判定標準沒有事先登記，結果只當參考。

| 比較（前者 vs 後者） | 前者贏 | 後者贏 | 差不多 | p（符號檢定） |
|---|---|---|---|---|
| HiGS vs CFG 2.5 | **9** | 1 | 0 | 0.02 |
| HiGS vs CFG 2.5 修圖（固定參數） | 3 | 4 | 3 | 1.00 |
| HiGS vs CFG 7.5（不用 HiGS） | 2 | **8** | 0 | 0.11 |
| CFG 7.5 + HiGS vs CFG 7.5 修圖（固定參數） | 6 | 2 | 2 | 0.29 |
| M1 vs HiGS w = 2.75（B） | 1 | 2 | **7** | 1.00 |
| FDG 10/5 + HiGS vs CFG 10 + HiGS | 6 | 3 | 1 | 0.51 |

- **人眼確實比較喜歡 HiGS 勝過 CFG 2.5**（9 : 1），這是唯一顯著的結果。
- **但 CFG 2.5 修圖之後，HiGS 的優勢就看不出來了**（3 : 4，3 題差不多）。這和第 3 節一致：CFG 2.5 時，HiGS 看得出來的好處，大多是後製也做得到的。
- CFG 7.5 時，HiGS 對修圖是 6 : 2。可能和修圖在高 CFG 下過曝較多有關（第 3.1 節），但不顯著。
- 不用 HiGS 的 CFG 7.5 贏論文 HiGS 8 : 2，方向和自動指標一致（第 2 節）。
- M1 對只調大 w：10 題有 7 題看不出差別。自動指標的差距（HPSv2.1 +0.0015）小到肉眼很難分辨，但第 6 節的過曝差異（1.1% vs 3.8%）也沒有讓評審明顯偏向 M1。
- 位置：左邊被選 27 次、右邊 20 次、差不多 13 次。每組左右各半，所以位置偏好不會偏向某個方法。

## 8. 失敗的嘗試

| 嘗試 | 結果 | 出處 |
|---|---|---|
| **空間遮罩**（第一輪，90 題）：ΔD 大的地方加強／減弱、方向一致性、cross-attention 物體位置，共 6 種 | 沒有一種贏過原版；顯著的差異都是變差。總強度相同時，「變化大的地方推弱」比「推強」好 +0.0062 [0.0041, 0.0086]，但也只和原版打平 | [results/partC/REPORT.md](../../results/partC/REPORT.md) |
| **隨時間變化的 Rc**（dev）：固定 0.15、0.03→0.2、0.2→0.03 | 都比原版 Rc = 0.05 差：−0.0110、−0.0050、−0.0089（CI 都 < 0） | `results/partC_fdg/dev_summary.csv` |
| **空間 CFG 遮罩**（dev）：預測轉向大的地方 CFG 推重／推輕 | 都沒贏「同一張遮罩上下左右翻轉」的對照組（推重 0.2867 vs 翻轉 0.2881；推輕 0.2848 vs 0.2865）。放在對的位置沒有幫助 | 同上 |
| **CFG 隨時間變化**（dev，平均不變）：前重、後重、只用中段 | 前重在相同力道下 +0.0026 [+0.0005, +0.0050]，後重 −0.0032，中段 −0.0119。前重沒有進 test | 同上 |
| **HiGS 顏色通道打 3 折**（dev） | 顏色不再變豔，但 HPS 相同力道下 −0.0051 | 同上 |

共同點：在這些設定下，分數主要由「整體推多重」和「整張圖的對比、顏色」決定，局部或時間上的重新分配沒有帶來穩定的好處。這不代表空間自適應一定沒用，只是在我們試的訊號和強度下沒有。

## 9. 限制

- **人眼評估只有一人、60 題。** 三個自動指標都偏好高對比、高飽和。盲測的評審是組員自己，知道研究假設，判定標準也沒有事先登記，只能看方向；要說「人比較喜歡哪個」需要更多評審。
- 只測了 SDXL、20 步、HPSv2 benchmark 的 prompt，每題一個 seed（沒測多樣性）。
- 修圖只調了四個整體統計量；更複雜的後製（例如局部對比）可能補回更多。
- dev 和 B 的 dev 相同，test 是 B 的 test 的子集（436/500），兩邊的 seed 一致。

## 10. 預先登記的假設（test 436 題）

| | 假設 | 結果 |
|---|---|---|
| H1 | FDG 低 5 / 高 10 + HiGS 贏論文 HiGS | 成立（+0.0201），但主要因為推得更重 |
| H2 | 同上，在相同力道下也贏 CFG + HiGS | **不成立**（−0.0047），原本就預期不會過 |
| H3 | CFG 2.5 時 HiGS 提高 ImageReward；CFG 7.5 時只提高 HPS | 成立（勉強） |
| H4 | 不用 HiGS、單純 CFG 7.5 贏論文 HiGS（HPS 和 ImageReward） | 成立 |
| H5 | FDG 低 2.5 / 高 7.5 + HiGS：顏色不變豔、HPS 不變 | **不成立**：顏色較不豔，但 HPS −0.0017 |
| H6 | 有候選在相同力道、相同飽和度下都贏 CFG + HiGS | 3 個中 1 個成立（低 10 / 高 5） |
| H7 | 修圖補回 ≥ 1/3 的 HiGS 進步 | 成立（53%、62%） |
| H8 | 垂直部分 HPS 較高、平行部分 ImageReward 較高 | 只成立一半 |

完整數字：[results/partC_fdg/test_hypotheses.csv](../../results/partC_fdg/test_hypotheses.csv)、[results/partC_fdg/report_numbers.csv](../../results/partC_fdg/report_numbers.csv)、[results/partC_fdg/test_summary.csv](../../results/partC_fdg/test_summary.csv)。

## 11. 檔案位置與重現

| 內容 | 位置 |
|---|---|
| FDG、HiGS 拆解、時間／空間 CFG、時變 Rc、力道量測 | [higs/fdg.py](../../higs/fdg.py)（不改 A 的檔案；hook 在 UNet 輸出和 `scheduler.step`） |
| 生圖（方法名用 `+` 組合，例如 `fdg10-5+higs`、`cfg5+higs+perp`） | [scripts/partC_fdg_run.py](../../scripts/partC_fdg_run.py) |
| 評分 | `scripts/partC_fdg_score.py`（HPSv2.1、飽和度）、`scripts/partC_imagereward.py`（higs-ir 環境）、`scripts/partC_clipscore.py`（CLIPScore、過曝比例） |
| 修圖測試 | `scripts/partC_saturation_test.py`（逐張）、`scripts/partC_retouch_fixed.py`（固定參數） |
| 分析與圖 | `scripts/partC_fdg_analyze.py`、`scripts/partC_fdg_hypotheses.py`、`scripts/partC_report_numbers.py`、`scripts/partC_report_figures.py` |
| 本機批次腳本 | `scripts/partC_run_test2_local.sh`、`scripts/partC_run_hwcheck_local.sh` |
| 測試 | `tests/test_fdg.py`（CPU，`python -m pytest -q tests`） |
| 人眼盲測 | `scripts/partC_human_eval_build.py`（抽題、縮圖）、`results/partC_fdg/human_eval_key.csv`（哪邊是哪個方法）、`results/partC_fdg/human_eval_votes.csv`（作答） |
| B 的 M1 同機重跑 | `scripts/partC_run_b_m1_local.sh`（方法名 `higs2.75+m1`，需要 B 的 `higs/variants/temporal_adaptive.py`，PR #3） |
| 第一輪（空間遮罩） | [results/partC/REPORT.md](../../results/partC/REPORT.md)、`higs/spatial.py`、`higs/variants/spatial_adaptive.py` |

圖片不進 git（每組 436 張，約 0.6 GB）。
