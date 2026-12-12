# FDG + HiGS：實驗計畫（跑之前先寫好，避免事後挑結果）

**問題**：把 CFG 依頻率拆成兩份（低頻推輕、高頻推重，FDG, arXiv 2506.19713），再疊上 HiGS，會不會贏過論文原版 HiGS？

**設定**：SDXL、20 步、1024×1024、每個方法同一組 seed。原本全部在同一張 RTX 4090 上跑；第 4 階段（第二批 test）因伺服器暫停使用，改在 RTX 3090 上跑，並用 3090 重跑兩組參考確認換卡沒有影響（2026-12-12 補註，見 docs/c/PART_C.md 第 1 節）。
主要指標 HPSv2.1；另看 ImageReward、飽和度。

## 第 1 階段：dev 100 題，選設定

| 方法 | 用途 |
|---|---|
| `higs` | 論文原版（w=1.75、CFG 2.5），比較基準 |
| `cfg2.5` | 沒有 HiGS |
| `cfg3.5+higs`、`cfg5+higs`、`cfg7.5+higs` | **同力道對照組**：只是把 CFG 調大 |
| `fdg2.5-5+higs`、`fdg2.5-7.5+higs`、`fdg2.5-12+higs` | FDG＋HiGS（低頻 2.5，高頻 5／7.5／12） |
| `fdg2.5-7.5`、`fdg2.5-7.5+higs2.75` | 拆解：沒有 HiGS／HiGS 加重 |
| `higs2.75`、`higse0`、`higs2.75e0` | 只改 HiGS 設定（w、η） |

補充（dev 開跑後、看到 dev 結果前加的）：4 題試跑時 `fdg2.5-12+higs` 的力道 11.4 超出對照組範圍（最高 9.9），
所以多跑一個對照組 `cfg10+higs`。

補充 2（**看到 dev 結果後**才加的，仍只用 dev；大考還沒跑）：FDG＋HiGS 都贏 `higs`，但在同力道下都輸 `cfg*+higs`。
加跑 4 個來找原因：`cfg5`、`cfg7.5`（沒有 HiGS：CFG 正常大小時 HiGS 還有沒有用？）、
`fdg5-10+higs`（FDG 論文給 SDXL 的 5／10）、`fdg5-2.5+higs`（反過來，低頻推重）。

「力道」= w_eff：最後加上去的 guidance 投影到 CFG 方向上的倍數（GA-Eval, arXiv 2602.22570）。

**進第 2 階段的條件**：非對照組的方法裡，HPSv2.1 比 `higs` 高且 95% CI 不含 0 的，取最高分的一個。沒有就停，寫成負面結果。

## 第 2 階段：test 436 題，只跑一次

test = B 的 500 題扣掉 dev 100 題與 Part C 第一次實驗用過的 50 題。
跑：`higs`、選出的方法、以及第 1 階段 w_eff 在它兩側的 `cfg*+higs` 對照組。

**「贏過原版」**：HPSv2.1 比 `higs` 高，95% CI 不含 0，且 ImageReward 沒有顯著變差。
**「不只是推比較大力」**：比同力道的 `cfg*+higs`（內插）也高，95% CI 不含 0。
兩個分開報告；只過第一個，就寫「贏原版，但只是推得比較大力」。

## 第 2 階段的最後設定（dev 跑完後、test 開跑前寫定，之後不改）

dev 結果見 `dev_summary.csv`。依規則選出的方法是非對照組裡最高分的 `fdg5-10+higs`（0.2877，比 `higs` +0.0176）。
另外 dev 上看到兩件事，一併用 test 驗證。test 跑 8 組：
`higs`、`cfg2.5`、`cfg7.5`、`cfg3.5+higs`、`cfg7.5+higs`、`cfg10+higs`、`fdg5-10+higs`、`fdg2.5-7.5+higs`。

| 假設 | 怎麼算成立（test 436 題，95% CI） |
|---|---|
| H1 FDG＋HiGS 贏原版 | `fdg5-10+higs` − `higs`：HPSv2.1 的 CI > 0，ImageReward 沒有顯著變差 |
| H2 不只是推比較大力 | `fdg5-10+higs` 比同 w_eff 的 `cfg*+higs`（內插）高，CI > 0（dev 上是**輸**的，預期不成立） |
| H3 CFG 正常時 HiGS 只剩 HPS 有進步 | `cfg2.5`→`higs` 的 ImageReward CI > 0；但 `cfg7.5`→`cfg7.5+higs` 的 ImageReward CI 含 0，HPSv2.1 CI > 0 |
| H4 光調 CFG 就贏原版 HiGS | `cfg7.5`（沒有 HiGS）− `higs`：HPSv2.1 和 ImageReward 的 CI 都 > 0 |
| H5 FDG 的好處是顏色不變豔 | `fdg2.5-7.5+higs` − `cfg3.5+higs`：HPSv2.1 CI 含 0，飽和度 CI < 0 |

H3–H5 是看了 dev 才提出的，所以只認 test 的結果。「CI 含 0」只代表看不出差別，不代表證明沒差。

## 第 3 階段：新方法（開跑前寫定；同樣先 dev 100 題，再 test 436 題）

動機：第 1 階段顯示分數主要看力道，所以只找「同力道下仍贏 `cfg*+higs`」的方法。共 19 個設定（`STAGE3`）：

| 組 | 設定 | 想知道什麼 |
|---|---|---|
| HiGS 拆解 | `perp`／`par`、`lc0.3` | HiGS 的好處來自「順著 CFG 方向」還是「垂直的部分」？顏色通道重要嗎？ |
| 低頻推重的 FDG | `fdg7.5-2.5`、`7.5-5`、`10-5`、`5c2.5-2.5`、`7.5c5-5` | 第 1 階段唯一在同力道略勝的是 `fdg5-2.5+higs` |
| CFG 隨時間變 | `early`／`late`／`mid` | 平均力道不變，換時間分配 |
| CFG 隨空間變 | `turn`、`turn-`，對照組 `turnx`、`turn-x`（同一張遮罩左右上下翻轉） | 空間分配有沒有用（Part C 本題） |
| 時變 Rc | `rc0.15`、`rc0.03-0.2`、`rc0.2-0.03` | Part C 分工裡還沒做的 |

**進 test 的條件**：dev 上比同 w_eff 的 `cfg*+higs`（內插）HPSv2.1 高、CI > 0，且 ImageReward 沒有顯著較低；
空間組還要贏自己的翻轉對照組。時變 Rc 改跟 `higs` 比。最多取 2 個（差值最大的）。
一次試 19 個，dev 上可能有 1 個左右是碰巧，所以只有 test 也過才算數。

`perp` 的特別說明：它拿掉的正是 w_eff 量得到的那部分，所以「同 w_eff 下贏」對它是必然的，不能當證據；
它要跟 `cfg5+higs` 直接比。

## 第 4 階段：第二批 test（dev 第 3 階段跑完後、看到任何 test 分數前寫定）

dev 第 3 階段的結果：
- 時變 Rc 三種都比原版差。空間遮罩（`turn`、`turn-`）都沒贏自己的翻轉對照組。兩者到此為止。
- 同 w_eff 下贏最多的是 `fdg7.5-2.5+higs`（+0.0059）、`fdg10-5+higs`（+0.0042），依規則進 test。
- **發現比較軸有問題**：w_eff 主要算到高頻，飽和度主要受低頻影響。低頻推重的 FDG 用 w_eff 比會佔便宜，用飽和度比會吃虧
  （例：`fdg7.5-2.5+higs` 飽和度 0.292，同飽和度的 `cfg*+higs` 約 0.294 分，比它的 0.291 高）。
  所以改成**兩個軸都要贏才算真的贏**。dev 上兩軸都偏正的是 `fdg10-5+higs` 和 `fdg7.5c5-5+higs`（低頻推重但顏色通道少推），
  因此多加 `fdg7.5c5-5+higs`，並註明它是例外加入的。
- 加 `cfg5+higs` 當對照，讓內插的間距不要太大。

| 假設 | 怎麼算成立（test 436 題，95% CI） |
|---|---|
| H6 真的有方法贏 | `fdg10-5+higs`／`fdg7.5-2.5+higs`／`fdg7.5c5-5+higs` 任一個：對 `cfg*+higs`，同 w_eff 與同飽和度的 HPSv2.1 差值 CI 都 > 0，且兩軸的 ImageReward 都沒有顯著較低。三個一起看，所以用 98.3% CI |
| H7 HiGS 的 HPS 有一大部分只是「修圖」 | 把 `cfg2.5` 的圖後製成和 `higs` 同銳利度、對比、飽和度（`all`），HPSv2.1 增加量 ÷ HiGS 的增加量，比例的 CI 下限 > 1/3。`cfg7.5` → `cfg7.5+higs` 同樣做 |
| H8 HiGS 兩部分作用相反 | `cfg5+higs+perp` − `cfg5+higs+par`：HPSv2.1 CI > 0，ImageReward CI < 0 |
