# 在 Kaggle 免費 GPU（T4 ×2）跑 Inkling-2-Mini 與 Qwen4-35B-A3B 去拒答版

用 Kaggle 免費的「GPU T4 x2」跑 Strata，對外開一個 OpenAI 相容 API。Inkling 用
[`tools/kaggle/strata_inkling_t4x2.py`](../tools/kaggle/strata_inkling_t4x2.py)；Qwen4-35B-A3B 用
[`tools/kaggle/strata_qwen4_t4x2.py`](../tools/kaggle/strata_qwen4_t4x2.py)（見[最後一節](#qwen4-35b-a3b-去拒答版sc117)）。

## 怎麼用

1. Kaggle 新增 Notebook，右邊 Settings：Accelerator 選 **GPU T4 x2**，Internet 打開。
2. （可選）Add-ons → Secrets 加一個 `STRATA_API_KEY`，每次開都用同一把鑰匙；沒設就每次隨機產生一把。
3. 把整個腳本貼進一格，執行。
4. 等它印出：

   ```
   ==== Strata is serving ====
   base_url: https://xxxx.trycloudflare.com/v1
   model:    inkling-2-mini-uncensored-sq-10
   api_key:  sk-...
   ```

   把這三個填進任何支援 OpenAI API 的程式就能用。網址每次開都不一樣。

開一次大約 3–9 分鐘（Kaggle 實測）：從原始碼編引擎給 T4 用，fork 83 秒、上游 235 秒；下載 SQ-10 47 秒、SQ-20 185 秒；載入 SQ-10 10 秒、SQ-20 85 秒。
Kaggle 一次最多跑 12 小時，腳本預設撐 11.5 小時（`KEEP_ALIVE_HOURS`）。

## 設定（改腳本開頭，或設同名環境變數）

| 名稱 | 預設 | 說明 |
|---|---|---|
| `MODEL` | `SQ-10` | `SQ-10`（10.5 GB）、`SQ-15`（14.3 GB）、`SQ-20`（19.3 GB）。數字越大越接近原版，越慢 |
| `CONTEXT` | `131072` | 上下文長度（token） |
| `TUNNEL` | `1` | 開 Cloudflare 臨時網址；`0` 只在 Kaggle 裡面 `127.0.0.1:8080` |
| `KEEP_ALIVE_HOURS` | `11.5` | 撐多久；`0` 測完就結束 |

## 腳本怎麼選引擎

腳本開頭先用 `nvidia-smi` 看有幾張卡、是哪一代，再照下面挑引擎和參數，並為那一代的卡編引擎：

| 找到的卡 | SQ-10、SQ-15 | SQ-20 |
|---|---|---|
| 2 張以上 | 這個 fork 的引擎，`--kv-gpu 1` | 上游引擎，`--gpus 2 --layer-split auto` |
| 1 張 | 這個 fork 的引擎，放不下的專家留在系統記憶體 | 同左 |
| 沒有 | 停下來，提示把 Accelerator 改成 GPU T4 x2 | 同左 |

兩張 T4 各 15 GB、中間沒有直連（PHB，沒有 P2P）。兩種擺法：

- **fork（`--kv-gpu 1`）**：模型放第一張卡，長上下文的注意力 K/V 放第二張卡；第一張卡放不下的專家也放第二張卡、在那裡算
  （`--expert-gpu auto`，預設就開：SQ-15 放 238 個、SQ-20 放 1,058 個，系統記憶體一個都不留）。用 DSpark 先猜幾個字再一起驗。
- **上游（`--gpus 2 --layer-split auto`）**：模型的層切兩半，一張卡放一半。

SQ-15 用 fork 生成快很多；SQ-20 就算專家都進了顯示卡，fork 每步還是要等第二張卡算一大批專家，上游切層比較快。

### 實測（Kaggle T4 ×2，`strata-inkling --bench`，fp8 K/V，生成 256 token，兩輪）

單位 tok/s，「fork／上游」。SQ-10 是 2026-11-30 量的；SQ-15、SQ-20 是 2026-12-01 用 fork `b023cf5` 量的。

| 情況 | 讀 prompt | 生成 |
|---|---|---|
| SQ-10 單卡 1K | 609–649 ／ 580–626 | 37–41 ／ 61–68 |
| SQ-10 單卡 8K | 545–593 ／ 526–565 | 51–54 ／ 18–19 |
| SQ-10 單卡 32K | 482–483 ／ 472–473 | 41 ／ 16.7 |
| SQ-10 雙卡 1K | 524–533 ／ 536 | 51–52 ／ 19.5 |
| SQ-10 雙卡 32K | 550–552 ／ 452 | 47 ／ 18.3 |
| SQ-10 雙卡 120K | 536–539 ／ 309–314 | 16.0 ／ 15.2 |
| SQ-15 雙卡 1K | 395–438 ／ 487–528 | 32.5–36.6 ／ 18.0–18.5 |
| SQ-15 雙卡 32K | 358–391 ／ 402–449 | 17.9–18.8 ／ 16.9–17.5 |
| SQ-20 雙卡 1K | 497–502 ／ 530–547 | 22.7–22.8 ／ 29.8–29.9 |
| SQ-20 雙卡 32K | 458 ／ 427–459 | 18.7–19.2 ／ 24.6–25.4 |

- SQ-10 單卡 1K 上游生成比較快，是因為上游用了 DFlash 2 草稿模型；但 8K 以上上游在 T4（sm_75）不開草稿，fork 快 2.5 倍以上。
- SQ-15：fork 生成在 1K 快 1.8–2.0 倍、32K 快約 6%；上游讀 prompt 快 12–23%。
- SQ-20：上游讀 prompt 和生成都比較快（上游切層時不開草稿）。
- 「單卡」只用一張 T4；腳本實際用的是「雙卡」那一列的設定。
- 腳本本身也在同一台跑過：認出兩張 T4、選 fork、編引擎 83 秒、下載 SQ-15 77 秒、載入 65 秒，測試問題 311 token 14.1 秒（含思考）。

### 經 server 實際問答（Kaggle T4 ×2，2026-11-30，溫度 0）

| 模型 | 短問題（含思考） | 對外網址問「17 × 23」 | 2 萬 token 長文找藏起來的暗號 |
|---|---|---|---|
| SQ-10 | 219 token 8.5 秒 | 這輪網址沒開成（已加重試，見下） | 答對，37.8 秒 |
| SQ-20 | 378 token 12.5 秒 | 答 391，2.2 秒 | 答對，42.9 秒 |

沒測：看圖、多人同時連線、超過 2 萬 token 的實際問答（bench 量到 120K）。

## Qwen4-35B-A3B 去拒答版（SC117）

腳本 [`tools/kaggle/strata_qwen4_t4x2.py`](../tools/kaggle/strata_qwen4_t4x2.py)，用法跟上面一樣：貼進一格、Accelerator 選 **GPU T4 x2**、Internet 打開、執行。
它會用 `nvidia-smi` 找卡、為 T4（sm_75）編 `strata-q4-lite`、從 Hugging Face 下載
[SC117/Qwen4-35B-A3B-abliterated-Strata](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Strata) 和 DFlash2 草稿模型、
開 server、問一題測試，再開 Cloudflare 臨時網址印出 `base_url` 和 API 金鑰。

| 名稱 | 預設 | 說明 |
|---|---|---|
| `TIER` | `auto` | `auto`：2 張卡用 Balanced（22.6 GB，`--expert-gpu 1`：第一張卡放不下的專家放第二張卡、在那裡算），1 張卡用 Compact（11.5 GB）。也可以直接寫 `Compact` 或 `Balanced` |
| `CONTEXT` | `204800` | 上下文長度（token）。T4 上只量到 32K，見下 |
| `VISION` | `cpu` | 看圖模組放哪：`cpu`（不占顯示卡）、`gpu`、`off` |
| `DFLASH2` | `1` | DFlash2 草稿模型：先猜一段再一起驗，貪婪輸出跟不開一樣（浮點誤差除外，見下） |
| `TUNNEL`、`KEEP_ALIVE_HOURS` | `1`、`11.5` | 同上 |

T4 每個 block 的共享記憶體只有 64 KiB，引擎讀 prompt 的 `gdn_chunk` kkt kernel 原本要 66,048 B，64 個 token 以上的 prompt 就報
`gdn_chunk kkt: invalid argument`。2026-12-07 起（`6c592ec70`）這種卡自動改用不加 padding 的 swizzled 排法，輸出跟原本相同（5060 Ti 上兩種排法的輸出逐位元相同）。

### 實測（Kaggle T4 ×2，`strata-q4-lite --prompts`，int8 K/V，生成 256 token，溫度 0，一輪）

短 prompt 是 3 題（19–29 token，程式、中文、英文）的平均，2026-12-06；8K、32K 是一份文件摘要，2026-12-07，fork `27b47f8`。單位 tok/s。

| 情況 | 讀 prompt | 一般解碼 | DFlash2 | 輸出跟一般解碼相同 |
|---|---|---|---|---|
| Compact 單卡 短 | - | 37.8 | 53.9（×1.42） | 3 / 3 |
| Balanced 雙卡 短 | - | 38.4 | 49.7（×1.30） | 1 / 3 |
| Compact 單卡 8K | 361（22.2 秒） | 37.3 | 40.2（×1.08） | 不同（第 102 個字起） |
| Compact 單卡 32K | 341（93.8 秒） | 34.6 | 41.0（×1.18） | 相同 |
| Balanced 雙卡 32K | 311（102.9 秒） | 35.3 | 38.1（×1.08） | 不同（第 149 個字起） |

- Compact 的 10,240 個專家全在一張 T4 上（8.00 GiB）。Balanced 第一張卡放 5,265 個、第二張卡放 4,975 個，兩邊都沒有從硬碟讀專家。
- 這台 T4 上，開 DFlash2 時 Compact 單卡比 Balanced 雙卡快約 8%（短 53.9 對 49.7、32K 41.0 對 38.1），一般解碼兩者差不到 2%。Balanced 是比較大、比較接近原版的量化，
  所以 2 張卡時腳本預設還是 Balanced；要快一點就設 `TIER=Compact`。
- 「不同」是投機驗證（一次算好幾個 token）和一般解碼（一次算一個）的浮點誤差累積出來的，本機 5060 Ti 也一樣（[DUAL-GPU.md](DUAL-GPU.md)）。
- Kaggle 不讓程式把 10.7 GiB 的 PLE 表鎖在記憶體（`RLIMIT_MEMLOCK`），改成需要時從硬碟讀，數字已經包含這個影響。

### 經 server 實際問答（Kaggle T4 ×2，Balanced，2026-12-06）

腳本完整跑過一次：編引擎 407 秒、下載 Balanced 109 秒＋PLE 61 秒、載入 155 秒（上下文 131,072、看圖放 CPU、DFlash2 開）。
測試題「用三句話介紹台灣的夜市」答得通順，192 token 5.7 秒（解碼 36.7 tok/s）。

沒測：204,800 上下文在 T4 上的實際長度（只量到 32K）、看圖、多人同時連線。
