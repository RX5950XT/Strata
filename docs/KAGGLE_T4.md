# 在 Kaggle 免費 GPU（T4 ×2）跑 Inkling-2-Mini 去拒答版

用 Kaggle 免費的「GPU T4 x2」跑 Strata，對外開一個 OpenAI 相容 API。腳本：
[`tools/kaggle/strata_inkling_t4x2.py`](../tools/kaggle/strata_inkling_t4x2.py)。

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

第一次開大約要 15–20 分鐘：編譯引擎約 10 分鐘（從原始碼編給 T4 用），下載模型 10.5 GB 幾分鐘。
Kaggle 一次最多跑 12 小時，腳本預設撐 11.5 小時（`KEEP_ALIVE_HOURS`）。

## 設定（改腳本開頭，或設同名環境變數）

| 名稱 | 預設 | 說明 |
|---|---|---|
| `MODEL` | `SQ-10` | `SQ-10`（10.5 GB）、`SQ-15`（14.3 GB）、`SQ-20`（19.3 GB）。數字越大越接近原版，越慢 |
| `CONTEXT` | `131072` | 上下文長度（token） |
| `TUNNEL` | `1` | 開 Cloudflare 臨時網址；`0` 只在 Kaggle 裡面 `127.0.0.1:8080` |
| `KEEP_ALIVE_HOURS` | `11.5` | 撐多久；`0` 測完就結束 |

## 為什麼 SQ-10 用這個 fork 的引擎、SQ-20 用上游的

兩張 T4 各 15 GB、中間沒有直連（PHB，沒有 P2P）。兩種擺法：

- **fork（`--kv-gpu 1`）**：整個模型放第一張卡，長上下文的注意力 K/V 放第二張卡，用 DSpark 先猜幾個字再一起驗。
  模型放得進一張卡（SQ-10）時最快。
- **上游（`--gpus 2 --layer-split auto`）**：模型的層切兩半，一張卡放一半。模型大到一張卡放不下（SQ-20）時，
  它能全部放進顯示卡；fork 的擺法會把一部分專家留在系統記憶體，反而慢。

### 實測（Kaggle T4 ×2，2026-11-30，`strata-inkling --bench`，fp8 K/V，生成 256 token，兩輪）

單位 tok/s，「fork／上游」。

| 情況 | 讀 prompt | 生成 |
|---|---|---|
| SQ-10 單卡 1K | 609–649 ／ 580–626 | 37–41 ／ 61–68 |
| SQ-10 單卡 8K | 545–593 ／ 526–565 | 51–54 ／ 18–19 |
| SQ-10 單卡 32K | 482–483 ／ 472–473 | 41 ／ 16.7 |
| SQ-10 雙卡 1K | 524–533 ／ 536 | 51–52 ／ 19.5 |
| SQ-10 雙卡 32K | 550–552 ／ 452 | 47 ／ 18.3 |
| SQ-10 雙卡 120K | 536–539 ／ 309–314 | 16.0 ／ 15.2 |
| SQ-20 雙卡 1K | 407–417 ／ 501–505 | 20.3 ／ 29.6 |
| SQ-20 雙卡 32K | 362–364 ／ 418–421 | 13.4 ／ 24.5 |

- SQ-10 單卡 1K 上游生成比較快，是因為上游用了 DFlash 2 草稿模型；但 8K 以上上游在 T4（sm_75）不開草稿，fork 快 2.5 倍以上。
- SQ-20：fork 留了 1,123 個專家在系統記憶體；上游切層後全部在顯示卡，讀 prompt 和生成都比較快（上游切層時不開草稿）。
- 「單卡」只用一張 T4；腳本實際用的是「雙卡」那一列的設定。

沒測：SQ-15 的對照（下一輪補）、看圖、多人同時連線。
