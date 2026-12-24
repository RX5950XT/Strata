# 雙卡研究：第二張卡怎麼幫上忙

研究日期 2026-09-28。目標機器：RTX 5060 Ti 16 GB（主卡，sm_120）＋ RTX 3060 Ti 8 GB（sm_86），兩張都跑在 PCIe 4.0 x8，沒有 NVLink，也不能走 P2P（Windows、WDDM、GeForce）。

## 現在的設定與速度（2026-12-24，上游 0.2.41，引擎 0.1.93）

三個模型都是去拒答版、200K 上下文（204,800）、8 位元 KV、投機解碼和看圖都開，兩張卡一起用。面板用 `PANEL.bat` 開。

| | Qwen4-35B-A3B（預設） | Qwen3.8-Flash-Next | Muse-Glimmer 1.5 30B |
|---|---|---|---|
| 量化 | SC117 Balanced（`.strata`） | SC117 GSQ-RCO IQ3_XXS | Kujirachan GSQ-RCO CHiPS IQ3_XXS |
| 設定檔（`configs/`） | `strata-qwen4-35b-a3b-balanced-abliterated.json` | `strata-sc117-iq3_xxs.json` | `strata-muse-glimmer-chips-iq3_xxs.json` |
| 引擎（`engine-local/`） | `q4lite/strata-q4-lite.exe` | `strata.exe` | `glimmer/strata-glimmer.exe` |
| 投機解碼 | DFlash2，自動挑 2／3／4／6／8 | MTP，`--spec 4 --spec-min-p 0.5` | DFlash-2，`--draft-k 7` |
| 3060 Ti 做什麼 | 放主卡裝不下的專家 | 放第二批專家、看圖 | 第 32 層以後、看圖 |
| 其他重要設定 | `STRATA_Q4_ARCH_EXACT=1`、`STRATA_Q4_D_HC=0`、看圖放主卡 | `--prefill 8192`、`--mtp-window 65536`、主卡留 1036 MiB、副卡留 700 MiB | `--split-layer 32`、主卡留 1536 MiB、副卡留 700 MiB |
| **讀 prompt（tok/s）** | **1630–1766** | **1399–1429** | **1426–1438** |
| **寫故事（tok/s）** | **79–80** | **44–48** | **38** |
| **寫程式（tok/s）** | **92–102** | **57–58** | **62–86** |
| 啟動時間 | 33–37 秒 | 60–67 秒 | 64–71 秒 |
| 卡在哪 | 主卡計算（忙 96–97%） | 專家放不進顯存，GPU 和 CPU 輪流（CPU 約 78%） | GPU 解壓計算，兩張卡輪流（約 60%／36%） |

量法：經 `terminal/serve/server.py`、上面的設定檔、溫度 0、關思考。先讀約 2.3 萬 token，再接著寫故事和 B-tree 程式各 900 個 token；三個模型交錯跑 2 輪，表中是兩輪的最低到最高，時間含送出請求到收完。
**API**：面板開著時是 `http://127.0.0.1:8791/v1`（OpenAI：`/chat/completions`、`/responses`；Anthropic：`/messages`），預設不用金鑰。只載入一個模型時，`model` 填什麼都可以。引擎自己的埠（18500 起）用隨機金鑰，不要直接連；設定檔裡的 8080 在面板模式不會用到。12/24 三個模型都從面板載入、經 API 問話和看圖測過。

Muse 設定檔的 `gpu` 要寫編號 `[0, 1]`，並加 `"gpu_order": "as_given"`、`"glimmer_vision_device": "gpu"`：面板不收逗號連起來的卡片代號，伺服器的清單不認代號，少了後兩個會把小卡排前面（顯存爆掉）、看圖改回 CPU。另外要有 `"base_family": "glimmer"`、`"base_model": "GSQ-RCO-CHiPS-IQ3_XXS"`，模型頁的設定區才選得到它。

只有 2 輪，同設定重跑會差約 10%，Muse 寫程式差更多。和下面各節的數字題目、長度不同，不能直接比。

### Qwen4 記住讀過的對話（2026-12-25）

以前只有「接著上一句聊」不用重讀，其他情況都從頭讀。現在讀 prompt 時會在幾個位置留存檔點，換對話時把整段對話停到 RAM，回來再搬回顯存（`engine/src/q4lite/q4_prompt_cache.hpp`）。

| 約 2 萬 token 的對話，經 `server.py`、思考開著，整題花的時間 | 以前 | 現在 |
|---|---|---|
| 重新產生 | 15.2 s | 2.1 s |
| 改問題再問 | 14.2 s | 1.0 s |
| 有圖的對話，重新產生 | 12.8 s | 0.3 s |
| 換別的對話，再回到有圖的對話 | 13.0 s | 0.6 s |
| 回到對話前段，換個問題 | 13.6 s | 3.3 s（多寫了 76 個 token） |

- 存檔點位置：系統提示結尾、最後一則訊息開頭、長訊息的最後一批、每 16,384 個 token、上次回答結尾。一個 73 MiB，每個對話最多 8 個。
- 停到 RAM 的對話最多用 8 GiB（`--prompt-cache-gb N`，0 是關掉），超過就丟最久沒用的；電腦剩不到 6 GiB 時不再存。被拿掉不到 2,048 個 token 的對話不停放。
- 內容準不準：單卡、不用草稿時，重新產生、切走再回來共 5 次，寫出的 token 全部相同。雙卡加草稿時不保證每次一樣，整篇重讀也會這樣，和存檔點無關。
- 只在單人使用（`--parallel 1`）、彈性 KV、`--df2` 或不用草稿時有效；`--mtp`、`--dflash2`、`--loop` 時自動關掉。

**同一天試了、沒有採用的**：

| 試什麼 | 結果 |
|---|---|
| Muse：讓 3060 Ti 的 IQ3 權重也換成重排格式 | 讀 1450，原本 1367／1465；多給它顯存、換到 148/165 個也是 1453 |
| Muse：每次猜 4 個字（原本 7 個） | 整體 47，原本 57–59 tok/s |
| Muse：主卡放 34／35 層（原本 32） | 讀 1606／1721（原本約 1467），但每輪寫慢 2–4%／3–11%。副螢幕移走、主卡空出顯存後再試 |
| Qwen3.8：`--expert-gpu-pcie-frac` 0.15／0.6（原本 0.3） | 寫程式 50.6／47.9，原本 52.4 tok/s |

## 結論（最初的研究，2026-09-28）

**把 3060 Ti 當成「第二個 expert cache」，接在 CPU expert pool 的 hook 裡。**

- 5060 Ti 維持現狀：attention、GDN、router、shared expert、MTP、KV、輸出頭，以及它自己的 expert cache。
- 3060 Ti 放 profile 裡「主卡放不下的下一批」expert，並且跟主卡一樣跟著對話換槽、經自己的 PCIe 分擔 miss（實作結果見下）。
- CPU 繼續算兩張卡都沒有、也沒被分走的 miss。

預估解碼速度（模型推估，還沒實測，誤差 ±20%）：Q2_0 4K 從 87 到約 100 tok/s（+15%），IQ3_XXS 4K 從 65 到約 77 tok/s（+18%）。長 context 的 miss 更多，增益百分比會更高。Prefill 大致不變。

## 實作結果（2026-09-28，第二版）

用法不變：`setup.py --expert-gpu yes`，或在設定檔加 `"expert_gpu": "<第二張卡 UUID>"`、引擎參數加 `--expert-gpu 1 --expert-gpu-reserve-mib 700`。引擎要用這份原始碼自己編（`86;120`）。第二張卡不能用時，引擎印一行 `expert GPU ... disabled: <原因>`，照常用單卡跑。

### 架構：第二張卡交給一個獨立的工作行程

引擎發現 `--expert-gpu` 時，會用同一個 `strata.exe` 啟動一個看不到主卡、只看得到第二張卡的工作行程（`strata --expert-gpu-worker ...`，`src/core/expert_gpu.cpp` 的 `Worker`），用 job object 綁住，引擎結束它就跟著結束。expert 區改放在具名的共用記憶體（pagefile section），兩個行程看到同一份，不多佔 RAM。引擎負責所有決定（哪些 expert 放第二張卡、哪些 miss 交給它、換哪些槽），工作行程只負責搬資料和計算，兩邊用共用記憶體裡的計數器交接。

第二張卡現在做的事，和主卡一樣：

| | 主卡 | 第二張卡 |
| --- | --- | --- |
| 快取裡的 expert（解碼） | ✓ | ✓（profile 排名在主卡之後的那一批） |
| 跟著對話換槽（每 4 輪最多 96 個） | ✓ | ✓（同一層內換，和主卡不重複） |
| 從 RAM 經自己的 PCIe 搬 miss 來算（解碼） | ✓（剩下的 55%） | ✓（先拿 30%，`--expert-gpu-pcie-frac`） |
| 讀 prompt 時算 expert | ✓ | —（併入上游 0.1.15 時拿掉，見下） |

### 實測（Ryzen 7 5700X、96 GB RAM、IQ3_XXS、經 `serve/server.py`、每次 400 token）

同一段時間內交錯跑。這台機器同一份工作量前後會差到 ±15%，所以看同一行的比較：

| 設定 | 單卡 tok/s | 雙卡 tok/s |
| --- | --- | --- |
| Qwen IQ3_XXS、262K context（看圖也在第二張卡） | 28.2、29.3 | 31.5、33.8；安裝後另一次 33.1、37.3 |
| orca IQ3_XXS、262K | 25.4、27.6 | 32.6、36.3 |
| orca IQ3_XXS、200K | 24.3、25.7 | 29.8、31.8 |
| `bench/expert_gpu_smoke.py`（8K context、200 token） | 28.4、27.2；另一次 22.2 | 35.0、34.6；另一次 27.0 |

- 解碼：雙卡快 12–32%。orca 這次也變快了：第一版因為鎖定上限只能鎖 35 GiB，沒有增益。
- 讀 prompt：71 token 的第一個請求，首字時間約 2.5–2.6 秒（單卡 2.5–4.5 秒）。
- 雙卡和單卡的 greedy 輸出 200/200 token 一樣（smoke）。單卡讀 prompt 後的 GDN 狀態雜湊，和這次修改前逐位元相同。

### 併入上游 0.1.15（2026-09-28）

上游把讀 prompt 的路徑整段改寫（llama.cpp 的 MMQ、整段串流，長 prompt 約快 2 倍），也加了同樣做法的 AVX2 多 token CPU kernel。合併時：

- 讀 prompt 用上游的新寫法。舊版「第二張卡每層分擔約 40% expert」接不上新寫法，拿掉了（`--expert-gpu-prefill-frac` 已移除）。重新接上最多只省長 prompt 約 10–15% 的時間，卻要改上游正在頻繁更新的核心程式，每次同步都會再衝突。
- CPU 的 AVX2 多 token kernel 用上游的版本，這邊的版本不再保留。
- 解碼時 GPU 每層的改進（IQ 投影一次解碼給所有 token、只讀 CPU 算的那幾列）保留，結果逐位元不變。

同一段時間交錯跑（Qwen IQ3_XXS、16K context，`generate`）：

| | 上游 0.1.15 單卡 | 合併版單卡 | 合併版雙卡 | 合併前雙卡 |
| --- | --- | --- | --- | --- |
| 解碼 300 token（tok/s） | 32.2、32.0、31.8 | 32.3、32.9、32.5 | 43.3、41.2、43.8 | |
| 讀 4457 token 的 prompt（tok/s） | 427、425 | | 470、457 | 345、347 |

- 單卡時合併版和上游的 greedy 輸出 200/200 token 相同。
- 評估過但沒做：hyper-connection 的 `gr_down` / `gr_up`（每輪合計約 2.7 ms）改寫、orca 的 hc 權重改讀原本的 Q6_K/Q8_0。兩者各自最多省約 1–2%，前者還會改變加總順序（結果不再逐位元相同），不划算。

### 量到的問題和解法

1. **鎖定記憶體的上限，是所有 GPU 加起來的總額，約 78 GiB（這台 96 GB 的電腦）**。同一個行程有兩個 GPU context 時，每鎖 1 GiB 會同時算在兩張卡上，所以第一版只能鎖約 39 GiB。改成兩個行程以後，主卡照單卡的方式鎖滿整個 expert 區（Qwen 39 GiB、orca 49 GiB），工作行程用剩下的額度，鎖住前面的層，給自己的 PCIe 讀取用：預設是 RAM 的 3/4，扣掉主卡已鎖的量，再留 2 GiB（Qwen 29.6 GiB、orca 19.7 GiB）。可以用 `--expert-gpu-pin-gib` 指定。量法：兩個行程鎖同一塊共用記憶體，41 + 30 GiB 正常，44 + 34 GiB 在第 78 GiB 時失敗。
2. **沒事做的卡會在 1 秒內掉到 P8，PCIe 也降到 Gen1**。讀 prompt 的那幾秒，第二張卡沒有工作，回覆一開始要花約 1.5 秒爬回全速（每組 expert 一開始 88 µs，熱了以後 7 µs）。現在一個請求一開始，引擎就通知工作行程保溫：每 1 ms 送一個 1 ms 的空轉 kernel，請求結束 1 秒後才停。間隔拉到 15 ms 不夠，約 7 秒後還是會掉速。
3. **WDDM 每次 CUDA 呼叫約 10 µs，而且同一個行程開多條執行緒送也不會更快**。解碼時：
   - 工作行程每層原本要約 12 次呼叫，現在改成一個 CUDA graph，依 (格式, token 數, k) 各錄一份。
   - 主卡每層的 PCIe 搬運（2 次 `cudaMemcpyAsync` 加 1 次 `cudaLaunchHostFunc`，約 80 µs）原本卡在 CPU 開始算之前，改成交給 Verifier 的專用執行緒送出。上游 0.1.14 起預設改用 copy kernel（`--pcie-mode auto`，issue #31），這條執行緒只在 `--pcie-mode dma` 時用到。
4. 第一版留下的 3 件事仍然有效：WDDM 的 `cudaMalloc` 要等第一次寫入才真的佔用記憶體，所以槽位先寫零，再檢查保留量；表格和輸入一次複製進去、結果一次複製回來；不用 zero-copy。

### 還沒做的

- 讀長 prompt 時，現在卡在主卡上 expert 以外的部分（attention、GDN、PLE），這部分第二張卡幫不上。
- CPU 算 expert 仍是解碼的主要瓶頸：RAM 實測只讀得到約 25 GB/s，CPU 和兩張卡的 PCIe 讀取共用這個上限。
- 工作行程只在 Windows 上實作；其他平台的引擎會照常用單卡跑。

## 跟上游 layer split 比較（2026-09-29，引擎 0.1.24）

上游 0.1.24 內建另一種雙卡做法：模型的層切兩段，每張卡跑自己那段（`--gpus 0,1` / `--layer-split`，docs/MULTI_GPU.md）。每張卡都要放一份 dense 權重、自己的 KV、prompt 暫存，還多留 1 GiB，所以 8 GB 的 3060 Ti 扣完就沒空間放 expert：

- 262K、131K、65K、32K context 都開不起來（`layer split, CUDA1 expert cache: no room`），純上游版本一樣。
- 硬壓到 16K、`--prefill 512`、`--vram-reserve-mib 0` 才跑得動，3060 Ti 只分到第 47 層：解碼 10–16 tok/s、prefill 33 tok/s，比單卡還慢。

所以這台繼續用 `--expert-gpu`。兩者不能同時開（引擎直接報錯）；setup 對 8 GB 以上的卡都會提供 layer split，但第二張卡不到 12 GB 時會提醒它會拖慢讀 prompt（上游 #448），並建議改當 expert 快取；已經設定 `expert_gpu` 的模型啟動時不會再問。

合併 0.1.24 後經 server 的實測（greedy、兩輪交錯，tok/s）：

| | Qwen 解碼 | Qwen prefill 16K / 64K | Orca 解碼 | Orca prefill 16K / 64K |
| --- | ---: | ---: | ---: | ---: |
| 0.1.24 + worker | 44.6 / 42.1 | 1148 / 1093 | 37–40 / 36 | 1415 / 1421 |
| 0.1.20 + worker | 44.0 / 41.7 | 840 / 808 | 36–40 / 37 | 883–960 |
| 0.1.24 單卡 | 30–31 | ~1005 | 26–33 | ~1400 |

## 併入上游 0.1.38（2026-10-04）

上游又加了第三種雙卡做法 `--peer-device N`：同一個行程開兩張卡的 context，第二張卡放額外的 expert。這台開不起來，第二張卡建 stream 時就 `peer experts: stream: out of memory`：同一個行程鎖住的記憶體要按卡數重複計算（上面「鎖記憶體上限」那段），arena 鎖 39 GiB 後就沒有餘量。所以繼續用 `--expert-gpu` worker，兩者並存在程式裡。

經 server 的實測（greedy、交錯，tok/s；解碼為寫程式 / 英文故事 / 中文三題）：

| | Qwen 解碼 | Qwen prefill 16K / 64K | Orca 解碼 | Orca prefill 16K / 64K |
| --- | ---: | ---: | ---: | ---: |
| 0.1.38 + worker | 45.4 / 43.8 / 40.7 | 1322 / 1307 | 38.9 / 33.9 / 35.3 | 1419 / 1389 |
| 0.1.24 + worker | 45.5 / 39.7 / 35.4 | 1164 / 1151 | 30.3 / 28.4 / 26.4 | 1155 / 1183 |
| 0.1.38 單卡 | 38.1 / 37.5 / 35.7 | 1322 / 1309 | — | — |
| 純上游 0.1.38 單卡 | 37.9 / 36.6 / 36.6 | 1307 / 1307 | — | — |

- 中文解碼變快主要來自上游的 CJK 草稿詞表（`data/draft_vocab.bin` 複製到 `mtp/rt`）。
- 重開機或閒置一陣子後，3060 Ti 前幾題會慢 3–5 倍（還在 P8 / PCIe Gen1），量測要丟掉這幾輪。
- `--prefill auto` 的上限在這個 fork 預設 16384（上游 32768）；要更大用 `auto:32768` 或 `STRATA_PREFILL_AUTO_MAX`。

## 併入上游 0.1.43（2026-10-12）

上游改寫了 Git 歷史，和這個 fork 沒有共同祖先：舊 main 的 `6f32ec07` 和上游新的 `a1641e9f` 內容完全相同，所以把 `a1641e9f..舊 main` 的改動重放到上游 `7695859a` 上，再記成同時接兩邊的 merge（不用 force push）。

- QSA indexer 一次寫多格、verify 的 DMA 發送：改用上游的寫法（`append_steps`、`cudaMemcpyBatchAsync`），這邊的版本拿掉。
- worker 接手的 expert 原本標 `-2`，但上游的 route tail skip 也用 `-2` 表示「這個 expert 不算、補零」，會把 worker 的列清成 0 並算成略過。改成 `-3`。
- setup 的 `configs/` 路徑改成呼叫時才從 `ROOT` 算（`configs_dir()`），面板改經 `subprocess.call` 開：setup 的測試不會再寫進真正的 `configs/`，也不會開出真的面板。

經 server 的實測（orca IQ3_XXS 262K、`--expert-gpu`、關看圖、`temperature` 0.6、生成 400 token、各跑一次，所以 ±15% 內不算差別）：

| prompt | 讀 prompt tok/s（0.1.39 → 0.1.43） | 生成 tok/s（0.1.39 → 0.1.43） | MTP 接受率 |
| ---: | ---: | ---: | ---: |
| 64K | 1627 → 1535 | 36.8 → 44.2 | 61% → 70% |
| 128K | 1604 → 1610 | 39.0 → 43.0 | 73% → 58% |
| 150K | 1576 → 1589 | 38.2 → 48.5 | 68% → 69% |
| 200K | 1546 → 1555 | 36.0 → 47.4 | 62% → 64% |
| 250K | 1485 → 1499 | 38.7 → 43.5 | 65% → 63% |

- 生成每個長度都快 10–27%，讀 prompt 大致持平。第二輪對照因為系統記憶體不足被中止，沒有重複驗證。
- 陷阱：沒開模型時其他程式就佔約 43–45 GB 的 commit，arena 一次要 53.5 GB，Windows 的 commit 上限只有約 102–106 GB。上限不夠時引擎印 `shared section refused (error 1450 / 1455)` 退出，前一個沒關乾淨的 `strata.exe` 也會佔住整塊 arena。量測腳本每次啟動前都要先清掉殘留的 `strata.exe`。

### Windows 共用 arena 啟動修正（2026-10-13）

在同一台 96 GB、5060 Ti + 3060 Ti 的機器重現：orca 載入 CUDA 與 vision 後，可用 commit 約 45.4 GiB，49.8 GiB 的 `SEC_COMMIT` section 報 1450。現在僅在 1450／1455 時改用 `SEC_RESERVE`，再由 `VirtualAlloc(MEM_COMMIT)` 配置；本機實測這條路徑可讓 Windows 擴充分頁檔，正常路徑不變。失敗時會釋放 view 與 handle，仍回報錯誤。

`tools/test_shared_reserve_windows.py` 檢查正常配置、兩種錯誤備援、共用內容與失敗清理；`build-dual.bat` 通過 sm_86／sm_120 編譯。原 orca 設定（雙 GPU、vision、204800 context）啟動成功，log 出現 `committed after reservation`，API 實際回覆 `OK`。當次只驗證啟動，仍有 commit 餘裕不足警告；備援不代表分頁檔上限或 RAM 可以無限增加。後續長上下文與效能調整見下節。

### Windows CPU 競爭下的解碼調整（2026-10-14）

本機 config 的 `env` 加入 `"STRATA_ABOVE_NORMAL": "1"`，主引擎與第二張卡的 expert worker 都以 AboveNormal 啟動，讓 Windows 較優先給它們 CPU 時間。預設及 `0` 不變更優先權，其他值報錯；不改模型計算。僅 Windows 有這個選項。

同一台 Ryzen 7 5700X、96 GiB RAM、5060 Ti + 3060 Ti，背景程式繼續執行，100k prompt 快取暖機後、256 output、temperature 0、seed 123，Normal／AboveNormal 交錯各三次，中位數 30.5 → 37.0 tok/s（+21.3%）。PCIe 比例 0.40／0.55／0.75／0.90 也各跑三次，0.40 最快，因此保留原值。

另在 D 槽新增初始 64 GiB、最大 96 GiB 分頁檔；C 槽保留原本 1,000／40,000 MiB，沒有重開 Windows。重載模型後 D 槽實際配置仍為 64 GiB，commit 餘裕從約 1–2 GiB 增至約 65 GiB。主卡快取從 1,780 槽增至 2,018 槽（3.61 → 4.09 GiB），副卡仍是 2,499 槽；尚未達 auto 預估的 3,362 主卡槽位，CUDA 可用 VRAM 的低餘裕警告仍存在。分頁檔增加的是 commit 額度與磁碟占用，不是實體 RAM。

保留設定後完整預填、沒有重用 prompt，各生成 400 tokens：100,013 input 為預填 1,045.9／解碼 35.9 tok/s；200,014 input 為 1,031.6／31.9 tok/s。各測一次，不能把不同輪次的速度差全歸給某個設定；優先權的增益以交錯測試為準。測後 `/health` 為 `ok`，commit 最低仍有約 60.8 GiB。完整數據與硬體取樣：[調整測試](bench-results/2026-10-13-local-5060ti-3060ti-orca-context/tuning-after-pagefile/README.md)、[完整 100k／200k](bench-results/2026-10-13-local-5060ti-3060ti-orca-context/optimized/README.md)。

`build-dual.bat` 通過 CUDA sm_86／sm_120 編譯；`tools/test_windows_priority.py` 通過預設、停用、錯誤值、實際優先權與 Windows API 失敗測試，並確認 worker 分流前就套用。未驗證 HIP／SYCL、模型逐 token 相同或長時間穩定性。

### 後續 MTP／CPU／cache 校準（2026-10-14）

再測 MTP 門檻 0.3／0.5／0.7、pool workers 7／5／4／2、host 核心 first／last 與兩組 adaptive cache 參數，沒有保留新設定。`last` 在短提示詞有增益，但回到正常 `expert-cache auto`、實際同為 1780 槽時，100k／200k 解碼只有 31.6／33.6 tok/s；還原 `first` 後為 36.8／34.4，沒有重現短測加速。背景負載有波動，這只能說本輪證據不足以採用。

最後原設定完整預填、各生成 400 tokens、prompt 重用 0：100,013 input 為預填 1053.6／解碼 36.8 tok/s；200,013 input 為 1046.0／34.4 tok/s。各一次、temperature 0、seed 123，是原配置重測，不能算本輪的新增益。此時主卡為 1780 槽、副卡 2499 槽，啟動完成有 572 MiB CUDA0 VRAM 餘裕，commit 最低 61.2 GiB，服務與兩個 AboveNormal 行程核對正常。[完整校準與還原紀錄](bench-results/2026-10-14-local-5060ti-3060ti-orca-tuning/README.md)。

### CPU／RAM 分離實測（2026-10-14）

後續 CPU／RAM 分離實測（2026-10-14）：直接連結既有 CPU kernels，讓四個相同 orca experts 反覆留在 8.70 MB CPU 快取，或從 557 MB 工作集讀 RAM；輸出逐位元相同。同一程序內快速配對後，移除大部分 RAM 讀取只省約 21–27% 的 pool 時間，gate/up 仍是最大階段，顯示 CPU 側處理為主、RAM 供料次之。GPU DMA 占用供料時，RAM 組又比快取組受影響更多，因此記憶體競爭也確實存在。這是 CPU expert 路徑的判定，不能當成整段 decode 的純算術百分比。[完整對照、原始數據與還原紀錄](bench-results/2026-10-14-local-5700x-cpu-ram/README.md)。

## 併入上游 0.1.44.1（2026-10-17）

上游 315 個 commit：0.1.44（Qwen3.6、NVFP4、Mac、Intel、Unsloth 新尺寸、pin by need 等）與 0.1.44.1（舊 CPU 的修正）。合併時：

- 上游的「pin by need」（`STRATA_PIN_BY_NEED=1`，預設關）會把 arena 改成按頁對齊的排列。雙卡的共用 section 只有一種排列（工作行程照原本的排列讀），所以有 `share` 時不走 pin by need，和上游對 shared arena file 的處理一樣。
- worker 列（kind -3）在上游新加的 PCIe 至少一筆（`STRATA_PCIE_MIN1`）與尾端跳過（-2）邏輯裡都會略過。
- `/health` 保留「引擎停了回 503」，也加上上游的 `image_generation`；`images` 改用上游的 `_vision_down()`（elastic 編碼器在兩張圖之間停著是正常的）。

同一段時間交錯跑（`bench/expert_gpu_smoke.py`，Qwen IQ3_XXS、8K context、200 token greedy）：

| | 0.1.43 合併版 | 0.1.44.1 合併版 |
| --- | --- | --- |
| 單卡（tok/s） | 30.4 | 33.4 |
| 雙卡（tok/s） | 54.2、48.6、48.7、34.9 | 49.7、50.9、52.2、46.8、36.7 |

- 9 次的輸出 200/200 token 全部一樣（新舊、單雙卡都一樣）。
- 雙卡差異在這台機器的噪音內（±15%；最後一組兩邊同時掉到 35 左右，是背景負載）：沒變快，也沒變慢。單卡只量了一組。
- 經 `serve/server.py`（orca IQ3_XXS 雙卡、200K、看圖開）：中文 121 token 40.7 tok/s、程式碼 400 token 34.2 tok/s，看圖答對，Anthropic 端點有回應。

## 併入上游 0.2.11（2026-11-06）

從 0.2.6 合併到 0.2.11（引擎 0.1.57），一般 merge，10 個檔案有衝突，雙卡 worker、`recoverable` 的 kernel 參數、`configs/` 路徑和 `NO_WINDOW` 都留著。要注意的地方：

- 上游新增「看圖模組要用時才啟動」，條件是看圖模組和模型在同一張卡，還把主卡保留量從 700 提到 2048 MiB。這個 fork 的看圖模組放在第二張卡，條件卻成立了：主卡 cache 從約 3300 掉到 2341 格，prompt 區塊從 8192 變 4096，讀 64K prompt 從約 1360 掉到約 1005 tok/s，第二張卡也沒有空間給看圖模組。現在 `vision.gpu_uuid` 或 `--expert-gpu` 存在時就不走這條路（`serve/server.py` 的 `vision_on_demand_by_default`），看圖模組照舊跟著模型一起啟動。
- 上游的 `--lookup-max-t` 預設變 12，引擎拆分後只看到一張卡，所以這裡也會打開。超過 8 個 token 的視窗會拆成兩組，每組最多 8 列，符合 worker 的 `kMaxTok`。
- `--pcie-frac 0.40` 和 `--prefill 8192` 是設定檔明寫的，所以上游新的 PCIe 比例自動調整和 32768 區塊上限都不會影響這份設定。

同一台機器，經 `serve/server.py`，SC117 IQ3_XXS，204800 context，看圖開，greedy，舊新交錯，每次都重開 server。第一輪舊版是冷啟動（23 tok/s），已排除：

| 雙卡（tok/s，中位數） | 0.2.6 合併版 | 0.2.11 合併版 |
| --- | ---: | ---: |
| 程式碼，最多 1200 token，6 次 | 47.9 | 47.8 |
| 故事，最多 1200 token，6 次 | 42.9 | 44.5 |
| 64K prompt 之後解碼，最多 500 token，6 次 | 39.9 | 43.1 |
| 短題混合（程式碼、故事、中文），最多 400 token | 43.0（18 次） | 43.5（24 次） |
| 讀 64K prompt，3 次 | 1327 | 1374 |
| 讀 128K prompt，2 次 | 1302 | 1336 |
| 128K prompt 之後解碼，最多 300 token，2 次 | 42.7 | 43.2 |

每次之間差到約 ±10%，所以解碼只能說沒變慢，不算變快。單卡只是對照：短題混合 12 次 42.8 → 41.9，差距在雜訊內；固定 prompt 那組只有一對，又遇到背景負載，不採用。

看圖（紅藍各半的圖，3.5 秒答對）、Anthropic 端點、工具呼叫實跑正常。沒有驗證 HIP、SYCL、Metal 的編譯，也沒有長時間穩定性測試。

## 讓主卡別塞太滿（2026-11-07）

這台機器的設定檔（`configs/`，不進 git）改成 `--kv-grow` 加 `--vram-reserve-mib 1036`。對話記憶改成用多少佔多少，主卡空出的空間一部分給 cache，一部分留白。

Ryzen 7 5700X、96 GB RAM、RTX 5060 Ti 16 GB + RTX 3060 Ti 8 GB，引擎 0.1.57，經 `serve/server.py`，SC117 IQ3_XXS，204800 context，看圖開，greedy，每次都重開 server。沒開遊戲，兩批共 7 輪：一批 3 輪是基準先跑，一批 4 輪順序交錯。每個請求每輪各跑 1 次，表內是這 7 次的中位數：

| 雙卡（tok/s） | 舊設定 | 新設定 | 舊設定最低 | 新設定最低 |
| --- | ---: | ---: | ---: | ---: |
| 程式碼，最多 800 token | 36.2 | 45.7 | 33.3 | 36.7 |
| 故事，最多 800 token | 42.2 | 43.9 | 24.2 | 40.0 |
| 中文，最多 800 token | 39.9 | 47.9 | 19.0 | 35.0 |
| 77K prompt 之後解碼，最多 300 token | 32.1 | 39.3 | 11.8 | 17.8 |
| 讀 77K prompt | 1081 | 1407 | 341 | 1259 |
| 150K prompt 之後解碼，最多 300 token | 36.5 | 43.9 | 19.1 | 21.3 |
| 讀 150K prompt | 1086 | 1424 | 307 | 1104 |

190K prompt 只在交錯那批測了 4 輪：解碼 31.0 → 42.8，讀取 1102 → 1314。

主要的好處是壞的時候沒那麼壞，不是上限變高：兩邊最好的一輪差不多，交錯那批裡也有一對是舊設定贏。實際提升別照表上的百分比算。更早一批只開 `--kv-grow`、保留量維持 700 時，短問題只快約 4%，還在波動範圍內。

cache 從約 3300 格變約 4500 格，開好後空著的 VRAM 從 12–263 MiB 變 506–879 MiB。對話記憶長到 196608 格（2.54 GiB）時，cache 會讓出約 310 格，190K 的請求都跑完了。答案比對只看開頭相同的長度，差異沒有超過舊設定自己跑兩次的差異，沒有比內容好壞。

同一批裡沒採用的：

- `--prefill 16384`：`serve` 會自動加 `--kv-resident 4096`。短問題較快，但 150K 解碼三輪都只有 32–35 tok/s（同批舊設定 36–55），還出現 `OVERFLOW`。
- DFlash2（`--spec 6 --draft-conf 0.7`）：較快但不穩，最安靜的一輪跟舊設定打平，要多裝一個預測模型；加上 `--prefill 16384` 或 `--kv-grow` 且保留量 700 時，VRAM 只剩 25–75 MiB，也比較慢，但那兩組有開遊戲，不能當定論。
- `--spec-min-p` 0.3、0.7，`STRATA_ROUTE_TAIL_SKIP=6`：沒變快。

開著遊戲時，舊設定最低掉到 11.7 tok/s，那幾批不算數。沒有在這份設定上重測單卡，也沒有長時間穩定性測試，HIP、SYCL、Metal 不受影響，也沒有驗證。

## Qwen4-35B-A3B Balanced 用兩張卡（strata-q4-lite，2026-12-06）

Balanced 的專家有 18.2 GiB，5060 Ti 只放得下一半，剩下 7.6 GiB 放在系統記憶體，經 PCIe 讀，單卡解碼只有約 10 tok/s。3060 Ti 有 8 GB，剛好能接住大部分放不下的專家。

**做法**（`engine/src/q4lite/q4_peer.{hpp,cu}`，旗標 `--expert-gpu 1`）：

- 開機時，把主卡放不下的專家裡最常用的那一批（約 3,900 個、6.8 GiB）搬到 3060 Ti，主卡上這些專家的位址設成空的，主卡就跳過它們。
- 每一層算專家時，兩張卡同時算自己那份，3060 Ti 的結果加回主卡。兩張卡不能直接互傳（Windows、GeForce 沒有 P2P），所以資料走一塊兩張卡都看得到的系統記憶體。
- 解碼和投機驗證（一次 16 個 token 以內）用「門鈴」：主卡寫好資料後改一個旗標，3060 Ti 的 kernel 一直看那個旗標，看到就開工；兩張卡各自用 CUDA Graph。一開始用 `cudaStreamWaitEvent` 跨卡等待，WDDM 下每層來回要多等約 16 ms，改成門鈴後才變快。
- 讀 prompt（一次超過 16 個 token）照舊用 event 等待，量大，等待時間相對小。
- 3060 Ti 不能用時，印一行警告，照常用單卡跑。

**設定**：`configs/strata-qwen4-35b-a3b-balanced-abliterated.json` 加 `"expert_gpu": "<3060 Ti UUID>"` 和 `--expert-gpu 1`。`server.py` 會把 `CUDA_VISIBLE_DEVICES` 設成「主卡,專家卡」，所以 1 號就是 3060 Ti。引擎要編 `86;120` 兩種架構（`build-q4lite.bat`）。

**短 prompt 實測**（5060 Ti＋3060 Ti、int8 KV、上下文上限 204,800、PLE 表放系統記憶體；中／英／程式三題，各生 128 個 token）：

| | 單卡 | 雙卡 |
|---|---|---|
| 4K 讀 prompt | 15.8 秒（熱）／39.6 秒（冷） | 2.6 秒 |
| 一般解碼 | 10.1 tok/s | 74.6–80.5 tok/s |
| DFlash2 投機解碼 | 9.9 tok/s | 94.1 tok/s（三題輸出都和不投機相同） |

雙卡一步解碼 12.4 ms；一次驗證 N 個 token：N=2 15.9、3 19.3、4 21.5、6 24.8、8 29.7 ms。

**DFlash2 設定掃描**（同上三題）：內建的動態視窗（`STRATA_DF2_TBASE=12.0`、`TSTEP=2.6`、`CAL=0.90`，視窗從 2/3/4/6/8 挑）最快，94.1 tok/s（×1.26）。調高門檻的三組 87.8–91.7；固定視窗 4 是 90.4、6 是 88.3、8 是 73.0（比不投機還慢）。所以 Compact 和 Balanced 都用預設值，不另外設。

**長上下文實測**（12/06 晚上重測，最新引擎；5060 Ti 上桌面程式先占了 1.3 GB。讀 prompt 後生 256 個 token，貪婪解碼；prompt 是 65,536／131,072／200,000 個 token）：

| 量化 | 長度 | 讀 prompt | 一般解碼 | DFlash2 | 每輪猜中 | 與不投機相同？ |
|---|---|---|---|---|---|---|
| Compact（單卡） | 64K | 1,928 tok/s | 83.5 | 97.5（×1.17） | 2.12 | 相同 |
| Compact（單卡） | 128K | 1,806 tok/s | 74.4 | 78.9（×1.06） | 2.13 | 不同 |
| Compact（單卡） | 200K | 1,630 tok/s | 59.1 | 57.4（×0.97） | 1.82 | 相同 |
| Balanced（雙卡） | 64K | 1,472 tok/s | 66.9 | 72.7（×1.09） | 2.30 | 不同 |
| Balanced（雙卡） | 128K | 1,367 tok/s | 59.7 | 63.3（×1.06） | 1.74 | 不同 |
| Balanced（雙卡） | 200K | 1,232 tok/s | 51.5 | 55.2（×1.07） | 2.11 | 不同 |

**200K 加看圖放顯示卡**（Compact、5060 Ti、`--vision-device gpu`，2026-12-07 這版引擎，199,500 token 的文件摘要，生 256 個）：
看圖預留 1,137 MiB 之後，專家還是 10,240 個全在顯示卡上（8.00 GiB），沒有一個被擠到系統記憶體。讀 prompt 121 秒（1,645 tok/s），
一般解碼 70.5、DFlash2 85.6 tok/s（×1.21，每輪 2.18 個字），輸出相同；整張卡最高用到 15,802 / 16,311 MiB（含桌面程式約 2 GB）。
上表的 200K 是另一份 prompt，數字不能直接比。

同一份 128K 在同一個下午連跑兩次，DFlash2 一次 69.7、一次 78.8，長文的數字會差到 10%。「不同」是投機驗證（一次算幾個 token）和一般解碼（一次算一個）的浮點誤差累積出來的，舊版在同樣位置就分岔，不是這次才有。

**Balanced 長文變快的原因**（`STRATA_Q4_PEER_HOST`，預設 1）：上下文變長時，主卡要讓出空間給對話記錄，被擠出來的專家（約 4,800 個、8.2 GiB）放在系統記憶體。以前由主卡隔著 PCIe 去讀，現在改由 3060 Ti 用自己那條 PCIe 去讀、自己算，兩條線同時在跑。128K 一般解碼 49.2 → 61.3、DFlash2 35.3 → 62.6 tok/s；200K 從 38.4／30.0 變成 51.5／55.2。設成 0 是舊做法；設成 2（兩張卡各讀一半）實測比 0 還慢。

**DFlash2 這次的改動**（Compact 短 prompt：三篇文章＋一段程式，各生 256 個 token）：

| 改動 | 結果 |
|---|---|
| 驗證時，一般矩陣一次讀幾列、同時算幾個 token（`k_s8_nt`，`STRATA_Q4_WIN_NT=0` 可關） | 驗證 4 個 token 少約 1.2 ms，結果逐位元相同 |
| 草稿模型照設定檔用 causal 注意力（`is_causal: true`；`STRATA_DF2_CAUSAL=0` 改回雙向） | 每輪猜中 2.89 → 2.95 |
| 實測成本只在比預估高 1.6 倍以上時才拿來挑視窗（`STRATA_DF2_MEASURE_MIN`） | Compact 不再被雜訊拖慢，Balanced 長文照樣受益 |
| 合計 | 四題平均 114.6 → 125.7 tok/s（一般解碼 81.5）；程式那題 130 → 152 |
| 草稿模型的 context 和下一段草稿合成一個 CUDA Graph；貪婪解碼時直接排在驗證後面，GPU 自己讀 keep 和下一個 token，一輪只等 CPU 一次（`STRATA_DF2_CHAIN=0` 可關） | 上限 32K：116–120 → 123 tok/s；上限 204,800 和 Balanced 在雜訊內 |
| 窗口不划算時改走一般解碼 16 步（context 照樣餵給草稿模型），再試一次草稿（`STRATA_DF2_PLAIN=0` 可關）；只在實測成本已啟用時才會發生 | Compact 200K：DFlash2 由一般解碼的 ×0.97 → ×1.01 |

Balanced 同樣四題：一般解碼 66.0、DFlash2 94.8 tok/s。

試過沒用、已拿掉：同一個專家的幾個 token 一起算（重複的專家太少，反而慢 3–7%）；專家的輸入改成 int8（驗證快 1 ms，但結果改變、猜中率下降，總速度打平）；開「思考」模式（每輪猜中 3.81 → 2.97）；把信心校正從 0.90 調到 0.80（變慢）。

**為什麼猜中率比官方低**：官方說明在 GSM8K 每輪猜中 5.8、HumanEval 4.9、MT-Bench 3.0。我們程式題 3.9、文章 2.3–2.5。去拒答不是主因：SC117 只改了 L8–L33 的 52 個 dense 矩陣和 6,656 個專家的 `down_proj`，其餘和官方一樣；別人把同一個草稿模型用在去拒答版上，也說猜中率不掉（[davetha 的模型卡](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2)）。比較可能的原因有兩個：一是 Compact 大量用 1.5 和 2 位元，官方是 NVFP4，量化越重，大模型越容易選到和草稿不同的字；二是題目不同，官方的高分來自數學和程式題，文章類的 MT-Bench 官方也只有 3.0。Hugging Face 上沒有為 SC117 另外訓練的草稿模型，Qwen4-35B-A3B 也沒有 DSpark 草稿模型。

**每輪還剩的時間**：一輪約 25 ms。合併成一個 graph 之前，GPU 每輪空等約 5.5 ms（nsys，Compact 程式題）；餵 context 的 27 個小 kernel 和一次 CPU 等待已經拿掉。剩下的是 Windows（WDDM）送出 CUDA Graph 的延遲，以及每輪一次讀回結果；窗口要多大要看草稿的信心值，所以這一次等待省不掉。

注意：同一台機器上，桌面程式（NVIDIA Broadcast、瀏覽器等）占用 5060 Ti 約 1.3 GB 時，Compact 放不下 1.44 GB 的 packed S8 副本，改走 file-form kernel，一般解碼從 81 降到 75–78 tok/s。這是環境，不是引擎改動造成的。

**實際聊天（溫度大於 0）**：經 `server.py`，同一題程式碼，溫度 0 是 128–140 tok/s，溫度 0.7 是 118–120 tok/s。取樣時每輪要把整份機率（8 × 248,320 個數）傳回 CPU 處理，所以比較慢。
這份機率改放進一塊固定的主機記憶體（pinned）、每輪重用之後，同一題重測（Compact、5060 Ti、2026-12-07，
各 3 次）：溫度 0 是 155–177 tok/s，溫度 0.7 是 144–171 tok/s（回答長短不同，44–74 字）。兩次測試的背景負載不同，
這個差距不全是改動帶來的，但取樣沒有變慢。

**看圖**：經 `server.py` 送一張「左紅圓、右藍方」的圖，Compact 和 Balanced 都答對（「a red circle on the left and a blue square on the right」）。

**單卡放不下全部專家時，讓 CPU 幫忙算一部分（`--cpu-experts`、`--cpu-share`）**：預設關閉（`off`），只在單卡、走 elastic tier、沒有第二張卡也沒有開 SSD tier、且有專家留在系統記憶體時作用。打開後（例如 `--cpu-experts auto` 或 `--cpu-experts 6`），CPU 工作執行緒會用 AVX2＋FMA 算完自己分到的 RAM 層專家（8 種壓縮格式 `S1.5`～`S8_K`、`E8P` 與標準版逐位元一致，由 `q4_moe_cpu_fast_test` 驗證），同時顯卡照常算顯卡上與剩下的專家，兩邊平行進行；讀長 prompt（超過 16 個 token）照舊全交給顯卡。`--cpu-share` 預設 `auto`（開機時花不到 1 ms 試算 RAM 層主要格式來估算分工比例，也可以直接填 `0.25`、`0.5` 或用 `STRATA_Q4_CPU_SHARE` 覆蓋）。

實測（2026-12-07，Ryzen 7 5700X、RTX 3060 Ti 單卡 `--vram-budget 1` 讓約九成 Compact 專家留在 7.0 GiB 系統記憶體，int8 KV、上限 4K、3 題短 prompt 各生 64 個 token，貪婪解碼；背景有另一支面板 server 在跑，數字會隨背景負載浮動）：

| 設定 | 3 題解碼（tok/s） | CPU 每層耗時 | 備註 |
|---|---|---|---|
| 關（預設） | 23.9 / 24.5 / 25.5 | — | 全部 RAM 專家由 GPU 經 PCIe 讀 |
| `--cpu-experts 6 --cpu-share 0.25` | 26.4 / 27.1 / 28.2 | 206 µs | 穩快約 10% |
| `--cpu-experts 6 --cpu-share 0.50` | 29.1 / 28.3 / 16.7* | 377 µs | 最高快約 16–21%（`*` 遇背景負載） |
| `--cpu-experts 8 --cpu-share 0.50` | 29.9 / 27.5 / 21.5* | 346 µs | 最高 29.9 tok/s |
| `--cpu-experts auto`＋DFlash2（`share 0.36`） | 一般 28.2 / 27.4 / 25.3；DF2 29.3 / 17.7 / 30.1 | 374 µs | 3/3 題輸出相同；對照關掉時一般 24.6 / 25.4 / 11.5*、DF2 26.2 / 15.7 / 10.2* |

單題生 128 個 token 比對輸出，開與不開前 128/128 個字完全相同（另一兩題因 GPU 與 CPU 結果加總順序不同，分別在第 55 與 66 字分岔，與雙卡模式同原因）。單執行緒單專家計算速度（`q4_moe_cpu_fast_test`，5700X）：code 1（S1.5）458 µs（1.56 GB/s）、code 2 214 µs（4.01 GB/s）、code 3 298 µs（4.21 GB/s）、code 4 223 µs（7.38 GB/s）、code 5 298 µs（6.84 GB/s）、code 6 313 µs（7.78 GB/s）、code 7（E8P）380 µs（2.26 GB/s）、code 8 241 µs（13.35 GB/s）。

### 上游改用主引擎後，這台為什麼還留 q4-lite（2026-12-22，上游 0.2.37）

上游 0.2.34 起停用 `strata-q4-lite`，Qwen4 的 `.strata` 模型先轉檔，再由主引擎 `strata`（`-DSTRATA_GEOMETRY=q4_lite`，0.1.89）執行。同一台機器（5060 Ti 16 GB＋3060 Ti 8 GB、5700X）、
Balanced-abliterated、200K、int8、關思考、溫度 0、3 題各 256 token；每組跑 2 輪取平均：

| 設定 | 程式碼 | 中文 | 故事 | 平均 tok/s | 讀約 5 萬 token |
|---|---|---|---|---|---|
| q4-lite 0.1.83 雙卡＋`--df2` | 115.3 | 86.0 | 69.3 | **87.0**（另一次 64.0） | 1354 tok/s |
| q4-lite 0.1.83 雙卡，不開草稿 | 64.1 | 65.0 | 63.3 | 63.7 | 沒測 |
| 主引擎單卡＋MTP | 57.7 | 41.4 | 14.4 | 33.5（另一次 32.6） | **2703 tok/s** |
| 主引擎單卡，不開草稿 | 54.9 | 35.6 | 15.1 | 32.7 | 沒測 |
| 主引擎兩卡分層（`--layer-split`）＋MTP | 33.8 | 30.9 | 25.8 | 29.6 | 沒測 |

表中三題是各輪最高值，平均是全部輪次。主引擎對這個模型沒有能用的「第二張卡放專家」：`--expert-gpu` 自己關掉（`it needs the expert pool and the arena`），`--peer-device` 啟動時停在
`native_expert_grouped: gate/up type 150`。所以設定檔的 `exe` 直接寫 q4-lite 檔案路徑時，`terminal/serve/q4lite_local.py` 會照舊啟動它；`component:` 寫法仍照上游搬到主引擎。

### 讀 prompt 時別讓兩張卡輪流等（2026-12-23，q4-lite 0.1.92）

nsys 錄 2 萬 token 的 prompt（每批 512 token、338 ms）：主卡忙 259 ms、**空等 79 ms**；3060 Ti 只忙 116 ms。
每層都是「主卡送出 → 副卡收 → 算 → 送回 → 主卡加上」一件做完才做下一件，光搬運就約 1.2 ms。現在（`q4_peer.cu`）：

- 專家的輸入一算好就分 4 段送出，和主卡「選專家」同時進行，邊送邊收（`send_input`）。
- 副卡把結果直接寫進共用記憶體，分兩半；主卡收到一半就先加一半。

經伺服器、面板設定（Balanced-abliterated、200K、int8、`--df2`），四組交錯各 3 輪：

| | 讀 22K（tok/s） | 讀 68K | 寫字（程式碼／中文／故事，第 2 次） |
|---|---|---|---|
| 0.1.89（舊） | 1619 | 1565 | 133／101／86 |
| 0.1.92 原樣 | 1621 | 沒測 | 133／101／86 |
| **0.1.92＋重疊搬運（採用）** | **1807（+11.6%）** | **1745（+11.5%）** | 140／100／84 |
| 同上＋`--chunk 1024` | 1887 | 沒測 | 137／81／86 |

- 不影響品質：副卡專家數調成一樣（`STRATA_Q4_PEER_RESERVE_MIB=100`）時，直接跑引擎的 128 個 token 相同；經伺服器跑 2 次，1 次三題全同、1 次不同（雙卡本來就不保證每次一樣）。
  平常會多放 2 個專家到副卡，所以用字可能不同，寫字速度的小差距來自這裡；每輪驗證耗時不變（24.2 對 24.1 ms）。
- 沒採用 `--chunk 1024`：22K 再快約 4%，但 65K 沒變快（1713 對 1737），讀完長文後不開草稿的寫字慢約 3–12%（主卡少放 129 個專家）。`--chunk 2048` 寫字更慢。
- 試過沒用、已撤掉：把 RAM 裡的專家先搬進副卡再算（慢 3–6%）；多留主卡顯存（保留 1536 → 2560 → 3584 MiB，讀 prompt 約 1535 → 1243 → 1047）。
- 還剩多少：512 一批、主卡完全不等時約 1,980 tok/s（同一次錄製推算），再往上要減少主卡自己的計算。

### 0.2.30 新開關實測（2026-12-14，q4-lite 0.1.79）

測的是面板設定：Balanced-abliterated、5060 Ti＋3060 Ti、int8 KV、上下文上限 204,800、`--df2`、保留量 1,536 MiB。
短題是 3 題各生 256 個 token，貪婪解碼，3–5 輪交替跑，取中位數。同一組設定重跑，速度會差 ±10%。

| 設定 | DFlash2（tok/s） | 品質 | 結果 |
|---|---|---|---|
| 原設定（`STRATA_Q4_D_HC=0`） | 88–98 | — | 對照 |
| `STRATA_Q4_ARCH_EXACT=1` | 一般解碼 10/10 輪較快（約 +6%），DFlash2 約 +2–4% | 不變 | **採用** |
| `STRATA_Q4_ARCH=1`（快速模式） | 77 | 會變 | 較慢 |
| `ARCH=1`＋`ARCH_EXACT=1` | 74 | 不變 | 較慢（動態草稿長度讓 df2 變慢） |
| 上游 `--dflash2 --spec 6 --draft-conf 0.35` | 61 | — | 較慢 |
| MTP 舊版（12/04）`--spec 2`／新版（12/07 PTQ） | 64／55 | — | 每輪都只猜中 1.7 個字 |
| `MONOMOE`、`GDN_FUSE_IN`、`PACK_S8`、`NV_Q4`、`D_HC` 開 | 92–100 | — | 都在雜訊內 |
| 32K：`--kv k8v4`／`--qsa-lsa` | 88／73（原設定 87） | 會變 | 沒變快 |

只開 `ARCH_EXACT` 時，開的是第二層裡不改結果的四項：MoE 統一 prefill、暫存區共用、PLE 批次，以及關掉 BF16 HC。
暫存區共用讓主卡多放約 190 個專家（5,404 → 5,595）。經 `server.py`、溫度 0.7，5 題×3 輪：63.9 → 67.7 tok/s。30 個回答都正常。

128K 交替各 3 輪：一般解碼 59.7 → 61.6、DFlash2 63.0 → 63.5 tok/s（開了反而比較穩），讀 prompt 約 1,430 → 1,355 tok/s（慢約 5%）。

**現在的長上下文速度**（開 `ARCH_EXACT`，生 256 個 token，取最好的一輪）：

| 長度 | 讀 prompt | 一般解碼 | DFlash2 |
|---|---|---|---|
| 64K（65,025） | 1,352 tok/s | 58.7 | 74.6 |
| 128K（130,025） | 1,357 tok/s | 61.7 | 63.9 |
| 200K（203,525） | 1,144 tok/s | 55.2 | 56.7 |

64K 和 200K 各只跑 2 輪，其中有一輪受另一個程式干擾，所以數字只能參考。prompt 和 12/06 那張表不同，不能直接比。

## Muse-Glimmer 1.5 30B 用兩張卡，以及看圖修正（2026-12-24，引擎 0.1.93）

模型：Kujirachan 的 GSQ-RCO CHiPS Abliterated IQ3_XXS＋DFlash-2 草稿（Q4_K）＋BF16 看圖檔。設定檔 `configs/strata-muse-glimmer-chips-iq3_xxs.json`：
200K、Q8 KV、`--gpus 2 --split-layer 32 --draft-k 7 --vision-mode gpu`（看圖放 3060 Ti）。以下直接跑引擎、溫度 0：

| | 上游預設（單卡） | 雙卡（採用） |
|---|---|---|
| 寫字，六種題目合計（tok/s；雙卡這格是切 30 層時量的） | 46.0 | 65.6–67.9 |
| 讀 24K（tok/s） | 487–524（12K） | 934 → 1446（兩張卡同時讀） |
| 讀 192K | 沒測 | 1111（改之前 623） |
| 192K 時寫故事／程式 | 沒測 | 25.9／71.2 |

- 新增：每張卡各一個 CUDA Graph（`GLIMMER_SPLIT_GRAPHS`，每輪省約 3 ms）；讀 prompt 時進度回報慢一批，主卡先讀下一批、副卡收尾上一批；`GLIMMER_REPACK_RESERVE_MIB`／`_MIB1` 設快速排列要留多少顯存；`GLIMMER_VISION_DEVICE` 選看圖用哪張卡。前兩項開關前後輸出相同。
- 切法：30 層讀 1297、32 層 1446、34 層 1589 tok/s，寫字差不多；34 層主卡只剩 0.8 GB，所以選 32。192K 加看圖時最少剩 1.3 GB／0.9 GB。
- 理論極限：每寫一次要讀完約 12.1 GB 權重，448 GB/s 下最少 27 ms（不開草稿 37 tok/s，實測 28.6）。開草稿最少約 31 ms 一輪，實測約 57 ms。卡在 GPU 解壓低位元權重的計算，不是頻寬。寫字時兩張卡輪流做（忙 60–64%／35–37%）；要同時做得把每層拆兩半（tensor parallel），沒做。
- Tensor parallel 值不值得（2026-12-25 用獨立小程式量，門鈴＋對映記憶體，104 次交換、一次 8 個 token × 6656，每輪核對答案都對）：每輪交換多花 5–9 ms（16 位元）或 7–10 ms（32 位元）。Muse 現在一輪約 60 ms：猜字 8.0、本體 51.2、其他 0.9（`GLIMMER_PROFILE=1`，只有 15 輪）。3060 Ti 顯存只夠分約四成，所以推算最好 45–50 ms，寫字約快 20–33%。讀 prompt 會失去現在的兩卡接力，2.3 萬 token 還要多搬約 32 GB（16 位元），推算慢 15% 以上。推算都沒有實測，暫不做。
- 試過沒用：草稿放副卡、強制重排 IQ3、Q8 草稿、`--prefill-chunk 1024`、一次猜 15 個字（57.6 tok/s）、3060 Ti 用 int8 讀（`GLIMMER_SM86_INT8_PREFILL`）。

**看圖**（約 13K 的對話）：

| | 修之前 | 修之後 |
|---|---|---|
| Muse 第一張圖／追問 | 127.8 s／28–33 s | 4–6 s／0.3–0.8 s |
| Qwen4 第一張圖／追問（經伺服器） | 40 s／46–47 s | 6–8 s／0.2–0.3 s |

- Muse：合併上游 PR #11011（有圖也能接著讀）、#11063；看圖改用 BF16 檔放 GPU。另把每次 prompt 結尾的滑動視窗 KV 留一份在 RAM（`PromptSnapshot`）：回答很長、思考被拿掉、或重新產生時不必整篇重讀。拿回來的內容和沒動過時寫出的 600 個 token 相同。
- Qwen4（`strata-q4-lite`）：讀過的圖留在 RAM（512 MiB）；位置表和圖都相同就接著上次讀；有圖也能用 `--df2`。看圖改放主卡。不替看圖留顯存（各 3 輪交錯：留 1137 MiB 時程式慢約 22%、故事慢約 7%，只讓下一張圖快約 2 秒），用完就還。
- Qwen4 重新產生、改前文、切換對話：見下一段「Qwen4 記住讀過的對話」。

**三個模型實際卡在哪裡**（經 `server.py`，讀約 23K、寫 900 字，取樣整段）：

| | 主卡忙 | 副卡忙 | 卡在哪 | 還有多少 |
|---|---|---|---|---|
| Qwen4 | 95–98% | 75–82% | 主卡計算 | 小。讀 prompt 約為推算上限的九成 |
| Qwen3.8 | 98–99% | 37–45% | GPU 和 CPU 輪流：故事一輪 42.8 ms ＝ 等 GPU 21.0＋CPU 算專家 14.6＋草稿 3.9；程式一輪 60.7 ms ＝ 22.7＋29.0＋5.2 | 專家放不進顯存才輪到 CPU；CPU 那段全免，故事最多快約 50%，要更多顯存 |
| Muse | 60–64% | 35–37% | GPU 解壓計算，兩張卡輪流 | 讀已同時；寫要拆層才行 |

三個的 PCIe 和 CPU 都不是主要瓶頸（Qwen3.8 的 CPU 除外）。

## 為什麼接在 pool hook

每一層的 CPU 交接流程本來就長這樣：GPU0 用 doorbell 把 `x` 和 miss 清單寫進 mapped pinned 記憶體，host 執行緒呼叫 `pool(...)` 算完 miss，把結果寫進 `y_miss`，最後設定 `flag`，GPU0 才接著往下跑（`src/core/session.cpp:915`、`:678`；`src/core/verify.cpp` 的 verify window 也是同一種形狀，走 `drive_pool_multi`）。

所以「GPU0 等 host 回答」這個依賴**本來就存在**。第二張卡只是在 `pool` 裡面接走一部分原本由 CPU 做的 miss：

```
pool(x, ids, weights) 裡面：
  1. 把 miss 分成：GPU1 有的 / 都沒有的
  2. GPU1：launch 一個 kernel，直接讀 host 上的 x（zero-copy），把 expert rows 寫進 y_miss（本來就是 portable mapped）
  3. CPU workers 同時算剩下的
  4. 等 GPU1 的 event，然後才 return（之後照舊設定 flag）
```

GPU0 的 graph、token graph、verify graph 完全不用改；GPU0 這邊感覺到的，就只是 CPU 那段變短了。

## 實測：3060 Ti 跑一趟來回多久

用一個小 CUDA 程式量（每種 2,000 次，host 端用 `cudaEventQuery` poll，跟引擎的 doorbell 做法一樣）：

| 3060 Ti | 中位數 | p90 | p99 |
| --- | ---: | ---: | ---: |
| zero-copy kernel，T=1（讀 10 KB、寫 30 KB） | 14.7 µs | 18.9 µs | 29.8 µs |
| zero-copy kernel，T=4（讀 40 KB、寫 120 KB） | 24.9 µs | 32.1 µs | 45.7 µs |
| H2D + kernel + D2H，T=1 | 70.3 µs | 77.3 µs | 128 µs |
| H2D + kernel + D2H，T=4 | 77.6 µs | 99.8 µs | 177 µs |

對照組：Q2_0 4K 時，一個 verify window 裡 CPU 每層大約要花 190 µs（論文表 5：CPU 露出 9.2 ms ÷ 48 層）。GPU1 分走一半的 miss 以後，CPU 還剩約 95 µs；GPU1 自己「約 25 µs 來回 ＋ 幾個 expert 的 GEMV（1.38 MB ÷ 448 GB/s ≈ 3 µs/個）」可以完全塞在 CPU 那段時間裡面。（後來實作證明這個小測試太樂觀：真正的 expert kernel 用 zero-copy 讀查表時，每層會變成上萬個 PCIe 小交易，見上面「實作結果」第 3 點。最後改成一次複製進、一次複製出，並交給專用執行緒。）

另外量到的：CUDA 的 device 0 是 3060 Ti（CUDA 把「較快」的排前面），跟 `setup.py:247` 的註解一致，所以一定要靠 UUID 指定卡的順序。

## 為什麼不選其他做法

| 做法 | 問題 |
| --- | --- |
| Layer split（部分層整段放到 3060 Ti） | 同一個 token 的 48 層一定是依序跑的，放在慢卡上的層會直接變成總時間的一部分。還得拆 session、KV、graph、checkpoint；而且 fused 路徑會把 FFN residual 延到下一層才寫入（`layer.cpp:1111`、`:1249`），切點要特別處理。工程量最大。 |
| Tensor / row split | 每層都要做好幾次 all-reduce，又沒有 P2P；llama.cpp 已經把 row 模式標成 deprecated。 |
| 把 MTP 搬到 3060 Ti（Codex 的建議） | 主卡大約只多出 1 GB 左右能放 expert，但要改 MTP 的每個入口（`generate.cpp` 裡 7 處以上）、RoPE、gr workspace，還有 head 共用的問題。花的力氣差不多，換回來的 VRAM 大概只有前面做法的 1/6。 |
| 3060 Ti 只當倉庫，權重搬回 GPU0 算 | 每輪要多傳零點幾 GB 的資料，比直接在 GPU1 上算慢一個數量級。 |

今天已經有的：vision encoder 放在第二張卡（`setup.py:972`、`serve/server.py:1289`）。這個保留，vision 和 expert 可以共用 3060 Ti。

## 要改的地方

### 引擎（C++/CUDA）

1. **選卡與旗標**：`generate.cpp` 新增 `--expert-gpu <ordinal>`、`--expert-gpu-reserve-mib <N>`。每一次呼叫 GPU1 的地方都要先 `cudaSetDevice`，再切回 GPU0（加一個小小的 device scope）。
2. **第二個 `ExpertCache`**：在 GPU1 上開，容量用 GPU1 的 `cudaMemGetInfo` 扣掉 reserve 來算；內容取 profile 排名在 GPU0 之後的那一批（`generate.cpp:1331-1405` 的 sizing 邏輯可以沿用）。`ExpertCache` 本身已經支援不同大小的 slot（`expert_cache.cpp:142`、`:180`），只是沒有記錄屬於哪張卡。
3. **Pool 分流**：`expert_pool_dispatch` 和 `expert_pool_dispatch_multi`（`include/strata/core/expert_source.hpp:229`、`:236`）先挑出 GPU1 有的 miss，丟給 GPU1 的 stream（kernel 直接讀寫 mapped host 記憶體），剩下的照舊交給 CPU workers，最後等 GPU1 的 event。
4. **Doorbell 記憶體要加 portable**：`layer.cpp:947` 的 `cudaHostAlloc(..., cudaHostAllocMapped)` 要加上 `cudaHostAllocPortable`，GPU1 才能 map 同一塊記憶體。`y_miss` 本來就是 portable（`session.cpp:497`）。
5. **只做一次的 static 狀態改成每張卡各一份**：`fused_gr.cu:318` 的 `static bool attr`、`qsa.cu:531`／`:659`，還有 GPU1 會用到的 expert kernel 裡的 `cudaFuncSetAttribute`。
6. **Cache 換槽**：`generate.cpp:2216`、`:3332` 的 adaptive swap 先只作用在 GPU0；GPU1 第一版用固定 profile 就好。
7. **Prefill 第一版不動**：prefill 把 expert 經 PCIe 串流到 GPU0（`prefill.cpp:629`），GPU1 不參與。

### Python

1. `setup.py:245` `gpu_info()`：spare 如果是 sm_80 以上而且有 6 GB 以上，就當成 `expert_gpu` 候選；在 Images 那個問題附近加一題「第二張卡用來多放 expert？」，預設 yes（`--yes` 也選 yes）。
2. `setup.py:962` config 新增 `expert_gpu`（UUID），並寫出引擎參數 `--expert-gpu 1 --expert-gpu-reserve-mib <512 或 1400>`（vision 也在這張卡上時用 1400）。
3. `serve/server.py:379` `child_env()`：`CUDA_VISIBLE_DEVICES=<主卡 UUID>,<expert_gpu UUID>`，主卡放前面，這樣 ordinal 0 就是 5060 Ti。Vision 行程維持只看一個 UUID。
4. 本機編譯（`setup.py:617`）：`strata` 本體也要編主卡加 spare 兩種架構（`86;120`）。現成引擎已經有 86/89/120，不用重編。
5. 面板：`serve/panel.py:440` 的角色標示加上「專家」（跟「看圖」同一張卡時顯示「看圖＋專家」）。

## 驗收

- 正確性：開 `--expert-gpu` 和不開，greedy 解碼輸出的 token 要一樣（或 logits 差在誤差範圍內）；sm_86 要跑過 expert kernel 的 parity 測試。
- 速度：同一個 prompt、context、sampling，比較單卡和雙卡的 tok/s、`ms_pool`（`session.cpp:921`）、兩張卡的 VRAM 用量。Q2_0 4K 至少要有可重複的淨增益；如果持平或變慢，就照實記錄，不能算完成。
- 失敗保護：GPU1 不存在或初始化失敗時，要自動退回單卡，並在 log 寫清楚原因。
