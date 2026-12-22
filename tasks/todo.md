# 上游 0.2.37 合併（引擎 0.1.89，12/22，分支 `merge/upstream-0.2.37`）

- [x] 924 個 commit、21 檔衝突全解。上游停用 `strata-q4-lite`、Qwen4 改走主引擎；本機實測 q4-lite 雙卡＋df2 87 tok/s、主引擎最好 33.5（讀 5 萬 token 則是 1354 對 2703），所以留 q4-lite。數字在 `docs/DUAL-GPU.md`。
- [x] 上游刪掉的 q4-lite 啟動碼放在 `terminal/serve/q4lite_local.py`（測試 `test_q4lite_local.py`）：`exe` 寫檔案路徑才生效，也不會被自動轉到主引擎；`component:` 寫法照上游。10 種設定的參數與環境變數和舊版逐字相同，文字與看圖實跑正常。
- [x] 其他取捨：`pool.cpp` 用上游「最後一個工作直接量化」＋fork 原生 Q2；prompt 比對留 fork 版（200K 全符合 2.63 對 4.62 ms）；Inkling 上游沒動。
- [x] `build-qwen4-main.bat` 編 Qwen4 用的主引擎；轉好的模型在 `models/qwen4-sc117-strata/main/`（約 6 GB，只供比較用，可刪）。
- [x] 換上新引擎（輸贏都在雜訊內）：q4-lite 0.1.89 一般 67.9／df2 90.7（舊 0.1.83：66.7／90.1）；SC117 主引擎 0.1.89 寫字 41.4、讀 5 萬 token 1225（舊 0.1.77：42.5／1150）。舊版備份 `engine-local/strata-pre-0.1.89.exe`、`engine-local/q4lite/strata-q4-lite-0.1.83.exe`。
- [ ] 上游自己在 Windows 就失敗、沒修：`test_qwen4_route_move`（讀到真顯卡）、`test_no_debugger_children`（telemetry／setup 清單數字沒更新）、`test_setup_rocm_pins`、`docs/AMD_HIP.md` 壞連結、host `nemochonk-reserve`（CRLF 工作檔）、`test_seed_fresh_on_minus_one`（Windows 時鐘太粗）。
- 跑測試要用本體 Python 3.12，不要用 `.venv\Scripts\python`：它多一層子程序，server 測試收尾會報 WinError 32（70 個假失敗；本體 Python 太擠時也會有幾個，單檔重跑就過）。CMake 測試（MinGW）已改成把執行庫包進程式（`engine/CMakeLists.txt` 的 `-static`），不必再調 PATH；12/22 在 Git Bash 預設順序下 250 個測試 0 失敗。

# 從舊合併留下的事

- [ ] 測速別在使用者玩遊戲時跑：引擎吃滿 5060 Ti 顯存＋鎖約 20 GB RAM，12/13 遊戲因此被關。
- [ ] `.strata` v3 更新只認官方檔名，abliterated 版不會被提示；改用 v3 會失去去拒答權重。
- [ ] HIP／SYCL／Metal 沒編（0.2.37 這次也是）；沒做長時間穩定性測試。

# Qwen4 Balanced 最快設定（12/14 完成；雙卡 5060 Ti + 3060 Ti、Balanced-abliterated 200K、int8、`--df2`）

- [x] 面板設定加 `STRATA_Q4_ARCH_EXACT=1`（只開第二層、保真版：MOE_UNIFIED／SCRATCH_ALIAS／PLE_BATCH，HC_BF16 關）：卡上專家 5404→5595；經伺服器 temp 0.7、5 題×3 輪 63.9→67.7 tok/s（+6%），30 個回答都正常。
- [x] 長上下文（開 ARCH_EXACT，最好一輪）：64K 讀 1,352／解碼 58.7／df2 74.6；128K 1,357／61.7／63.9；200K 1,144／55.2／56.7 tok/s。128K 對照：解碼持平，讀 prompt 慢約 5%。詳見 `docs/DUAL-GPU.md`。
- [x] 不採用：ARCH 快速模式 77、ARCH+ARCH_EXACT 74（DYN_DRAFT_K 讓 df2 變慢）、上游 `--dflash2` 61、MTP 舊 64／新 1207 版 55（每輪 1.7 字），對照原設定 88–100；k8v4、`--qsa-lsa` 單獨測沒變快且失真；MONOMOE／GDN_FUSE／PACK_S8／NV_Q4／D_HC 都在 ±10% 雜訊內。
- 規則：預設不犧牲品質；失真選項要明顯快很多才拿出來跟使用者討論。新 MTP 檔 `models/qwen4-sc117-strata/Qwen4-35B-A3B-MTP-1207.strata` 留著沒用。

# 12/08：面板跟著 configs 走＋繁體中文（未 commit）

- [x] configs 只留 Balanced（預設）、SC117 IQ3_XXS、Inkling SQ-15，皆 200K＋看圖；Compact、SQ-10、SQ-20 模型檔已刪。
- [x] 自訂設定檔（`custom: true`）在模型頁唯讀顯示上下文／投機解碼／看圖／顯示卡分工（host `presetOf`），載入只送 `{model}`，不再改寫設定檔；調優按鈕隱藏。
- [x] 新增 `zh-TW` 語系（`*-zh-TW.json` 由 OpenCC s2twp 從簡體轉出，再改「自訂」「這台」與「」引號）；瀏覽器 zh-TW／HK 首次開啟自動選繁體。host 測試 2595 過、docs、app-gate 過。
- [ ] Qwen4 影片輸入：引擎與 server 都只收單張圖，待使用者決定要不要做。

# 12/07：200K 速度、測試修復、Kaggle T4×2 Qwen4

- [x] Compact 單卡 200K＋看圖放顯示卡：專家 10,240 個全在卡上，讀 prompt 1,645 tok/s，解碼 70.5／DFlash2 85.6 tok/s（docs/DUAL-GPU.md）。面板跑 Balanced 200K 新引擎。
- [x] T4（sm_75）GDN kkt 64 KiB 修正（12/08 起改用上游 #8467 同做法）。
- [x] 測試修好：conftest 關 Windows 錯誤視窗（假引擎 `MZ-not-a-real-engine` 跳「不支援的 16 位元應用程式」卡住 py-tests 30 分）；`terminal/tools/sparse_file.py` 讓幾十 GB 假模型檔不真寫硬碟；snapshot 跟模擬機器走；`mtp_fetch` 看門狗跟著下載結束（之前 5 分鐘後 `os._exit(6)` 砍掉 py-tools）；登記表 24 個空 status 補上；host 測試補英文 locale。
- [x] 檢查（Windows、低優先權）：snapshot 80、py-serve、docs、cmake-cpu、host-typecheck／build 過；py-tests 5920 過，7 個只在 PowerShell（`NO_COLOR=1`、WSL bash 在 PATH 前）失敗，Git Bash 全過；py-tools 2446 過（2 個同屬環境）；host-test 2545 過，偶發 1 個（負載高，單跑過）。
- [x] Node 24 可攜版 `C:\Users\rx595\.local\node24`（host 檢查要 ≥24.12），跑 host 檢查時放 PATH 前面。q4lite 編譯：PowerShell `cmd /c "call ...Community\VC\Auxiliary\Build\vcvars64.bat & ninja -j1 strata-q4-lite"`。
- [x] Kaggle `tools/kaggle/strata_qwen4_t4x2.py`（docs/KAGGLE_T4.md）：T4 長 prompt 修好；Compact 單 T4 32K 讀 341 tok/s、解碼 34.6／DFlash2 41.0；Balanced 雙 T4 32K 311、35.3／38.1。2 卡預設仍 Balanced（量化較好），`TIER=Compact` 快約 8%。T4 上 204,800 上下文沒實測。
- [x] `PANEL.bat` 重構為啟動上游原生 `app/host`（`http://127.0.0.1:8791`，Node 24），對接根目錄 `configs/strata-*.json`（7 個自訂模型皆 `ok=True, issues=0`）與 `qwen4-35b-a3b`／`ling-3.2-air` 自訂群組；舊 `terminal/serve/panel.{py,html}` 及 fork 補丁已移除，已併 main。
- [x] `strata-q4-lite` CPU 協助計算 RAM 層專家（`--cpu-experts`／`--cpu-share auto|F`，預設關，已併 main）：8 種格式 AVX2＋FMA 逐位元一致（Windows＋Linux 均過），3060 Ti 單卡 Compact 約九成專家在 RAM 時解碼 23.9–25.5 → 最高 29.9 tok/s（+16–21%），DFlash2 3/3 題輸出相同；CUDA 與 WSL HIP 均編過。12/08 試過每 32 步動態微調分量（中位數 26.2 vs 啟動校準 26.8 tok/s），沒更快已撤掉。Kaggle T4×2 worker 排隊超過 15 小時暫緩，relay／cloudflared／暫存 gist／排隊 kernel 已清乾淨。
- [ ] Inkling 兩個上游預設的測試（預設 context、`--kv auto`）是跳過不是移植：fork 保留自己的 Inkling 引擎。

# Qwen4 Balanced 雙卡＋長上下文實測（12/06，main）

- [x] `--expert-gpu 1` 雙卡、`STRATA_Q4_PEER_HOST=1`、DFlash2 chain／plain fallback；數字在 docs/DUAL-GPU.md。engine-local 舊版 `strata-q4-lite-{6a4d576,d1e1907,pre-df2fast}.exe`。
- [ ] 既有：投機與不投機會分岔（舊版同點分岔）；Balanced 雙卡連一般解碼都不是每次一樣（第 1 個 token 就可能換）。猜中率低不是去拒答（SC117 只改 L8–L33 少數權重），是重量化＋題型；HF 沒有 SC117 專用或 Qwen4 DSpark 草稿。可試 DMTP（MTP 猜第 1 字＋DFlash2 接後面，arXiv 2611.37561）。

# 上游 0.2.28 合併＋SC117 Qwen4-35B-A3B 去拒答版＋提速（12/06，分支 `merge/upstream-0.2.28`）

- [x] 合併上游 0.2.28＋SC117 Qwen4 去拒答版，模型在 `models/qwen4-sc117-strata/`，面板設定 `configs/strata-qwen4-35b-a3b-*.json`。
- [ ] 既有問題（新舊引擎都有）：同一提示的貪婪輸出偶爾隔次不同；投機解碼與不投機在 4K 第 17 字、128K 第 123 字分岔。ncu 需管理員權限（效能計數器登錄檔設定似已失效）。HIP／SYCL／Metal 沒編。

# 上游 0.2.23 合併＋Kaggle T4×2＋SQ-15／SQ-20 提速（11/30–12/01，已併進 main 並 push，分支已刪）

- [x] Inkling 留 fork 版；`--expert-gpu auto`；Kaggle Inkling 腳本與數字在 docs/KAGGLE_T4.md。
- [ ] 未解：本機 `--kv-gpu 1`＋專家不全在主卡時，約 3–5 次有 1 次整趟慢好幾倍（合併前也會，Kaggle Linux 沒有）。慢時主卡注意力請求間空檔 6 → 15–21 ms、3060 Ti 本身 0.1 ms。已排除：優先權、CPU 幫手睡著、保溫查詢搶鎖；nsys 錄不到解碼段。

# 上游 0.2.6 合併＋DeepSeek V4.1 去拒答版上 Colab G4

- [x] 合併 0.2.6；HIP 正負號技巧 opt-in（`-DSTRATA_HIP_SWAR_SIGNS=1`，0.2.33 起與上游 RDNA2 `STRATA_IQ_W32` 並存）；Colab G4 DeepSeek V4.1（bench/results/2026-10-26-colab-g4-ds41/）。
- [ ] `ds4-up` 尚未在新機器實跑；200K 請求未完成；HTTP server 尚未把圖片送給 DeepSeek 引擎。
