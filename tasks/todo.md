# 上游 0.2.33 合併（Control／q4-lite 0.1.83，12/17，分支 `merge/upstream-0.2.33`）

- [x] 461 個 commit、23 檔衝突，全部兩邊都留（上游新東西多在 R9700／RDNA2／RTX 30 20 GB+ 專用路徑，NVIDIA 這台不走）：q4-lite 驗證 GEMV 先試 R9700（CUDA 直接回 false）再走 fork win-NT；MTP grouped-TC 保留；Inkling 整個留 fork 版；設定登記表重產 2024 項。
- [x] 上游 `r9700_q4_draft.hpp` 在 MSVC 編不過（lambda 抓 `constexpr kMaxT`，C2131），改 `static constexpr`。
- [x] 測速（面板設定、3 題×256 字、交替 4 輪去掉暖機）：舊 0.1.79 一般 66.3／df2 95.4，新 0.1.83 67.1／94.8 tok/s，雜訊內。engine-local 已換 0.1.83，舊版備份 `strata-q4-lite-0.1.79.exe`。主引擎 `build-dual-0219` 已編好、未測速、未換。
- [x] 檢查：cmake-cpu 189、py-tests 6419、py-serve 2795、py-tools 2855、host-test 2689、host-typecheck／build、docs、app-gate 過；snapshot 80 過（`tools/check` 900 s 上限在本機不夠，分兩段跑：41＋39）。HIP／SYCL／Metal 沒編。

# Qwen4 Balanced 最快設定（12/14 完成；雙卡 5060 Ti + 3060 Ti、Balanced-abliterated 200K、int8、`--df2`）

- [x] 面板設定加 `STRATA_Q4_ARCH_EXACT=1`（只開第二層、保真版：MOE_UNIFIED／SCRATCH_ALIAS／PLE_BATCH，HC_BF16 關）：卡上專家 5404→5595；經伺服器 temp 0.7、5 題×3 輪 63.9→67.7 tok/s（+6%），30 個回答都正常。
- [x] 長上下文（開 ARCH_EXACT，最好一輪）：64K 讀 1,352／解碼 58.7／df2 74.6；128K 1,357／61.7／63.9；200K 1,144／55.2／56.7 tok/s。128K 對照：解碼持平，讀 prompt 慢約 5%。詳見 `docs/DUAL-GPU.md`。
- [x] 不採用：ARCH 快速模式 77、ARCH+ARCH_EXACT 74（DYN_DRAFT_K 讓 df2 變慢）、上游 `--dflash2` 61、MTP 舊 64／新 1207 版 55（每輪 1.7 字），對照原設定 88–100；k8v4、`--qsa-lsa` 單獨測沒變快且失真；MONOMOE／GDN_FUSE／PACK_S8／NV_Q4／D_HC 都在 ±10% 雜訊內。
- 規則：預設不犧牲品質；失真選項要明顯快很多才拿出來跟使用者討論。新 MTP 檔 `models/qwen4-sc117-strata/Qwen4-35B-A3B-MTP-1207.strata` 留著沒用。

# 上游 0.2.30 合併（Control／q4-lite 0.1.79，12/13，分支 `merge/upstream-0.2.30`）

- [x] 衝突約 30 處：Inkling 整個留 fork 版；q4_engine／q4_moe 保留雙卡 peer、`--df2` 的 `f_tap`、win NT／GRP、S1.5 表 `+512`，接上游 `lut_mode()` 樣板、`run_win_layer`、SpecMoEOff++、BF16 HC、sublayer mega；`q4_mtp.cu` 改 `mtp_->`。設定登記表重產 1791 項（fork Inkling 不讀上游 Inkling 名稱）。
- [x] 上游新加速全部在 `STRATA_Q4_ARCH=1` 後面，預設與 0.2.29 一樣；實測（Balanced-abliterated 200K、雙卡、DFlash2）新舊在雜訊內，貪婪 96 字只有 1 題最後 1 字不同（捨入）。
- [x] 檢查：cmake-cpu 177、py-tests 6210、host-test 2642、snapshot 80、docs、app-gate、typecheck／build 過；py-serve 11、py-tools 8 失敗＝上游原版在本機也失敗（測試讀真顯卡 16 GB，Compact／Balanced 判成走主引擎），`STRATA_QWEN4_ON_MAIN=0` 時全過。HIP／SYCL／Metal 沒編。
- [x] engine-local 已換 q4-lite 0.1.79（舊版備份 12/14 已刪）。
- [x] 修好 19 個測試（`terminal/conftest.py` 不讀真顯卡）與 `STRATA_Q4_PACK_S8` 下 `--df2` 驗證 4 字以上算錯（fork 寬窗 HC 用 `.p` 判 inject，改 `has_data`）。修後 ARCH／EXACT／PACK_S8 與全關 df2 都與一般解碼一致，PACK_S8 一般解碼逐字相同；單題 64 字 df2：全關 87、PACK_S8 133 tok/s（各 1 次，雜訊大，未當預設）。
- [ ] 測速別在使用者玩遊戲時跑：引擎吃滿 5060 Ti 顯存＋鎖約 20 GB RAM，12/13 遊戲因此被關。
- [ ] `.strata` v3 更新只認官方檔名，abliterated 版不會被提示；改用 v3 會失去去拒答權重。

# 12/08：面板跟著 configs 走＋繁體中文（未 commit）

- [x] configs 只留 Balanced（預設）、SC117 IQ3_XXS、Inkling SQ-15，皆 200K＋看圖；Compact、SQ-10、SQ-20 模型檔已刪。
- [x] 自訂設定檔（`custom: true`）在模型頁唯讀顯示上下文／投機解碼／看圖／顯示卡分工（host `presetOf`），載入只送 `{model}`，不再改寫設定檔；調優按鈕隱藏。
- [x] 新增 `zh-TW` 語系（`*-zh-TW.json` 由 OpenCC s2twp 從簡體轉出，再改「自訂」「這台」與「」引號）；瀏覽器 zh-TW／HK 首次開啟自動選繁體。host 測試 2595 過、docs、app-gate 過。
- [ ] Qwen4 影片輸入：引擎與 server 都只收單張圖，待使用者決定要不要做。

# 上游 0.2.29 合併（Control 0.1.77，12/08，已併 main）

- [x] fork `--expert-gpu`／`--df2` 與上游 DFlash2 旗標並存；`tools/check` 用 pytest-xdist 多程序；Windows 連接埠釋放改用綁定判斷。

# 上游 main 合併（引擎 0.1.76 預備版，12/08，已併 main）

- [x] 兩套 DFlash2 並存：fork `--df2`（`Q4Df2`）、上游 Blackwell `--dflash2`；上游 BW 版只有 52.6、`STRATA_NV_Q4=1` 有損不採用。既有失敗全修（host 偵測並行、CP950、g++ 靜態連結）；HIP、SYCL 編過。本機完整檢查 `python tools/check`（Node 24 放 PATH 前）。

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

# q4-lite 移植 DFlash2（12/06，分支 `feat/q4lite-dflash2`，已完成並部署）

- [x] 草稿 pack `qwen4-dflash2-q8.pack`、引擎與草稿提速，已併 main（數字在 docs/DUAL-GPU.md）。

# 上游 0.2.28 合併＋SC117 Qwen4-35B-A3B 去拒答版＋提速（12/06，分支 `merge/upstream-0.2.28`）

- [x] 合併上游 0.2.28＋SC117 Qwen4 去拒答版，模型在 `models/qwen4-sc117-strata/`，面板設定 `configs/strata-qwen4-35b-a3b-*.json`。
- [ ] 既有問題（新舊引擎都有）：同一提示的貪婪輸出偶爾隔次不同；投機解碼與不投機在 4K 第 17 字、128K 第 123 字分岔。ncu 需管理員權限（效能計數器登錄檔設定似已失效）。HIP／SYCL／Metal 沒編。

# 全引擎推論加速全面優化（12/02，已併進 main 並 push，分支已刪）

- [x] Inkling／主引擎／server 提速已併 main；數字在 docs/INKLING-UNCENSORED.md、DUAL-GPU.md。
- [ ] 未做：HIP／SYCL／Metal 未編譯。

# Inkling CPU 算主記憶體專家提速（12/02，已併進 main 並 push，分支已刪）

- [x] `ink_hybrid.cuh` CPU 專家提速，數字在 docs/INKLING-UNCENSORED.md。

# 上游 0.2.23 合併＋Kaggle T4×2＋SQ-15／SQ-20 提速（11/30–12/01，已併進 main 並 push，分支已刪）

- [x] Inkling 留 fork 版；`--expert-gpu auto`；Kaggle Inkling 腳本與數字在 docs/KAGGLE_T4.md。
- [ ] 未解：本機 `--kv-gpu 1`＋專家不全在主卡時，約 3–5 次有 1 次整趟慢好幾倍（合併前也會，Kaggle Linux 沒有）。慢時主卡注意力請求間空檔 6 → 15–21 ms、3060 Ti 本身 0.1 ms。已排除：優先權、CPU 幫手睡著、保溫查詢搶鎖；nsys 錄不到解碼段。

# 上游 0.2.22 合併（2026-11-27，已併進 main 並 push，分支已刪）

- [x] Inkling 留 fork 版（讀 prompt 快 1.3–3.5 倍）；主引擎 0.1.69。
- [ ] HIP／SYCL／Metal 這次沒編（本機只用 CUDA）。

# 上游 0.2.19 合併＋Inkling-2-Mini 去拒答版（2026-11-22～24，已併進 main）

- [x] 目錄搬家（`engine/`、`terminal/`）；fork 資料在根目錄；Inkling 提速與去拒答版已公開。

# 上游 0.2.11 合併

- [x] 合併 0.2.11、修看圖誤判第二張卡。
- [ ] HIP／SYCL／Metal 未編譯驗證；未做長時間穩定性測試。

# 上游 0.2.6 合併＋DeepSeek V4.1 去拒答版上 Colab G4

- [x] 合併 0.2.6；HIP 正負號技巧 opt-in（`-DSTRATA_HIP_SWAR_SIGNS=1`，0.2.33 起與上游 RDNA2 `STRATA_IQ_W32` 並存）；Colab G4 DeepSeek V4.1（bench/results/2026-10-26-colab-g4-ds41/）。
- [ ] `ds4-up` 尚未在新機器實跑；200K 請求未完成；HTTP server 尚未把圖片送給 DeepSeek 引擎。
