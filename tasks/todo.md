# Qwen4 Balanced 雙卡＋長上下文實測（12/06，main）

- [x] `--expert-gpu 1`（`q4_peer.{hpp,cu}`）：主卡放不下的熱門專家 3,943 個（6.76 GiB）搬到 3060 Ti，兩卡同時算；解碼／驗證用映射記憶體門鈴＋兩卡各自 CUDA Graph（`cudaStreamWaitEvent` 跨卡在 WDDM 每層多等約 16 ms），讀 prompt 走 event。`gemv_s8f_dp4a` 讓 Balanced 不用 1.44 GB packed S8 也能跑快的草稿 lm_head。
- [x] Balanced 短 prompt：單卡 解碼 10.1／DFlash2 9.9 → 雙卡 74.6–80.5／94.1 tok/s（輸出相同）；4K 讀 prompt 15.8 s → 2.6 s。DFlash2 掃描：內建動態視窗最好，兩個量化都用預設。
- [x] 64K/128K/200K 矩陣與看圖端到端（兩個量化都答對）數字在 docs/DUAL-GPU.md。Balanced 長文：KV 擠掉主卡專家、3060 Ti 已滿，200K 解碼 38.4、DFlash2 30.0（變慢）。
- [x] 設定 `configs/strata-qwen4-35b-a3b-balanced-abliterated.json`：`expert_gpu`＋`--expert-gpu 1`＋DFlash2 開。修兩個既有測試失敗（`LOCAL_ENGINE_VERSION` 跨測試殘留、CONFIG_KEYS 少 DF2）；Qwen4／q4 相關 505 項過。
- [x] Balanced 長文：被擠到系統記憶體的專家改由 3060 Ti 自己讀（`STRATA_Q4_PEER_HOST=1`），200K 解碼 38.4→51.5、DFlash2 30.0→55.2。
- [x] DFlash2 提速：驗證用多列 GEMV（`k_s8_nt`，逐位元相同）、草稿 causal、實測成本超過預估 1.6 倍才採用；Compact 四題 114.6→125.7、程式 152 tok/s。試過沒效已拿掉：專家分組、專家 int8 輸入、思考模式。新版已裝到 engine-local（舊版 `strata-q4-lite-pre-df2fast.exe`），12/06 晚上矩陣在 docs/DUAL-GPU.md。
- [x] 12/07：草稿 context＋下一段草稿合成一個 graph、貪婪時排在驗證後面（`STRATA_DF2_CHAIN`，32K 116–120→123）；不划算時走一般解碼 16 步（`STRATA_DF2_PLAIN`，Compact 200K ×0.97→×1.01）；graph 建立那幾輪不算進實測成本。取樣模式的機率改用 pinned buffer（server 溫度 0.7：144–171 tok/s，沒變慢）。已裝到 engine-local（上一版 `strata-q4-lite-6a4d576.exe`）。q4-lite 的 HIP（gfx1100／gfx1201）在 WSL 編過：補 `hip_compat/cuda_bf16.h`、門鈴改 `__hip_atomic`；q4-lite 沒有 SYCL／Metal 版。
- [x] `tools/check`：補 20 個、刪 293 個沒程式讀的設定登記；文件連結、bench 索引修好；cmake-cpu 要用 VS 的 ninja（MSYS2 的 ninja 會崩）。既有失敗：host-test 9、py-serve 2（Inkling）、py-tests 3（Inkling 原始碼 2、control install 1）、py-tools 約 20（calibrate、qi21、conversation_cache 等，都不讀這次改的檔案）且跑到 `test_qwen4_install_parts` 整個結束；snapshot、py-tests 在這台超過時間上限。
- [ ] 既有：投機與不投機會分岔（舊版同點分岔）；Balanced 雙卡連一般解碼都不是每次一樣（第 1 個 token 就可能換）。猜中率低不是去拒答（SC117 只改 L8–L33 少數權重），是重量化＋題型；HF 沒有 SC117 專用或 Qwen4 DSpark 草稿。可試 DMTP（MTP 猜第 1 字＋DFlash2 接後面，arXiv 2611.37561）。

# q4-lite 移植 DFlash2（12/06，分支 `feat/q4lite-dflash2`，已完成並部署）

- [x] 草稿模型 RadixArk/Qwen4-35B-A3B-Dflash2 下載到 `models/qwen4-dflash2/`，`dflash2_pack.py` 打成 `qwen4-dflash2-q8.pack`（539 MB，卡上 557 MiB）。
- [x] 引擎與驗證提速（`q4_gemv.cu`, `q4_hc.cu`, `q4_moe.cu`, `q4_engine.cu`）：GDN S6_K 寬視窗 kernel（`k_s6_nt`，6.87→4.63 ms）、HC 前半融合＋後半 unfused（省 ~2.1 ms）、預建 S1.5 LUT＋多 tile `k_gemv`（13.64→11.08 ms）；`k_grouped` 在 N≤8 實測較慢已關閉，N=1 預設路徑不動。
- [x] 草稿器提速與自適應視窗（`q4_df2.cu`, `q4_mtp.cu`）：BF16 Ring KV＋KV-head 共享 Split-K Attention（2.73→0.41 ms）、`int2` Q8_0 `__dp4a` GEMM、草稿專用 `head_logits_dp4a`、支援 host-embed 的草稿 CUDA Graph（草稿 8.4→3.5–4.0 ms/輪）；依 `dconf_` 動態挑選視窗寬度 `{2,3,4,6,8}`。
- [x] 5060 Ti 單卡實測（Compact, int8 KV, PLE 鎖系統記憶體 10.7 GiB）：4K 88.8→96.5 tok/s（x1.09–1.17）、中文 82.9→99.1（x1.20）、英文 82.2→106.6（x1.30）、程式碼 83.0→146.2（x1.76，IDENTICAL）、64K 73.6→80.3（x1.09，IDENTICAL）。
- [x] 雙架構（`sm_86;sm_120`）編譯並裝到 `engine-local/q4lite/strata-q4-lite.exe`；`qwen4_family.py`/`qwen4_kind.py`/`panel.py` 支援 `qwen4_df2`/`qwen4_df2_mode` 與 `--df2`（Compact 預設開、Balanced 預設關），127 項 Qwen4 pytest 全過，經 `server.py` 真機端到端實答通過（中文 73.3 含冷啟動、程式碼 169.4 tok/s）。
- [x] 已併進 `main` 並 push（`b55025090`）；HIP／SYCL／Metal 未編譯。

# 上游 0.2.28 合併＋SC117 Qwen4-35B-A3B 去拒答版＋提速（12/06，分支 `merge/upstream-0.2.28`）

- [x] 合併上游 0.2.28（Qwen4-35B-A3B、`strata-q4-lite`），Inkling 引擎留 fork 版。`build-q4lite.bat` 編 sm_86+sm_120，裝在 `engine-local/q4lite/`（舊版 `old-0.1.75.2.exe` 只在 scratchpad）。
- [x] 模型在 `models/qwen4-sc117-strata/`（Compact／Balanced／PLE／MTP／Vision，SHA256 全對）；tokenizer 用 `setup.qwen4_tokenizer_dir` 轉到 `pack/tokenizer`（server 要 `vocab.json`）。面板設定 `configs/strata-qwen4-35b-a3b-{compact,balanced}-abliterated.json`：200K、int8 KV、看圖 CPU、`env STRATA_Q4_D_HC=0`、MTP 預設關。
- [x] 提速（5060 Ti 單卡、Compact，背景有遊戲占 GPU，交錯 A/B）：`STRATA_Q4_D_HC=0`（hyper-connection 改三段式）解碼 67.2→70.8，輸出相同；MTP 讀 prompt 改 TF32 tensor core＋專家走 tensor-core grouped（`q4_mtp.cu`，`STRATA_Q4_MTP_TF32/TC=0` 可關），MTP 讀 prompt 額外時間 +25～32% → +8%。試過沒效、已撤回：專家查表改全域、`Q4_RB=4`、`STRATA_Q4_FUSED`、PDL、chunk 1024～4096、專家啟用值改 int8（dp4a，只省約 2%）。關掉遊戲後 4K 解碼 83 tok/s。
- [x] 最終（開 MTP 載入、266K 上限）：讀 prompt 4K/64K/128K/256K = 1,773／1,677／1,532／1,358 tok/s；解碼不投機 70.2／67.9／61.2／47.4、投機 62.4／80.0／53.9／38.4。256K 不載 MTP：1,326 tok/s、解碼 54.8（專家 99.9% 在卡上；載 MTP 時 KV 擠掉專家只剩 87.6%）。理論上限：解碼約 178（短）／157（256K）tok/s，讀 prompt 約 2 萬 tok/s。
- [x] server 實測（面板→server.py）：中文短答 MTP 開 40 / 關 61.5 tok/s（猜中率 30%），所以設定改預設關 MTP；26K 字藏密碼答對。面板修：`/status` 帶 API key、done 行用自身 tok/s、Qwen4 從 `/v1/status` 讀 prompt 速度。
- [ ] 既有問題（新舊引擎都有）：同一提示的貪婪輸出偶爾隔次不同；投機解碼與不投機在 4K 第 17 字、128K 第 123 字分岔。ncu 需管理員權限（效能計數器登錄檔設定似已失效）。HIP／SYCL／Metal 沒編。

# 全引擎推論加速全面優化（12/02，已併進 main 並 push，分支已刪）

- [x] **Inkling 引擎**（`engine/src/inkling2/cuda/`）：FP16 KV Tensor Core 解碼＋DSpark SWA Tensor Core＋`rnn_proj` 權重拆解（55→12.6 MB）、`RemoteAttn` 省去非樹欄位與 `gate` PCIe 傳輸、64/2048-CTA 門鈴拆成 1-CTA 等待、`d_ctrl_cat` 寫入前置＋17 次 D2D 改指標交換、`MT=12/16` unembed、`ink_hybrid.cuh` AVX2 雙列共享輸入與 F16C/cache-line 對齊、`ws_pad` 校準。
- [x] **主引擎**（`engine/src/`）：`iq_avx2_rows.inl` 多累加器＋gate/up 雙列共享輸入、`iq_avx2.cpp` LUT scale、`q2_avx2.cpp` AVX2 打包、`pool.cpp` `wstate_` 64B 對齊＋mode 7 支援 Q2_0（消 48 道屏障與單核量化）、`expert_gpu.cpp` 拿掉 `warm()`／`_mm_pause()`／壓縮 D2H／依命中數排程、`generate.cpp` WDDM flush＋修 `usage_snap`、`router_top10.cu` CUDA 啟用 bit-exact fast kernel、`mtp.cpp` 去重複量化、`qsa_select.cu` 提出不變載入。
- [x] **Python Server**（`terminal/serve/server.py`）：`_slot_agree`／`_slot_prefix` 零複製、`TCP_NODELAY`、`json.dumps` 移出 `status_lock`；260 項相關 pytest 全過。
- [x] **雙卡重測（12/02 下午，背景清空：AxonDeck 吃 5060 Ti 54%、其他 agent 吃 CPU 都先暫停）**：上午那批數字作廢（測時 5060 Ti 被占用，4K 只量到 801 ppts／54 tok/s，實際約 2,800／103）。`--bench` 新舊 ABBA 交錯各 2 次。Inkling SQ-10 雙卡 200K 設定（`--kv fp8 --kv-gpu 1 --chunk 2048`，生成 128）：讀 prompt 4K/64K/128K/200K 2,781→2,838、2,706→2,765、2,415→2,470、1,916→1,955（+2%）；解碼 104.4→103.0、54.4→53.9、99.1→98.1、42.2→42.3（持平）。SC117 雙卡（設定檔參數、合成 token）：讀 prompt 64K/128K/200K 1,297／1,259／1,210 新舊相同；解碼 61.9→63.1、61.5→63.8、62.0→62.9 tok/s。
- [x] **修 Inkling 長文解碼變慢**：`ink_dec_tc.cuh` 把讀 V 挪到 QKᵀ 之後，K、V 不能一起讀，長文解碼慢 4–6%（200K 42.2→39.5）。已改回同時讀，`--selfcheck` 過，engine-local 已換修正版。
- [x] **部署與線上驗證**：舊版備份為 `*-pre-perf.exe`，新版已部署到 `engine-local/`；8080 埠 SQ-10 伺服器已重啟並經 `/v1/chat/completions` 實答通過。
- [ ] 未做：HIP／SYCL／Metal 未編譯。

# Inkling CPU 算主記憶體專家提速（12/02，已併進 main 並 push，分支已刪）

- [x] 參考 openset-llm（純 CPU 引擎）：`ink_hybrid.cuh` 專家的列分給全部執行緒、S2_K／S3_K 暫存器內解碼（改重排輸入，不動權重）、MX8 向量轉換。輸出雜湊每種設定都和舊版相同；`--selfcheck` 過。
- [x] 單卡 DSpark 關：SQ-20 15 → 22、SQ-15 19 → 42、SQ-10 塞 1,637 個到主記憶體 6 → 34 tok/s；雙卡 SQ-20 19 → 25；開 DSpark 不變。數字在 docs/INKLING-UNCENSORED.md。
- [x] `engine-local/inkling/strata-inkling-merged.exe` 已換新版（舊版 `strata-inkling-merged-20261201.exe`），SQ-10 伺服器（8080）已用新版重開並實答過。
- [x] 執行緒數最少 2（`max(2, hw/2)`），所以一定走分工路徑；`eval_expert_f32_h` 只剩專家沒資料時補 0。HIP／SYCL／Metal 不用這個檔，沒編。

# 上游 0.2.23 合併＋Kaggle T4×2＋SQ-15／SQ-20 提速（11/30–12/01，已併進 main 並 push，分支已刪）

- [x] Inkling 引擎留 fork 版（Kaggle 實測 SQ-10 fork 生成 8K 以上快 2.5 倍以上），其他照上游；上游 server 沒 `dflash2.safetensors` 時 fork 引擎改用自帶 DSpark。fork 引擎編得出 sm_75。
- [x] `--expert-gpu auto`（預設）：主卡放不下的專家放第二張卡、在那裡算，MoE kernel 依各卡世代挑。Windows 第二張卡不建 CUDA graph（instantiate 會卡死）；Linux 照建（不建慢 10–17%）。`--bench` 自動把上下文開到 prompt＋生成長度（之前 32K 寫出界當機）。
- [x] Kaggle 腳本 `tools/kaggle/strata_inkling_t4x2.py` 看 `nvidia-smi` 選引擎：2 卡 SQ-10/15 fork `--kv-gpu 1`、SQ-20 上游切層；1 卡 fork；沒卡就停。T4×2 實跑過（v4，fork `b023cf5`），數字在 docs/KAGGLE_T4.md。
- [x] 本機雙卡三輪（docs/INKLING-UNCENSORED.md）：新引擎 SQ-15 聊天 50 對舊 37、SQ-20 1K 35 對 17 tok/s。面板 SQ-10（雙卡、單卡 112K）／SQ-15／SQ-20 設定都改用 `engine-local/inkling/strata-inkling-merged.exe`（舊設定 `configs/*.json.bak-20261201`），經 server.py 實答過。SQ-10 新舊交錯：雙卡 32K 生成 108 對 96、單卡 1K 181 對 162，聊天和單卡 32K 差在雜訊內。
- [ ] 未解：本機 `--kv-gpu 1`＋專家不全在主卡時，約 3–5 次有 1 次整趟慢好幾倍（合併前也會，Kaggle Linux 沒有）。慢時主卡注意力請求間空檔 6 → 15–21 ms、3060 Ti 本身 0.1 ms。已排除：優先權、CPU 幫手睡著、保溫查詢搶鎖；nsys 錄不到解碼段。
- [x] 併進 main。Terminal 測試 4225 過、3 失敗（2 個純上游也失敗）；HIP／SYCL／Metal 這次沒編。

# 上游 0.2.22 合併（2026-11-27，已併進 main 並 push，分支已刪）

- [x] Inkling 引擎整個留 fork 版：本機兩邊輪流各兩輪，fork 讀 prompt 快 1.3–3.5 倍、雙卡生成快 2–3 倍（上游雙卡是 `--layer-split`，每步等 3060 Ti）。數字在 docs/INKLING-UNCENSORED.md。CMake 拿掉上游 Inkling 專屬測試，`engine/src/inkling2/`、`include/strata/inkling2/` 跟 main 完全相同；Inkling 輸出雜湊合併前後相同。
- [x] 其他照上游；`server.py` 的 `child_env` 保留 fork 的 `expert` 參數＋上游 `pre26_metal_defaults`；`setup.py` 有 peer GPU 時兩張卡都可見。
- [x] 測試：Terminal 合併版／純上游都是同樣 2 個失敗；serve 20／22 個失敗，全是 Inkling 假引擎測試在 Windows 刪暫存檔時檔案被占用（每跑一次失敗的不同，上游一樣）。
- [x] 主引擎 0.1.69（`build-dual.bat`）裝進 engine-local，舊版留 `strata-0.1.66.exe`。SC117 雙卡舊新交錯兩輪：短題生成 45–49／43–49、8K 37–38／43–50 tok/s，沒變慢。
- [x] 經 server.py 實答兩輪（SC117、Inkling 雙卡 200K 都記得上一輪）。測速用的上游 Inkling、`../Strata-up` worktree、測試暫存資料夾已刪。
- [ ] HIP／SYCL／Metal 這次沒編（本機只用 CUDA）。

# 上游 0.2.19 合併＋Inkling-2-Mini 去拒答版（2026-11-22～24，已併進 main）

- [x] 上游搬目錄：`src/`→`engine/src/`、`serve/`、`setup.py`、`data/`→`terminal/`；fork 資料仍在根目錄（configs/、models/、packs/、engine-local/、.panel/），面板用 `REPO = terminal/..` 找。
- [x] Inkling 八輪提速（tensor core 解碼／DSpark、融合 flash prefill、兩卡同時讀 prompt、跨請求 prompt 快取等），200K 雙卡 prompt 364→約 118 秒、解碼投機 42.6 tok/s；細節與數字在 docs/INKLING-UNCENSORED.md。去拒答 SQ-10／15／20 已公開於 HF `RX5950XT/Inkling-2-Mini-Uncensored-Strata`。
- [x] HIP／SYCL 在 WSL（ROCm 7.2.4＋oneAPI 2026.2）編過；連結 `-no-pie`。面板支援 Inkling；setup 雙卡設定移植。SC117 是會思考的模型，答案可能在 `reasoning_content`，`max_tokens` 要給夠。

# 上游 0.2.11 合併

- [x] 合併 upstream/main（0.2.6 → 0.2.11，引擎 0.1.57），10 檔衝突，保留雙卡 worker。分支 `merge/upstream-0.2.11`，未 push。
- [x] 修上游「看圖要用時才啟動」誤判第二張卡的看圖模組（主卡 cache 少 1000 格、prompt 區塊減半）。
- [x] 舊新交錯 A/B：雙卡解碼與讀 prompt 都沒變慢，數字在 docs/DUAL-GPU.md。
- [x] engine-local 換成 0.1.57。
- [ ] HIP／SYCL／Metal 未編譯驗證；未做長時間穩定性測試。

# 上游 0.2.6 合併＋DeepSeek V4.1 去拒答版上 Colab G4

- [x] 合併上游 0.1.45 → 0.2.6（1,758 個 commit：桌面 App、`strata launch`、引擎改首次啟動下載、DeepSeek V4.1-Flash 獨立引擎、Qwen3.6、Gyro、Intel Arc、DFlash2）。13 檔衝突保留 fork 的雙卡 worker、orca、configs/ 路徑、NO_WINDOW、STRATA_HIP_SWAR_SIGNS。
- [x] 驗證：build-dual 編譯成功；setup 測試 menu／choices／golden 通過（golden 依上游「預設開圖片」重錄）；serve 1035 個測試 1 個錯（test_winjob，合併前在本機也錯）；SC117 雙卡 32K 一輪 A/B 解碼 38.6→43.5、29.3→34.1 tok/s，開頭輸出相同。engine-local 已換新，舊 exe 在該 session scratchpad old/。未 push。
- [x] Colab G4 部署 Abiray IQ2_XXS＋DSpark（MTP）＋視覺塔，context 204,800；MTP 開約 93 tok/s、關約 64；其他載入參數無差。細節：bench/results/2026-10-26-colab-g4-ds41/。
- [x] 整套 241 GiB 放 Google Drive `Strata-DS41/`；WSL `ds4-up` 一鍵開新 G4 從 Drive 拉回並啟動。
- [ ] `ds4-up` 尚未在新機器實跑；200K 請求未完成；HTTP server 尚未把圖片送給 DeepSeek 引擎。

# HIP IQ2/IQ3 正負號技巧（借鑑 llama.cpp）＋ 上游檢查

- [x] 上游 Niko1221/Strata 最新 477ac13c（10/16）已合併，無新更新。
- [x] iq_kernels.cu：32 處 `__vcmpne4`/`__vsub4` 改經 `sign_mask`/`apply_sign_mask`；CUDA 與 HIP 預設為巨集展開成原碼。
- [x] HIP 新寫法改為 opt-in（`-DSTRATA_HIP_SWAR_SIGNS=1`）：靜態加權 VALU −25%，但 17–19 個 kernel occupancy 下降，無 AMD 卡無法實測。
- [x] 驗證：CUDA SASS（sm_86/sm_120）與 HEAD 逐位元相同；HIP 預設 gfx1100/gfx1201 組語相同；公式 48,020 例 0 錯。
- [x] 修 tools/strata_bench.py 自行啟動 server 時 `port` 未定義（上游 #2330 引入）。
- [x] NVIDIA A/B 測速（tools/strata_bench.py，iq3_xxs dual config，old/new 交替 2 輪，各 3 runs 中位數）：decode 34.6/28.6 vs 31.1/31.5、4K prompt 1090/1068 vs 1077/1083、16K 1381/1370 vs 1370/1366 tok/s——落在雜訊內，符合 SASS 相同的預期。

Review：prefill `moe_fused_iq.cu` 的同類修改與 `v_perm` 廣播在 gfx1100/gfx1201 無效果，已撤回。WSL 已安裝 ROCm 7.2.4 編譯器（hipcc、rocm-llvm、hip-dev）供 HIP 編譯檢查。
