# 全引擎推論加速全面優化（12/02，分支 `perf/engine-speedup-sweep`，未併回 main）

- [x] **Inkling 引擎**（`engine/src/inkling2/cuda/`）：FP16 KV Tensor Core 解碼＋DSpark SWA Tensor Core＋`rnn_proj` 權重拆解（55→12.6 MB）、`RemoteAttn` 省去非樹欄位與 `gate` PCIe 傳輸、64/2048-CTA 門鈴拆成 1-CTA 等待、`d_ctrl_cat` 寫入前置＋17 次 D2D 改指標交換、`MT=12/16` unembed、`ink_hybrid.cuh` AVX2 雙列共享輸入與 F16C/cache-line 對齊、`ws_pad` 校準。
- [x] **主引擎**（`engine/src/`）：`iq_avx2_rows.inl` 多累加器＋gate/up 雙列共享輸入、`iq_avx2.cpp` LUT scale、`q2_avx2.cpp` AVX2 打包、`pool.cpp` `wstate_` 64B 對齊＋mode 7 支援 Q2_0（消 48 道屏障與單核量化）、`expert_gpu.cpp` 拿掉 `warm()`／`_mm_pause()`／壓縮 D2H／依命中數排程、`generate.cpp` WDDM flush＋修 `usage_snap`、`router_top10.cu` CUDA 啟用 bit-exact fast kernel、`mtp.cpp` 去重複量化、`qsa_select.cu` 提出不變載入。
- [x] **Python Server**（`terminal/serve/server.py`）：`_slot_agree`／`_slot_prefix` 零複製、`TCP_NODELAY`、`json.dumps` 移出 `status_lock`；260 項相關 pytest 全過。
- [x] **雙卡重測（12/02 下午，背景清空：AxonDeck 吃 5060 Ti 54%、其他 agent 吃 CPU 都先暫停）**：上午那批數字作廢（測時 5060 Ti 被占用，4K 只量到 801 ppts／54 tok/s，實際約 2,800／103）。`--bench` 新舊 ABBA 交錯各 2 次。Inkling SQ-10 雙卡 200K 設定（`--kv fp8 --kv-gpu 1 --chunk 2048`，生成 128）：讀 prompt 4K/64K/128K/200K 2,781→2,838、2,706→2,765、2,415→2,470、1,916→1,955（+2%）；解碼 104.4→103.0、54.4→53.9、99.1→98.1、42.2→42.3（持平）。SC117 雙卡（設定檔參數、合成 token）：讀 prompt 64K/128K/200K 1,297／1,259／1,210 新舊相同；解碼 61.9→63.1、61.5→63.8、62.0→62.9 tok/s。
- [x] **修 Inkling 長文解碼變慢**：`ink_dec_tc.cuh` 把讀 V 挪到 QKᵀ 之後，K、V 不能一起讀，長文解碼慢 4–6%（200K 42.2→39.5）。已改回同時讀，`--selfcheck` 過，engine-local 已換修正版。
- [x] **部署與線上驗證**：舊版備份為 `*-pre-perf.exe`，新版已部署到 `engine-local/`；8080 埠 SQ-10 伺服器已重啟並經 `/v1/chat/completions` 實答通過。
- [ ] 未做：HIP／SYCL／Metal 未編譯；分支 `perf/engine-speedup-sweep` 尚未併回 `main` 或 push。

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

# 上游 0.2.19 合併＋Inkling-2-Mini 去拒答版（2026-11-22）

- [x] 合併 upstream/main（0.2.11 → 0.2.19，引擎 0.1.65，2,545 個 commit）。上游搬目錄：`src/`→`engine/src/`、`serve/`、`setup.py`、`data/`→`terminal/`。11/23 合併進 main 並 push，分支已刪。
- [x] fork 的資料仍在 repo 根目錄（configs/、models/、packs/、engine-local/、.panel/）；面板用 `REPO = terminal/..` 找它們，server 從 `terminal/` 跑。SC117 設定的 expert-profile 改指 `terminal/data/`。
- [x] 雙卡主引擎用 `build-dual.bat`（`-S engine`，vendored ggml）重編，engine-local 換 0.1.65。SC117 雙卡 A/B 一輪：解碼新 42–48、舊 42–50 tok/s，worker 正常。
- [x] Inkling：跑官方 SQ-10＋OpenUncensored 的 20 個 `wo_ud`（`tools/inkling_uncensor_patch.py`），單卡、fp8 KV、看圖、DSpark。數字與原因在 docs/INKLING-UNCENSORED.md。
- [x] Inkling 長上下文（11/23）：讀 prompt 注意力分段（固定記憶體）、DSpark 環狀緩衝、`--kv-gpu 1` 把全域 KV／注意力放 3060 Ti（門鈴＋keep-warm）、64 段 split-K、`--draft-max-pos`。200K 兩張卡：prompt 364 秒、解碼 22.8 tok/s；112K 單卡設定照舊。數字與極限在 docs/INKLING-UNCENSORED.md。
- [x] 離極限第二輪（11/23）：融合 flash prefill（`ink_pf_flash.cuh`，FP16 MMA，KLD 比原版好）、詞表輸出層直接讀 S6_K（每 token 少搬約 2 GB）、16-lane 解碼注意力、`--chunk 2048/1024`、`--draft-max-pos 40960`。200K 雙卡：prompt 185 秒、解碼 26.3 tok/s；面板預設改成雙卡 200K（設定 `"default": true`），單卡改名 `-112k`。
- [x] 第三輪（11/23）：解碼／樹驗證注意力和 DSpark 草稿全域層改 tensor core（`ink_dec_tc.cuh`）、讀 prompt 兩張卡同時做（一段拆兩半交錯，`emit_two_lanes`，交接改兩組緩衝區）。200K 雙卡：prompt 129 秒、解碼投機 42.6／不投機 36.0 tok/s；投機在每個長度都贏，兩份設定拿掉 `--draft-max-pos`。
- [x] 第四輪（11/23）：專家讀 prompt 改 128 列一塊（SF4 另一份 64 列清單）、注意力前混合 kernel 排程改相鄰、8 路相加 float4。KLD 不變；200K 雙卡 prompt 125.4 → 118.7 秒（同一天對照），156,703 token 真實長文 85.8 秒答對。
- [x] HIP／SYCL（11/24 合併後，WSL ROCm 7.2.4＋oneAPI 2026.2＋oneMKL）：全部 target 編，跟上游 v0.2.20 同法對照。HIP `strata`、`strata-inkling` 編過；`strata-load/-overlap/-concurrent`、`pinned_shared_test` 連結缺 `expert_layout()`，上游一樣（上游問題）。SYCL 全部編過、`build_inkling_sycl.sh jit` 編過。修了：`keep_warm.cu` 在 HIP 改成不做事、SYCL 翻譯檔跟上 fork 的 `share`／`recoverable` 參數、拿掉 fork 引擎沒有的上游 `kv_dtype_guard_test`、Inkling SYCL 腳本補編 `dequant.cpp`／`types.cpp`（上游的修法）。連結要 `-no-pie`。
- [x] 第五輪（11/23）：GPU 效能計數器登錄檔已開（`NVTweak\RmProfilingAdminOnly=0`，重開機後生效；之前用管理員跑 ncu）。讀 prompt 專家 activation 改 `cp.async` 預取（−3～−11%）；驗證專家 kernel 限制每 SM 3 個 block（255 → 168 暫存器，gate/up −16%、down −10%）。KLD 與輸出 token 完全相同（`INK_BENCH_TOKENS`）；雙卡 200K 117–121 秒，跟上一版一樣。HIP 編過，SYCL 沒用到這兩個檔。
- [x] 第六輪（11/24）：讀 prompt 專家把 S2_K／S3_K superblock 用 `cp.async` 整塊搬進 shared memory（不改檔案格式，−9%，單卡 8K 讀 prompt +5～10%、雙卡 64K −2～3%）；投機驗證 q8 投影每 block 16 列（−11%，整步約 −2%）。KLD 與輸出 token 完全相同。短文解碼已貼著這張卡讀 2–20 MB 的實際速度（只讀就 140–300 GB/s），「122 tok/s 上限」不成立。
- [x] 第七輪（11/24）：跨請求 prompt 快取（讀到倒數第 1 個 token 存非位置狀態到主機記憶體，下一輪開頭相同就還原；39K 對話之後每輪 22 → 4 秒，對齊切段的測試輸出完全相同）；讀長文注意力 split-K（3060 Ti kernel −12～−18%，192K 115 → 108 秒）；解碼 F32 小矩陣一列一個 block、滑動視窗層改 tensor core kernel（每步 −1 ms，約 +3%）。HIP gfx1100 編過；SYCL 原始碼編過（連結缺 `quant::dequant_row` 是上游舊問題）。
- [x] 去拒答三種大小（11/24）：SQ-10／15／20 已公開在 HF `RX5950XT/Inkling-2-Mini-Uncensored-Strata`。SQ-20 亂答是上游 #6617（專家在主記憶體＋`pf_buf=0MB` 時讀 prompt 跳過主記憶體的專家，0.2.20 已修），fork 照同樣做法修了；之前說的 `encode_ue8m0` 0xFF 是錯的，已撤回。本機只留面板用的去拒答 SQ-10＋看圖模組；官方 SQ-10/15/20、發佈資料夾、Abiray GGUF 已刪（HF 可重下）。
- [x] 合併上游 0.2.20（11/24，97 個 commit）：Inkling 引擎整個留 fork 版（實測 fork 讀 prompt 快 1.1–1.6 倍、200K 快 3.4 倍），其他照上游。Inkling 輸出雜湊合併前後相同；主引擎 `build-dual.bat` 編過、SC117 能答；Terminal 測試（排除會寫 23 GB 暫存檔的 `test_progress_words.py`）合併後 51 失敗；fork 自己造成的 6 個已修（面板 `panel.py` 的測試清單、orca 下載大小），現在 44 個都是上游本來就失敗的。setup 測試另修 orca 檔案釘 SHA-256、雙卡比例算看圖保留。
- [x] 第八輪（11/24，試過沒採用）：投機一步只等 CPU 一次（GPU 走樹＋依接受數挑 graph 餵 DSpark＋先算下一步草稿），輸出相同但不開 nsys 兩版都 190.0 tok/s，已撤回；小 kernel 在 graph 裡一個約 0.9 µs，全部消失也只省每步 1.7%，整層合併不做。3060 Ti 注意力再快要 FP16 累加（精度變差），不做。細節在 docs/INKLING-UNCENSORED.md 第 26 點。
- [x] Abiray Q3_K_M GGUF：載入器加主線命名、EP 後端加 Q3_K／Q5_0／Q5_1、修 `d_dense_x_` 溢位；能跑但只有 EP 慢路徑（約 5 tok/s）。
- [x] 面板支援 Inkling（DSpark、引擎內建看圖、從 server log 讀速度）；PANEL.bat 改 `terminal\serve\panel.py`。
- [x] setup 雙卡設定移植（11/23）：`config_for` 補回 `expert_setup`（主卡 uuid＋`expert_gpu`＋`--expert-gpu 1`，拿掉 `gpu_roles`）與看圖放第二張卡；`configs_dir()` 在這個 checkout 指到根目錄 `configs/`（setup 之前看不到已裝的模型、寫到 `terminal/`）。`move_over_old_layout` 遇到根目錄有 PANEL.bat 就不搬（它曾把 packs/、mtp/、engine/*.exe 搬進 terminal/，已搬回）。setup 測試 14 個檔由失敗轉通過，golden 補回 `--vram-reserve-mib 700`。
- [x] 穩定性（11/23，經面板 API，短文與 30K～150K 字藏碼長文交替）：Inkling 雙卡 200K 跑 23 輪 0 錯（143K token 長文 76 秒）；SC117 雙卡 20 分鐘 21 輪 0 錯（137K token 約 90 秒），log 無錯，兩張卡 VRAM 沒有往上爬。SC117 是會思考的模型，答案可能在 `reasoning_content`，`max_tokens` 要給夠。
- [ ] 未做 Metal 編譯。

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
