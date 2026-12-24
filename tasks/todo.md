# 現況（2026-12-25，上游 0.2.41，引擎 0.1.93）

- 三個模型的設定、速度、瓶頸：`docs/DUAL-GPU.md` 最前面「現在的設定與速度」。面板：`PANEL.bat`（`http://127.0.0.1:8791`），讀 `configs/strata-*.json`。
- 每個引擎只留一個舊版備份：`engine-local/strata-0.1.92.exe`、`engine-local/q4lite/strata-q4-lite-0.1.89-dual.exe`。
- 重編：`build-dual.bat`（Qwen3.8）、`build-q4lite.bat`（Qwen4）、`build-glimmer.bat`（Muse）。編譯暫存已清掉，下次會從頭編；編完要自己把 exe 複製到 `engine-local/`。
- 合併上游的取捨：Qwen4 留 fork 的 `strata-q4-lite`（雙卡寫字 87 對主引擎 33.5 tok/s），`exe` 寫檔案路徑時走 `terminal/serve/q4lite_local.py`；Inkling 留 fork 版；Muse 雙卡改動在 `engine/src/glimmer/glimmer_engine.cu`。

- 面板會拿掉它認為引擎不支援的參數：`qwen4LocalStandalone`（`app/host/server/qwen4.mjs`）讓自編的 `strata-q4-lite.exe` 保留 `--vision`；合併上游時別弄丟。

- Qwen4 會記住讀過的對話（`q4_prompt_cache.hpp`，`--prompt-cache-gb`，預設 8）；做法、數字和同一天試過沒用的東西在 `docs/DUAL-GPU.md`「Qwen4 記住讀過的對話」。要回到舊行為就加 `--prompt-cache-gb 0`。
- 螢幕：使用者打算把兩塊副螢幕改接 3060 Ti。接好後：把 AxonDeck、Edge、Discord 指定給 3060 Ti，三個模型重測，Muse 再試 `--split-layer 34`／`35`。

# 還沒做

- [ ] Muse：同一批權重兩張卡同時算（tensor parallel）：量過交換成本，推算寫字最多快 20–33%、讀 prompt 會變慢，不建議做（`docs/DUAL-GPU.md` Muse 段）；有圖的長 prompt 第一次讀仍是兩張卡輪流；回答剛好在開頭被字數上限切斷時會露出 `<|start|>assistant`。
- [ ] Qwen4：影片輸入沒做（引擎與 server 都只收單張圖，待使用者決定）。
- [ ] Qwen4 雙卡同一題不保證每次輸出一樣，投機與不投機也會分岔（浮點累積，舊版同樣）。可試 DMTP（MTP 猜第 1 字＋DFlash2 接後面，arXiv 2611.37561）。
- [ ] `.strata` v3 更新只認官方檔名，去拒答版不會被提示；改用 v3 會失去去拒答權重。
- [ ] HIP／SYCL／Metal 沒編；沒做長時間穩定性測試。
- [ ] Inkling（本機已刪，模型備份在 HF `RX5950XT/Inkling-2-Mini-Uncensored-Strata`）：要用時重抓、`build-inkling.bat` 重編，參數 `--max-context 204800 --kv fp8 --kv-gpu 1 --chunk 2048 --vram-experts-gb 10`。`--kv-gpu 1` 且專家不全在主卡時，約 3–5 次有 1 次整趟慢好幾倍，沒解。兩個上游預設的測試是跳過，不是移植。
- [ ] DeepSeek V4.1（Colab G4）：`ds4-up` 沒在新機器實跑；200K 請求未完成；HTTP server 還沒把圖片送給引擎。
- [ ] Kaggle T4×2（`docs/KAGGLE_T4.md`）：204,800 上下文沒實測。

# 跑檢查時要知道的事

- 0.2.41 結果：docs、host-build、host-typecheck、snapshot（80）過。純上游在 Windows 也失敗、沒修的：py-tests 9 個、py-serve 3 個、py-tools 7 個。`test_engine_deps`、`test_strata_tokenizer`、`test_setup_download_tail` 全部一起跑時偶爾失敗，單跑會過。host 1 個是舊的 `nemochonk-reserve`（CRLF）。
- 用本體 Python 3.12，不要用 `.venv\Scripts\python`（server 測試收尾會報 WinError 32）。snapshot 單工要 30 分鐘以上，用 `pytest -n 6 --dist load tests/snapshot`。不要一次全開，會逾時。
- host 檢查要 Node ≥24.12：`C:\Users\rx595\.local\node24` 放 PATH 前面。
- 登記表：先跑 `settings_register.py`，再跑 `--docs`，不然會用到舊的登記表。

# 測速規則

- 先確認沒有遊戲在跑（引擎會吃滿 5060 Ti 顯存＋約 20 GB RAM，12/13 遊戲因此被關）；一次只測一個模型。
- 不碰使用者的 `~/.strata/q4lite-usage`，測試用 `--usage-profile` 指到別處。
- 預設不犧牲品質；失真選項要明顯快很多才拿出來跟使用者討論。同一設定重跑會差 ±10%。
