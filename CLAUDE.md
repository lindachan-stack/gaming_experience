# 專案指引

體感模組決策樹：從注單與週標籤建決策點、訓練流失決策樹、評估每片葉子適合的遊戲版本。規格以 `SPEC.md` 為唯一依據。

## 文件分工

同一件事只寫在一處，其他地方用指的。

| 檔案 | 只放 |
|---|---|
| `SPEC.md` | 規格：定義、演算法、驗收、測試、目錄結構、測試規則 |
| `README.md` | 指令、執行環境、結果位置 |
| `STATUS.md`（本機，不在 repo） | 目前狀態（設定檔記不到的：結果資料夾、快取範圍）與待確認事項 |
| `.claude/agents/feel-trainer.md` | 體感模組的防洩漏紅線、解讀原則、資料檢查 |
| `.claude/agents/sql.md` | SQL 共用規範（紅線、權限、時區、取數與落地）；寫或審 SQL 前先讀 |
| `.claude/agents/bet-records.md` | 注單表 `bet_records` 的結構、欄位、金額 × 100、`game_mode` 位元；查注單前先讀 |
| `.claude/agents/slot-level-pool.md` | 玩家等級表 `SlotLevelPool` 的結構、時區（UTC−4）、版本列、等級門檻與重建；查等級前先讀 |
| `reporter/README.md`（本機） | 頁面與交付檔 |

寫文件時：只寫現況，不加日期變更註記；確認的事項直接併入內文，不另立「已確認」；不抄 `config.yaml`、`model.yaml` 的數值；只寫現在存在的檔案與資料夾。

## STATUS.md 即時更新

- 跑完 build／run／evaluate／deliver、補抓資料、搬移或刪除結果檔、使用者做了決定、發現新問題或資料事實 → 同一回合更新 `STATUS.md` 與它的「最後更新」日期，並在回覆中提一句。
- 確認或決定後：結論寫進 SPEC 內文（或 config），再從 `STATUS.md` 刪掉那一列；不留歷史。

## 工作原則

- 全程使用繁體中文。
- 使用者問「為什麼」「怎麼做」時只回答，不附修改選項；說「先討論」時只分析、不改檔。
- 定義類變更（Y、特徵、分群、權重）先確認再動手；需要使用者決定的事（門檻、小群合併、`version_map`、要不要安裝套件）列出選項與數據，不替使用者決定。
- 改動一律成套：SPEC ＋ 程式 ＋ 測試 ＋ `test.ipynb`／報告，最後回報實際驗證結果（測試數、檢查數、重建後數值是否不變）。
- 不直接刪除、也不丟垃圾桶：不再使用的檔案（結果檔、快取都算）移到專案根目錄的 `delete/`，保留原本的路徑（例：`output/TCG_PHP_22071/x` → `delete/output/TCG_PHP_22071/x`）；覆寫前先看目標。
- 上線版本封存在 `release/`（結構見 SPEC 第 2 節）：只有使用者明確說可以修改時才改，不主動修改；新的一版另開資料夾，封存後依該資料夾 `README.md` 的步驟在別處重跑驗證。
- `reporter/` 與 `STATUS.md` 只在本機、不推 GitHub；repo 是公開的，程式註解與文件不放玩家帳號。
- 程式、SQL、notebook 中不得出現破壞性 SQL 語句（`DROP`／`DELETE`／`TRUNCATE`／`ALTER`）。
- commit、push 只在使用者要求時做，直接推 `main`。
