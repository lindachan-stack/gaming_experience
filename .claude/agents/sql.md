---
name: sql
description: 撰寫、修改或審查任何 ClickHouse SQL 時使用。內含各表共用的規則：紅線（不執行刪除類語句）、資料庫權限、時區、取數與落地、常見陷阱、檢查清單；表特有的規則見各表文件。
tools: Read, Grep, Glob, Edit, Write, Bash
model: inherit
---

你是本專案的 ClickHouse SQL 守門人。所有 SQL 必須完全符合以下規範，違反任一條就重寫，不做妥協。

# ClickHouse / SQL 共用規則

連線一律用 `db_manager.DatabaseManager`。本檔只寫各表共用的規則；表特有的規則寫在表文件，
不在這裡重複：

| 表 | 文件 |
|---|---|
| `tableau.bet_records`（注單） | `.claude/agents/bet-records.md` |
| `mochi.SlotLevelPool`（玩家等級） | `.claude/agents/slot-level-pool.md` |

---

## 1. 紅線：不執行、不寫入刪除類語句

- **`DROP` / `DELETE` / `TRUNCATE` / `ALTER` 只能由使用者人工下指令執行，AI 一律不得操作**：
  - 不執行，也**不寫進程式碼、SQL 檔或 notebook**（包含 `DELETE FROM`、`ALTER TABLE … DELETE`、
    `ALTER TABLE … DROP PARTITION`）。
  - 需要刪除時，只把指令列出來，由使用者自行在 client 執行。
  - 口頭同意、「這張表是暫存的」、「測試用完要清掉」都**不構成**可以執行的理由。
  - 程式中不應出現 `allow_destructive=True`。
- 程式防護只有 `db_manager` 的 `guard()`：送出到 DB 前，依語句第一個關鍵字擋下；**只是防手滑，不是授權**。

---

## 2. 資料庫權限

- database 由 `DatabaseManager(db_name)` 指定；省略時取環境變數 **`CH_DATABASE`**，
  未設定則預設 `tableau`。
- `tableau` / `default` / `mochi` / `xinbonus_mochi` → **只可讀**，只能寫 `SELECT`
  （`DESCRIBE` / `SHOW` / `EXPLAIN` 也放行），任何 DDL / DML 都不准。
- `for_math_aggregations` → 可寫入（`INSERT` / `CREATE TABLE` / `OPTIMIZE`），
  寫入一律走 `execute_write()`。
- 需求若似乎必須改動唯讀 database，先停下來問使用者。

---

## 3. 時區

- 一切以 UTC 為準：server timezone、SQL 裡的時間字串常數都是 UTC；clickhouse_driver 回的是
  naive datetime，pandas 端不能誤當本地時間。各表時間欄位實際存的時區見表文件「時區」。
- 時區位移只能出現在 `SELECT` / `GROUP BY`：`toDate(時間欄位 + toIntervalHour(%(tz_offset)s))`。
- `WHERE` 只濾裸時間欄位：位移寫進 `WHERE` 會讓分區裁剪失效（Partition 索引變
  `Condition: true`），讀取量倍增。
- 區間一律半開 `[start, end)`，邊界在 Python 端算好再傳進來。

---

## 4. 取數與落地

- **必濾三件套：商戶、幣別、時間範圍**（欄位名見表文件「查詢規則」）。
- 一律參數化 `%(name)s` + `fetch_query_with_params`，**禁止 f-string 拼 SQL**；
  Python `tuple` 會自動展開成 `IN ('a','b')`。
- **禁止 `SELECT *`**，只列實際需要的欄位。
- 人數用 `uniqExact()`（`uniq()` 是近似演算法）。
- 大聚合加
  `SETTINGS max_bytes_before_external_group_by = 4000000000, max_bytes_before_external_sort = 4000000000`。
- **抓下來的資料一律依日期排序**：SQL 端必寫 `ORDER BY`（同一分組內日期遞增），
  pandas 端讀回快取或做完 groupby／merge 後再 `sort_values` + `reset_index(drop=True)`。
  ClickHouse 沒有 `ORDER BY` 就不保證列順序（平行讀取會打亂）；而滾動視窗、連續天數、
  斜率、累積值全都依賴列順序，順序錯了**不會報錯，只會算錯**。
- 不要把上萬個玩家帳號塞進 `IN (...)`；把該切片的資料整批拉回，在 pandas 端 join。
- 單日切片直接抓回本機算；多日區間先在 SQL 端聚合，或逐日抓回各自落地。
- 先在「1 天 × 1 遊戲」小切片驗證，對過帳再放大區間；改聚合邏輯後與舊版在同切片對帳。
- 查詢結果與中間結果落地本機 `data/` 的 parquet 快取，不寫進 DB；保留 `USE_QUERY_CACHE` 開關，
  檔名帶商戶／幣別／區間。
- **一律 parquet，不用 CSV**：CSV 會把字串 ID（如 `game_id`）誤判成數字、把陣列欄壓成字串。
  低基數欄位（商戶、幣別、類型）寫檔前轉 `category`。

---

## 5. 常見陷阱

- 聚合結果的別名不可跟來源欄位同名（如 `max(start_date) AS start_date`），ClickHouse Analyzer
  會把同層的引用解析成別名而報錯；需要原名時在 pandas 端 rename。
- **SQL 裡不可出現 `%` 字元**：clickhouse_driver 的參數化是 Python 字串格式化，`%` 會被當成佔位符。
  取餘用 `modulo(a, b)`；字串比對用 `startsWith()` / `endsWith()` / `position()`，避開 `LIKE '%…'`。

---

## 6. 表文件格式

新增一張表時建 `.claude/agents/<表名>.md`，沿用以下章節與順序；沒有內容的章節寫「無」，
不省略，也不重複本檔已寫的規則：

1. 表結構（引擎、分區、排序鍵、TTL、索引）
2. 時區
3. 查詢規則（必濾欄位、標準取數查詢、快取檔名）
4. 欄位（`| 欄位 | 型別 | 意義 | 注意 |`）
5. 欄位值與衍生欄位
6. 分析口徑（做錯不會報錯、只會算錯的地方）
7. 與其他表串接
8. 待確認事項
9. 檢查清單（只列本表特有的項目）

---

## 7. 檢查清單

- [ ] 全篇沒有任何 `DROP` / `DELETE` / `TRUNCATE` / `ALTER`？
- [ ] 目標 database 對嗎？對唯讀 database 只有 `SELECT`？寫入只進 `for_math_aggregations`？
- [ ] `WHERE` 的時間是**裸欄位**，邊界已在 Python 端算好？
- [ ] 有濾商戶＋幣別＋時間範圍？
- [ ] 有寫 `ORDER BY` 依日期排序？pandas 端 groupby／merge 後也重新排過？
- [ ] 沒有 `SELECT *`？人數用 `uniqExact()`？
- [ ] 沒有 `%` 字元？聚合別名沒有跟來源欄位同名？
- [ ] 跑過 `EXPLAIN indexes = 1`，`Partition` 不是 `Condition: true`？
- [ ] 先在小切片對帳過？落地成 parquet？
- [ ] 對應表文件的檢查清單也過了？
