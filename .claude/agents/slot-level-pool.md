---
name: slot-level-pool
description: 撰寫、修改或審查任何查詢 mochi.SlotLevelPool（玩家等級系統）的 SQL 或 pandas 分析時使用。內含表結構（ALIAS 欄位、版本列、FINAL 無效）、時區、欄位定義、等級門檻與徽章、分析口徑，以及與 tableau.bet_records 串接的規則；共用規則見 sql.md。
tools: Read, Grep, Glob, Edit, Write, Bash
model: inherit
---

你是本專案 `mochi.SlotLevelPool` 的守門人。共用規則（紅線、權限、時區、取數與落地、陷阱）
以 `.claude/agents/sql.md` 為準，本文件只寫這張表特有的規則。違反任一條就重寫，不做妥協。

連線：`DatabaseManager('mochi')`（唯讀）

---

## 1. 表結構

```
引擎       SharedReplacingMergeTree(modifyTime)
分區       toYYYYMM(createTime)                       月分區
排序鍵     (agentAccount, currency, createTime, level, modifyTime, id)
TTL        無
跳躍索引   無
```

DDL 裡寫的是 `fullDocument_*` 原始欄位名，上表已換成對應的短名。

- **一份文件 = 一位玩家**（在一個 `agentAccount × currency` 底下）。文件每次更新都寫一列
  新版本，所以同一個 `id` 有很多列；寫版本的頻率依期間不同，見 6.2。
- **`FINAL` 沒有去重效果**：排序鍵含 `level` 與 `modifyTime`，同一個 `id` 的不同版本
  排序鍵都不同，`ReplacingMergeTree` 不會合併。要取某時點的狀態，一律
  `GROUP BY id` ＋ `argMax(欄位, modifyTime)`；直接 `count()` 或 `avg(level)` 會依版本數加權，
  而且不報錯。
- **短名全是 ALIAS 欄位**：全欄位查詢只會回 `fullDocument_*` 原始欄位；原始欄位名帶 `$`
  （如 `fullDocument_totalBet_$numberLong`），要加反引號。一律用第 4 節的短名逐一列出。
- **量體大**：`FCTCG3001`／PHP 單一商戶幣別就有約 521 萬份文件，單日約 1,600 萬個版本列。
  多日區間不可把版本列整批拉回，先在 SQL 端聚合到 `id` 粒度。

---

## 2. 時區

- `createTime`／`modifyTime` 存的是 **UTC−4 的當地時間**（卡牌表 `mochi.MemberPropBag` 也是）：
  型別是 `DateTime64(3)`，欄位沒有時區參數，SQL 和 pandas 都不會自動換算。
  - **等級表時間 + 4 小時 = `bet_records.create_at`（UTC）**。
  - 驗證方式：逐版本比對 `totalBet` 增量與注單 `bet_points` 加總，位移 +4 小時的吻合數
    明顯高於 +3.9／+4.1／+5／+8 小時；換商戶或期間時再驗一次。
- `reward` JSON 裡的 `upperTime`／`expiredTime` 是 epoch 毫秒，與 `modifyTime` 同一基準
  （升級那一版的 `modifyTime` 恆不早於 `upperTime`），也當成 UTC−4。
- 以 UTC−4 換日：同一個當地日的注單區間是 UTC `[當地日 04:00, 隔天 04:00)`；注單端的當地日寫成
  `toDate(create_at + toIntervalHour(%(tz_offset)s))`，`tz_offset = -4`。固定 UTC−4，不隨夏令時間改變；
  本專案的美東日在冬令是 UTC 05:00 換日，兩者差 1 小時。
- 等級表的 `WHERE` 只濾裸 `modifyTime`／`createTime`，邊界直接用當地時間；串注單時，注單的邊界在
  Python 端加 4 小時再傳進 SQL。

---

## 3. 查詢規則

- **必濾 `agentAccount` ＋ `currency` ＋ 時間範圍**。
- **`agentAccount` 是下層代理代碼**（如 `FCTCG3001`、`FCTCG300228`），不是 `TCG`；
  濾 `'TCG'` 會安靜地回 0 筆。對應注單表的 `bet_records.agent_account`，
  注單表的 `agent_code` 仍是 `TCG`。
- **依問題選時間欄位**：
  - 查「期間內**新進**玩家」→ 濾 `createTime`，可用分區裁剪。
  - 查「期間內**有活動**的玩家」（等級分布、升級速度）→ 濾 `modifyTime`。`createTime` 只是
    第一次建檔的時間，單日活躍玩家只有約 16% 是當月建檔，濾 `createTime` 會只剩新玩家。
    `modifyTime` 不是分區鍵，會掃過該商戶幣別的全部分區（單日約 10 秒），區間要短。
- 快取檔名：
  - 版本列：`SlotLevelPool_{agentAccount}_{currency}_{YYYYMMDD}_{YYYYMMDD}.parquet`
  - 聚合到 `id`：`SlotLevelPool_doc_{agentAccount}_{currency}_{YYYYMMDD}_{YYYYMMDD}.parquet`
  - 聚合到 `id × gameID`（一週一檔）：`SlotLevelPool_game_{agentAccount}_{currency}_{YYYYMMDD}_{YYYYMMDD}.parquet`
  - 放在 `data/level/`；日期是半開區間的起訖。

**標準取數查詢**（期間內有活動的玩家，一列一位玩家）：

```sql
-- 粒度：玩家（一列一份文件）
-- KEY：id
-- 分區：toYYYYMM(createTime)，本查詢濾 modifyTime，不裁剪分區
-- 來源：mochi.SlotLevelPool（唯讀；不加 FINAL，版本在 GROUP BY 去重）
SELECT id,
       any(memberAccount)              AS player,
       min(createTime)                 AS created_at,
       argMin(level, modifyTime)       AS lv_start,
       argMax(level, modifyTime)       AS lv_end,
       argMin(totalBet, modifyTime)    AS total_bet_start,
       argMax(totalBet, modifyTime)    AS total_bet_end,
       argMax(badgeIndex, modifyTime)  AS badge_end,
       argMax(gameID, modifyTime)      AS last_game,
       groupUniqArray(gameID)          AS games,
       count()                         AS n_versions,
       min(modifyTime)                 AS first_mt,
       max(modifyTime)                 AS last_mt
FROM mochi.SlotLevelPool
WHERE modifyTime >= %(start)s
  AND modifyTime <  %(end)s
  AND agentAccount = %(agent_account)s
  AND currency     = %(currency)s
GROUP BY id
ORDER BY first_mt, id
```

`lv_start` 是期間內第一個版本的等級（已含該版的下注），不是期間開始前的等級。

---

## 4. 欄位

金額欄位（`totalBet`、`nextLevelBet`）與 `bet_records.bet_points` 同單位：實際金額 × 100。

| 欄位 | 型別 | 意義 | 注意 |
|---|---|---|---|
| `id` | String | 文件 ID（Mongo `_id`） | 一位玩家一份，跨版本不變 |
| `memberAccount` | String | 玩家帳號，帶商戶前綴（`TCG-xxx`） | 與 `bet_records.member_account` 同格式 |
| `agentAccount` | String | 下層代理代碼（`FCTCG3001`） | 必濾，排序鍵第 1 位；不是 `TCG` |
| `currency` | String | 幣別 | 必濾，排序鍵第 2 位 |
| `gameID` | UInt32 | **寫這個版本時玩的遊戲** | 不是等級所屬的遊戲，也不是完整遊玩清單，見 6.1；是整數，要轉字串才能對 `bet_records.game_id` |
| `level` | UInt32 | 目前等級（綜合等級） | 只增不減；觀察到 0–221 |
| `badgeIndex` | UInt32 | 徽章階 | 由 `level` 決定，見 5.2 |
| `totalBet` | Int64 | 累積下注 | 全遊戲合計，只增不減，等於注單 `bet_points` 累加 |
| `nextLevelBet` | Int64 | 升下一級所需的累積下注 | 由 `level` 決定，見 5.1；是累積值，不是差額 |
| `reward` | Array(String) | 已達成的等級獎勵 | 每個元素是一段 JSON，見 5.3 |
| `createTime` | DateTime64(3) | 文件建立時間 | 分區來源、排序鍵第 3 位；同一 `id` 各版本相同 |
| `modifyTime` | DateTime64(3) | 這個版本的寫入時間 | `ReplacingMergeTree` 的版本欄；寫版本頻率依期間不同，見 6.2 |

---

## 5. 欄位值與衍生欄位

**5.1 `nextLevelBet`：等級門檻全遊戲共用**

每個 `level` 對應唯一的 `nextLevelBet`，與遊戲無關：

| `level` | `nextLevelBet` | `level` | `nextLevelBet` |
|---|---|---|---|
| 0 | 14,000 | 10 | 836,000 |
| 1 | 41,000 | 11 | 984,000 |
| 2 | 81,000 | 12 | 1,144,000 |
| 3 | 134,000 | 13 | 1,316,000 |
| 4 | 200,000 | 14 | 1,500,000 |
| 5 | 278,000 | 15 | 1,690,000 |
| 6 | 367,000 | 16 | 1,885,000 |
| 7 | 467,000 | 17 | 2,085,000 |
| 8 | 578,000 | 18 | 2,290,000 |
| 9 | 700,000 | 19 | 2,500,000 |

`totalBet >= nextLevelBet` 時升級。差距 = `nextLevelBet - totalBet`。

**5.2 `badgeIndex`：每 50 級一階**

| `badgeIndex` | `level` |
|---|---|
| 0 | 0–50 |
| 1 | 51–100 |
| 2 | 101–150 |
| 3 | 151–200 |
| 4 | 201– |

`badgeIndex` 與 `level` 是同一件事的兩種寫法，不可並列當特徵。

**5.3 `reward`：等級獎勵的 JSON 陣列**

每個元素是一段 JSON 字串，pandas 端用 `json.loads` 解析：

```json
{"upperTime":{"$date":1793664685657},"level":5,"cashReward":{"$numberLong":"200"},
 "badgeIndex":0,"type":"CASH","expiredTime":{"$date":1796256685657},"status":"UNCLAIMED"}
```

| 鍵 | 意義 |
|---|---|
| `level` | 達成獎勵的等級（觀察到 5、10） |
| `type`／`cashReward` | 獎勵類型與金額（觀察到 `CASH` 200、500） |
| `upperTime` | 達到該等級的時間（epoch 毫秒，UTC−4） |
| `expiredTime` | 領取期限，恆為 `upperTime + 30 天` |
| `status` | 領取狀態（觀察到 `UNCLAIMED`） |

**5.4 衍生欄位命名**

| 名稱 | 定義 |
|---|---|
| `player` | `memberAccount` |
| `lv_start`／`lv_end` | 期間內第一／最後一個版本的 `level` |
| `lv_gain` | `lv_end - lv_start` |
| `total_bet_start`／`total_bet_end` | 期間內第一／最後一個版本的 `totalBet` |
| `last_game` | 期間內最後一個版本的 `gameID` |
| `games` | 期間內版本出現過的 `gameID` 集合 |
| `game_id` | `gameID` 轉**字串**（SQL `toString(gameID)`） |
| `level_band` | 等級分組，邊界寫在設定檔，跨分析沿用同一組 |

---

## 6. 分析口徑

**6.1 等級是綜合等級，不分遊戲**

- 一位玩家在一個 `agentAccount × currency` 底下只有一份文件、一個等級，任何遊戲的下注都
  累積到同一個 `totalBet`；換遊戲時 `level`／`totalBet` 不歸零（實測 10,571 次換遊戲，
  下降比例 0%）。單一文件的版本裡最多出現 23 種 `gameID`。
- 所以**沒有「某遊戲的等級」**。看「各遊戲的等級分布」時，意思只能是
  「在該遊戲有活動的玩家，他們的綜合等級分布」，而且要先講清楚：
  - 玩家怎麼歸屬到遊戲：期間內版本出現過該 `gameID`（一位玩家可算進多款遊戲），
    或只看 `last_game`（一人一款，但偏向玩家最後玩的遊戲）。
  - 等級取哪個時點：期間結束時的 `lv_end`，或玩家在該遊戲最後一版時的等級。
- 版本裡的 `gameID` 只能說明「有在這款遊戲累積到下注」，不能換算成該遊戲的碼量；
  各遊戲碼量要回 `bet_records` 算。
- **版本的 `gameID` 不是完整的遊玩清單**（見 6.2）：用版本判斷「玩家有沒有玩這款」會漏人。
  2026-10-05 與 10-12 兩週，標籤表在 22060／22064／22071 有下注的玩家，只有 74–80%
  在等級表該遊戲有版本；漏掉的玩家有文件，只是版本沒記到這款，而且在該遊戲的手數偏低
  （中位數 63 局，有記到的是 119 局）。要完整的「玩家 × 遊戲」名單，改用 `bet_records`
  或標籤表。
- **任意時點的等級要重建，不要找最近的版本**：版本稀疏時，最近的版本可能離目標時點好幾天。
  用 `totalBet(t) = totalBet(錨點版本) − 週內累積下注(錨點) + 週內累積下注(t)` 重建，
  累積下注取自 `bet_records`（分鐘粒度），再以 5.1 的門檻換成等級（已跨過的門檻數）。
  2026-10-05 單日驗證：用另一個版本檢驗，重建後的等級與實際一致 99.0%；
  本專案的取數見 `data_loader/level_loader.py`（等級版本）與 `data_loader/bet_minute_loader.py`（全遊戲分鐘下注）。

**6.2 版本列**

- 玩家數、平均等級一律先聚合到 `id`；用版本列直接算會讓活躍玩家被重複計數。
- **寫版本的頻率依期間不同**：2026-12 遊玩中約每 10 秒一版；2026-10 很稀疏，例如連續玩
  約 2.5 小時、64 款遊戲只留下 2 個版本，5 天約 2,400 局只有 5 個版本（單日版本列約
  107 萬，12 月約 1,600 萬）。版本數不能當成局數或活躍度，跨期間比較版本數也沒有意義。
- 版本出現時的 `level`／`totalBet` 都是準的（累積值）；不準的只有「兩版之間玩了哪些遊戲」。

**6.3 時間範圍**

- 活躍玩家要濾 `modifyTime`，見第 3 節；濾 `createTime` 只會拿到新進玩家，
  等級分布會嚴重偏低。
- 資料從 2026-03-30 開始建檔（`FCTCG3001`／PHP），較早就在玩的玩家，第一版的等級
  可能不是 0；看升級歷程前先確認起點。

---

## 7. 與其他表串接

**`tableau.bet_records`**：另開 `DatabaseManager('tableau')`，注單端規則見 `bet-records.md`。

- **玩家 key**：`memberAccount` ＝ `bet_records.member_account`。格式不一致時 join 會安靜地對到 0 筆、
  看起來像「玩家沒有等級」：每次都把「直接比對」與「去掉 `{agentCode}-` 前綴」各算一次命中率，
  取高的那把，並把命中率印出來。
- **商戶 key**：`agentAccount` ＝ `bet_records.agent_account`；注單表的必濾欄位仍是
  `agent_code`（`TCG`）。
- **遊戲 key**：`toString(gameID)` 對 `bet_records.game_id`（String）。
- **時間對齊**：等級表時間 + 4 小時 ＝ `create_at`（見第 2 節）。
- **金額**：`totalBet` 的增量 ＝ 同期間注單 `bet_points` 加總，單位相同，不用換算。


---

## 8. 待確認事項

需要以下答案的分析，先停下來問使用者：

1. 等級獎勵的完整規則：是否每 5 級一次、各級的金額與類型。
2. `reward.status` 除了 `UNCLAIMED` 還有哪些值、領取後是否會改寫。
3. 寫版本的觸發條件，以及從哪天起變成遊玩中約每 10 秒一版（2026-10 稀疏、2026-12 密集）。
4. 等級是否有上限、`badgeIndex` 4 之後的規則。
5. 2026-03-30 建檔前就存在的玩家，起始等級是怎麼給的。

---

## 9. 檢查清單（共用項目見 `sql.md`）

- [ ] 沒有依賴 `FINAL` 去重？有 `GROUP BY id` ＋ `argMax(…, modifyTime)`？
- [ ] 欄位用短名逐一列出？
- [ ] 有濾 `agentAccount`（下層代理代碼，不是 `TCG`）＋ `currency` ＋ 時間半開區間？
- [ ] 活躍玩家濾 `modifyTime`，新進玩家濾 `createTime`，沒有用錯？
- [ ] 時間當成 UTC−4？和注單比對時加了 4 小時？
- [ ] 沒有把 `gameID` 當成等級所屬的遊戲？各遊戲分布有寫明歸屬方式與等級時點？
- [ ] 用版本的 `gameID` 判斷玩家有沒有玩某款時，有印出對 `bet_records`／標籤的涵蓋率？
- [ ] 玩家數、平均等級是在 `id` 粒度算的，不是版本列？
- [ ] `gameID` 串注單時有轉字串？
- [ ] 快取檔名照第 3 節的格式？
