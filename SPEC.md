# 體感模組決策樹：架構規格

> 輸入：`tableau.bet_records` 逐筆注單（含 `game_version`）＋ `dwt_player_game_tag_wi_test` 週標籤，皆用已落地的快取。
> 本文件只定義架構、資料流、特徵算法與驗收標準，不含程式碼。

---

## 0. 實作規則

- 第 10、11 節尚未實作；其他各節都有第 13 節的對應測試。
- 可調參數放 `config.yaml`（第 3 節）；決策樹要放進 X 的欄位放 `model.yaml`（第 8 節）；0.1 的常數寫成程式中的具名常數。
- 只讀快取，本專案不新增連 DB 的程式。bet_records 以 polars 逐日檔讀取；標籤讀 `tag_loader` 落地的快取；玩家等級讀 `level_loader --per-level` 的等級區間檔；上週是否用卡牌讀 `tmp_tagger` 由注單快取產生的週檔。
- 特徵只能用開獎前已知的資訊（6.1）。
- 逐手狀態與 Y 必須在完整逐手序列上算完，之後才能挑決策點、加權；之後只能篩選列或附加欄位，不得平移或重算（5.0）。
- 不計算模組賠率表，模組 RTP 只用設計值；不使用現有分派規則。
- 待確認事項與目前狀態記在本機的 `STATUS.md`（不在 repo）；定案前照本文件的現行做法。
- Python 3.11、polars、scikit-learn、pyyaml、pyarrow；固定隨機種子。`feel_trainer` 只寫資料檔（JSON／parquet），不產生頁面；給人看的頁面與交付檔由本機的 `reporter/` 讀這些資料檔產生（不在 repo）。

### 0.1 定義

| 項目 | 定義 |
|---|---|
| 時區 | 美東 `America/New_York`（自動處理夏令／冬令）。各來源的時區：注單 `create_at` 為 UTC、週標籤以 UTC 換週、玩家等級表為固定 UTC−4（不隨冬令改變，`level_loader` 落地時已換成 UTC）；讀入後一律換成美東，切日、切週、報告與交付都用美東 |
| 玩家鍵／排序 | `member_account`；依 `member_account`、`create_at` 穩定排序（同秒保留檔內 `id` 順序） |
| 付費手 | `bet_points > 0` |
| 免費局／Jackpot | `bet_points = 0`，併入同玩家前一個付費手 |
| BUY 手 | `game_mode = 19`；與一般付費手一樣計算，另以 `SY_isBuyFeature` 標示 |
| 含 FreeGame 的手 | 付費手 `game_mode` 位元 2（Free）：3 = 一般手中 FreeGame、19 = BUY（必含）；是當手開獎結果，只用來算當手之前的 `GP_dailyRate_FREE_GAME` |
| 金額單位 | `bet_points`、`prize`、`points`、`last_points` 是實際金額 × 100 的原始值，全程沒有除回去；金額特徵（`SY_bet`、`SY_balance`、`SY_first_balance`、`GP_lastBet`、`GP_dailyBetMax`、`GP_dailyPeakBalance`、`GP_dailyLowBalance`）與決策樹門檻同單位（÷ 100 才是 PHP），比值類特徵不受影響。暫無匯率計算需求：只讀 `data.currency` 一種幣別，金額不換算 |
| 倍數區間（`prize / bet`） | NO_WIN：0；TINY：0–1；SMALL：1–7；MEDIUM：7–30；BIG：≥ 30（左閉右開） |
| 水池週期 | 日：美東 0 點重置（與遊戲端 gamePotSave 一致） |
| 決策點 | 每個 session 第 0、20、40… 手；Y 窗口 = 之後 20 手，不重疊 |
| `agent_code`／`currency`／`game_id` | 商戶／幣別／遊戲代號，名稱同注單與週標籤的欄位；`config.yaml` 的 `data.agent_code`、`currency`、`game_id`（目前 TCG、PHP、22071），決定快取與輸出的資料夾（`paths.py`）；只讀該幣別的注單 |
| 每份資料只存一份 | 注單與標籤快取的資料夾不含日期，延伸期間只補抓缺的日子；dataset 依 `session_date` 一天一檔，所有 run 共用，build 只建還沒有（或已過期）的日子；分桶是 build 中的暫存，結束即刪 |
| 訓練期間／驗證期間 | 時間外驗證：session 起點落在 `train_start`～`train_end` 的決策點訓練決策樹，`valid_start`～`valid_end`（須晚於 `train_end`，中間可以空幾天）的決策點評估 AUC 與葉子 × arm。同一玩家可同時出現在訓練與驗證，同一個 session 不會 |
| 決策點歸屬日 | session 起點的美東日期（`session_date`）。跨午夜的 session 整段歸起點那天，所以訓練與驗證交界的 session 歸訓練。午夜後決策點的日水池特徵仍依遊戲端 0 點重置 |
| 輸出路徑 `{run}` | `output` 底下的 `{agent_code}_{currency}_{game_id}/train_{起}-{迄}_valid_{起}[-{迄}]/`（驗證只有一天時只寫一個日期），例如 `TCG_PHP_22071/train_20260928-20261011_valid_20261012-20261018/`；給人看的成果放 `result/train_…/`（不分商戶；底下 `fast_slow/` = 快層＋慢層的實驗頁、`fast/` = 本機 `fast_tagger/` 的快層分層頁、`deliver/` = 交付檔） |
| dataset 欄位順序 | 索引（`member_account`、`spin_ts`、`session_date`、`session_id`、`session_spin_idx`、`week_index`）→ 遊戲版本（`game_version`、`arm`、`arm_ratio`）→ 快層 `GP_` → 快層 `SY_` → 快層 `NGP_` → 慢層 `TAG_` → 分群 `SEG_` → Y／權重（`churnNext20`、`w_cap`）。`session_id` = `session_date` 的 yyyymmdd × 1000 ＋ 該玩家當天第幾個 session |

---

## 1. 目標與資料

### 1.1 目標

1. 由 bet_records 建立逐手序列，在決策點算出快層特徵（第 6 節），加入慢層標籤（第 7 節）。
2. 訓練流失風險決策樹，Y = 20 手內是否離場；依實驗清單（切分 × TAG_ 組合，共 8 組，第 2 節）各訓練一次（第 8 節）。
3. 每個葉子校正玩家狀態後比較各版本的留存率，選出模組（第 9、10 節）。
4. 離線評估新策略相對現況的留存，並比較各實驗（第 11 節）。

### 1.2 資料

| 資料 | 快取 | 範圍 |
|---|---|---|
| bet_records | `data/bet_records/bet_records_TCG_22071_tz+0/`（UTC 日檔） | UTC 2026-08-01 起，逐日累積 |
| 週標籤 | `data/tags/dwt_player_game_tag_wi_test_TCG_PHP_22071_lag1w_asof/`（每個套用週一檔） | 標籤表最早是 2026-03-02 那週，所有玩家 |
| 上週是否用卡牌 | `data/tags/card_lastweek_TCG_PHP_22071.parquet`／`.json`（`tmp_tagger/card.py` 由注單快取產生） | 前一週整週在注單快取內的套用週 |
| 玩家等級 | `data/level/` 中 `config.yaml` `data.level_file` 指定的「玩家 × 等級」區間檔（`data_loader/level_loader.py --per-level`） | 檔名的當地日期間（UTC−4） |

---

## 2. 專案結構與命令

```
gaming_experience/
├── SPEC.md
├── CLAUDE.md                         # Claude Code 的專案指引：文件分工、工作原則
├── README.md                         # 指令與結果位置速查
├── run_experiments.sh                # 一次跑完實驗（run --clean → evaluate；有 reporter/ 時再產生頁面）
├── db_manager.py                     # DB 連線
├── data_loader/                      # 抓資料：唯一連 DB 的程式，寫入 data/
│   ├── bet_records_loader.py         # 22071 注單逐筆（UTC 日檔）
│   ├── tag_loader.py                 # 週標籤
│   ├── level_loader.py               # 玩家等級表：每個當地日（UTC−4）× 玩家的第一版／最後一版、等級門檻；--intervals 產生等級區間表
│   └── bet_minute_loader.py          # 全部遊戲的玩家 × 分鐘付費下注（UTC 日檔；重建等級用）
├── tmp_tagger/                       # 週標籤表還沒有的標籤，暫時由注單快取補（正式標籤表有了就移除）
│   ├── card.py                       # 上週是否用卡牌 → data/tags/card_lastweek_…（第 7 節 TAG_card）
│   └── tests/
├── data/                             # 原始快取（刪了要重抓）
│   ├── bet_records/
│   ├── tags/                         # 週標籤快取；card_lastweek_…（tmp_tagger 產生）
│   ├── level/                        # SlotLevelPool_level_…（玩家 × 等級：上一級最後時間、本級最後／最早時間）、level_thresholds_…
│   └── reference/                    # example_gamePotSave.json
├── feel_trainer/                      # 程式與設定，不放產出
│   ├── cli.py                        # 指令入口（python -m feel_trainer.cli）
│   ├── paths.py                      # 所有路徑集中定義
│   ├── config/
│   │   ├── config.yaml
│   │   └── model.yaml                # 共用的 X（fast、tags、categories、missing）＋ 兩套實驗清單（experiments_fast_slow；本機 fast_tagger 的 fast_splits、experiments_fast）（第 8 節）
│   ├── pipeline/                     # 建資料集（build）
│   │   ├── data.py                   # 第一段：日檔 → 分桶（暫存）
│   │   ├── build.py                  # 第二段：逐手序列、狀態、Y、決策點、特徵 → 逐日 dataset
│   │   ├── store.py                  # 逐日 dataset：指紋、缺／過期的判斷、讀取
│   │   └── report.py                 # build 報告
│   ├── modeling/
│   │   └── model.py                  # 第 8 節：決策樹（run）
│   ├── evaluation/                   # 第 9 節：葉子 × arm 評估（evaluate）
│   │   ├── propensity.py             # 9.1：傾向分數、結果模型
│   │   ├── leaf_eval.py              # 9.1–9.2：共同範圍、葉子內校準、加權留存率、bootstrap、最高留存 arm
│   │   ├── merge.py                  # 合併無法比較的葉子、合併相近建議
│   │   ├── five.py                   # 9.4：五個體感補位
│   │   ├── labels.py                 # 信心與版本的名稱（無法比較、維持現狀、版本簡稱）
│   │   ├── bundle.py                 # 評估結果（evaluation/）的寫入與讀取
│   │   ├── compare.py                # 8.2：實驗比較 summary.json
│   │   └── evaluate.py               # 主流程：每個實驗一份評估結果
│   └── tests/
├── data_modeling/{agent_code}_{currency}_{game_id}/   # 建模樣本：build 從 data/ 算出（可重跑產生）
│   ├── dataset/                      # 逐日 dataset，所有 run 共用
│   │   ├── {日期}.parquet            # session_date = 該日的決策點
│   │   ├── {日期}.json               # 指紋、列數、產生它的 build、逐日統計
│   │   └── builds/{build_id}.json    # 一次 build：讀取範圍、R1–R7、用到的注單日檔與標籤週
│   └── _build_tmp/                   # build 中的暫存（結束即刪）
├── output/{agent_code}_{currency}_{game_id}/      # 各 run 的模型與評估（可重跑產生）
│   └── train_…_valid_…/              # = output/{run}/
│       ├── model/{split}/tag_{tags}/ # tree_rules.json、valid_predictions.parquet、leaf_confidence.json、five_feelings*.json、evaluation/
│       ├── summary.json              # 實驗比較：AUC ＋ 信心（8.2）
│       └── state_debug/              # build 時隨機 5 位玩家的完整逐手狀態
├── result/train_…_valid_…/           # 給人看的成果（不分 key；名稱 = {run} 去掉 key）
│   ├── build/                        # data_quality_report.md、build_report.md（dataset 層級，兩組實驗共用）
│   ├── fast_slow/                    # 快層＋慢層的實驗頁（本機 reporter/）
│   ├── fast/                         # 快層分層（本機 fast_tagger/）的頁面
│   └── deliver/                      # 交付檔：每個實驗一個資料夾（V2實驗{編號}_…），加上共用的 pick_arm.py、tag_data、特徵計算說明
├── result/analysis/                  # 臨時分析的圖、表與程式（手動執行，與 run 無關；不封存）
├── delete/                           # 不再使用的檔案，保留原本的路徑（本機，不在 repo）
└── release/{agent_code}_{currency}_{game_id}/{封存日}_{run}/   # 上線版本封存（本機，不在 repo；封存後不動）
    ├── README.md                     # 識別資訊（commit、build_id、dataset 簽章）、重現步驟、驗證紀錄
    ├── SHA256SUMS                    # 全部檔案的指紋
    ├── env/                          # Python 版本、套件清單、Chrome 版本、git commit 與未 commit 的檔案
    └── project/                      # 可直接重跑的專案：程式（含 reporter/）、注單與標籤的 manifest、交付補值用的標籤週、
                                      #   本 run 的逐日 dataset 與 build 紀錄、output/{run}、result 的本 run 資料夾（含交付檔）
```

上線版本切在逐日 dataset 封存：dataset 之前依賴資料庫（可能重抓、標籤表會補），之後由程式、設定、環境決定。原始注單不封存，只存 manifest（列數），重抓後列數相符才是同一份資料。

頁面（`result/train_…/fast_slow/summary.html`、每個實驗一頁）與交付檔（`result/train_…/deliver/`；共用的 `pick_arm.py`、tag_data、特徵計算說明也在這裡）由本機的 `reporter/` 產生，說明在 `reporter/README.md`。指令（抓資料、build、run、evaluate、compare）與參數見 `README.md`。

`model.yaml` 的 `fast_splits`、`experiments_fast`（快層欄位依分位數分層、各層各建一棵樹的實驗）`feel_trainer` 不讀，由本機的 `fast_tagger/` 執行，輸出在 `output/{agent_code}_{currency}_{game_id}/fast_tags/train_…/`，頁面在 `result/train_…/fast/`，說明在 `fast_tagger/README.md`。

- 所有實驗共用同一份逐日 dataset，結果可直接比較。
- 實驗 = split × tags，清單與順序在 `model.yaml` 的 `experiments_fast_slow`（實驗比較依此排序）：

| # | split | TAG_ | 目的 |
|---|---|---|---|
| 1 | all | 無 | 基準：不分群、只用快層 |
| 2 | all | lifecycle | 生命週期當特徵 |
| 3 | all | value | 價值當特徵 |
| 4 | all | lifecycle＋value | 生命週期與價值都當特徵（對照 #2、#3） |
| 5 | lifecycle | 無 | 依生命週期分群（對照 #2：分群 vs 當特徵） |
| 6 | lifecycle | value | 分群內再加價值（對照 #5） |
| 7 | value | 無 | 依價值分群（對照 #3） |
| 8 | value | lifecycle | 分群內再加生命週期（對照 #7） |

- 分群用的標籤不再放進同一個實驗的 X（群內為常數，放了也會被移除，只會影響沿用 all 的小群）。

**測試規則**：

- 訓練期間兩週，驗證期間只用下一週（一個訓練期間只驗證一週，不另跑其他驗證週）；日期以 `config.yaml` 的 `data` 為準，都在 2026-09-01 之後（`_1` 的發放比例在 09-01 03:00 UTC 改變，不跨這個時間點）。
- 只跑 `model.yaml` 的實驗（`bash run_experiments.sh`），每個實驗都跑完整的第 9 節（含 9.4 的兩種補位）。
- 生命週期的流失併入回流（第 7 節）。
- 不再使用的檔案移到專案根目錄的 `delete/`，保留原本的路徑（只移動不刪除）。

---

## 3. `config.yaml`

設定值與逐項說明以 `feel_trainer/config/config.yaml` 為準，這裡只列各區塊的用途：

| 區塊 | 內容 | 相關章節 | 改了要重跑 |
|---|---|---|---|
| `seed` | 隨機種子 | — | run |
| `data` | `agent_code`／`currency`／`game_id`、訓練期間、驗證期間、`pre_hours`、`post_hours` | 0.1、5.1、5.3 | build |
| `compute` | 分桶數、worker 數（只影響速度與記憶體） | 5.0 | — |
| `modules` | `version_map`、模組設計值、基準、可上線模組 | 第 4、10 節 | build |
| `labels` | session 間隔、Y 窗口、回訪時間、`arm_dominance` | 5.3、5.4 | build |
| `weighting` | `player_day_cap` | 5.5 | build |
| `features` | 旗標門檻 `derived`（`GP_flag_dryLong`） | 6.3 | build |
| `splits` | 一棵樹的訓練樣本下限、指定建模的群 | 8.1 | run |
| `regroup` | 讀入 dataset 時併類別（目前流失併入回流）；`TAG_` 與對應的 `SEG_` 一起改 | 7、8.1 | run |
| `tree` | `max_depth`、`min_samples_leaf`、`min_impurity_decrease` | 第 8 節 | run |
| `leaf_eval` | 共同範圍、校準、平衡與合併的門檻、bootstrap 次數 | 9.1、9.2 | evaluate |
| `five_feelings`、`five_feelings_2` | 五個體感補位（後者覆蓋前者，產生「五個體感2」） | 9.4 | evaluate |

`config.yaml` 須滿足 `train_start` ≤ `train_end` < `valid_start` ≤ `valid_end`。

---

## 4. 模組

| 代碼 | 名稱 | 波動度 | 倍率 | RTP | 資料來源（原版本） | 目的（只供解讀） |
|---|---|---|---|---|---|---|
| M1 | 保護傘 | 中 | 中 | 高 | 保護傘 | 玩家撐得住 |
| M2 | 標準 | 中 | 中 | 中 | 原模組（基準） | — |
| M3 | 冷卻 | 中 | 中 | 低 | 無 | 剛中大獎、RTP 過高 |
| M4 | 驚喜 | 中 | 高 | 高 | 高倍數 | 回流、挽回、長期無大獎 |
| M5 | 高倍數 | 高 | 高 | 中 | 高倍數 | 大額下注 |
| M6 | 高波動 | 高 | 中 | 中 | 深模組 | 活躍、偏好風險 |
| M7 | 極限 | 高 | 高 | 低 | 無 | 高風險、高價值 |

- 離線資料只觀察得到原版本，因此評估單位 arm = 原版本（保護傘、原模組、高倍數、深模組），由 `game_version` 經 `version_map` 對應。
- 原版本與對應模組視為同一設計；高倍數同時對應 M4、M5，兩者共用 `uplift`、並列。
- M3、M7 沒有資料，列為 `untested_modules`。arm 不放入 X。
- `version_map` 未填完時：build 加 `--provisional-arm` 以 `game_version` 暫代 arm（暫代模式），第 9 節只輸出最高留存 arm、不換算 M1–M7。

---

## 5. 計算流程

### 5.0 處理順序

```
build：本 run 的日子中，逐日 dataset 還沒有（或已過期）的，依連續區段分組；每段：

第一段 pipeline/data.py（逐日檔）
  R7 → 讀 9 欄 → R1–R4 → 轉美東 → 依玩家雜湊寫入分桶（暫存）

第二段 pipeline/build.py（逐桶，可平行）
  ⓪ 原始列統計（R8）      第 12 節
  ① 逐手序列              5.1
  ② 逐手狀態（水池）      5.2  ┐ 在完整序列上計算
  ③ session 與 Y          5.3  ┘
  ④ 抽決策點              5.4
  ⑤ 附加權重 w_cap        5.5
  ⑥ 計算特徵              第 6 節
  → 附加等級（6.6）、標籤（第 7 節）→ 依 session_date 一天一檔寫入逐日 dataset（store.py）→ 刪除暫存
```

錯誤做法：先挑決策點，再對剩下的列往後平移算 Y。此時「往後 20 列」是之後 20 個決策點，標籤會錯且不會報錯。

一天的決策點只由該日與前後固定的範圍決定（截尾以起點日為準、`session_id` 含日期），與一次 build 幾天無關，所以不同 run 可以共用同一天。

某天在下列情況視為過期、下次 build 自動重建；run／evaluate 遇到缺或過期的日子會停下、請先 build：

- build 相關設定（`data.pre_hours`、`post_hours`、`level_file`、`labels`、`weighting`、`features`、`modules.version_map`）或 `pipeline/data.py`、`build.py` 的內容改了（含註解）。
- 用到的注單日檔或標籤週重抓過（列數或最後 ETL 時間不同），或卡牌週檔該週的玩家數、列數不同（重跑 `tmp_tagger`）。
- 建置時注單快取尾端不足（R7 後段不足，該日有 session 因看不完 Y 被截掉），而現在的快取已經補上。快取沒有變長時重建結果相同，不算過期。

### 5.1 讀取與逐手序列

- 讀 9 欄：`id`、`member_account`、`create_at`、`bet_points`、`prize`、`points`、`last_points`、`game_version`、`game_mode`。`id` 只用於去重。
- build 一次讀完一段連續的日子（訓練期間與驗證期間中間空了幾天 → 兩段各讀一次，中間不讀）。
- 讀取範圍（美東）：區段第一天 00:00 − `pre_hours` 至最後一天 24:00 ＋ `post_hours` ＋ `return_window_hours`，換算 UTC 決定日檔。
- 範圍前檢查：讀取範圍起點前 `session_gap_minutes` 內，每位玩家最後一個付費手的時間，供 5.4 條件 4 使用。
- 分桶：玩家雜湊 → 桶號，只為平行處理。
- 每桶排序後，`bet_points = 0` 的列併入前一個付費手：`prize` 相加，出場 balance 取最後一列 `last_points`。

| 付費手欄位 | 算法 | 開獎前可知 |
|---|---|---|
| `spin_ts` | `create_at`（美東） | 是 |
| `bet` | `bet_points` | 是 |
| `balance_before` | `points` | 是 |
| `arm` | `game_version` 對應的原版本 | 是 |
| `is_buy` | `game_mode` 位元 16（付費手實測只有 1、3、19，等同 `game_mode = 19`） | 是 |
| `is_free` | `game_mode` 位元 2（Free） | 否（BUY 手除外） |
| `prize`、`outcome` | 合併後總贏分、倍數區間 | 否 |
| `balance_after` | 合併後最後一列 `last_points` | 否 |

### 5.2 逐手狀態

第 i 手的狀態只累計同一週期內、第 i − 1 手以前的付費手。

| 週期 | 分組 | 累計內容 |
|---|---|---|
| 日 | 玩家 × 美東日期 | 手數、各倍數區間次數、含 FreeGame 的手數、Σbet、Σprize、升注與降注次數、各手 `balance_before` 與 `balance_after` 的最高值 |
| session | 玩家 × session | 序號、第一手的 `balance_before`、連續 NO_WIN 手數、上一個非 BUY 手的 `bet` |
| 不分週期 | 玩家 | 上一個付費手的時間 |

### 5.3 Session 與 Y

- 與同玩家前一個付費手間隔 > 30 分鐘即切 session。
- 因決策間隔 = 窗口 = 20 手，只有 session 的最後一個決策點，窗口會含 session 結束：
  - `churnNext20` = 1：最後一個決策點，且下一個 session 晚於本 session 結束 + 24 小時（或沒有下一個）。
  - 其他 = 0；`retained` = 1 − `churnNext20`（評估時計算，dataset 不另存）。
- 截尾：session 在起點隔天 0 點 ＋ `post_hours` 之後才結束，或結束 + 24 小時超過快取終點（看不完 Y）時，整個 session 的決策點都不抽入（只刪最後一個會讓流失率偏低）。每天都用同一條規則。

### 5.4 抽決策點

只抽同時符合以下條件的決策點：

1. `session_spin_idx % 20 == 0`。
2. session 起點的美東日期（`session_date`）落在本次 build 的日子。
3. 未截尾。
4. session 起點完整：玩家在讀取範圍內第一手與範圍起點前最後一個付費手的間隔 > `session_gap_minutes`；否則範圍內第一個 session 的起點是被讀取範圍切出來的（`session_spin_idx`、`SY_first_balance` 會錯），整個 session 不抽。跨午夜的 session 不受此條件影響。
5. 窗口內主版本（手數最多的 arm）佔比 `arm_ratio` ≥ `arm_dominance`；樣本的 `arm` = 主版本。

報告列出：條件 4 排除的 session 數；符合條件 5 的比例，以及符合與不符合者的流失率、今日 RTP 比較。

### 5.5 玩家 × 日權重

- 全部決策點保留。每位玩家當天（歸屬日）有 n 個決策點，每筆權重 `w_cap` = min(1, `player_day_cap` ÷ n)。
- 一般玩家權重 1；重度玩家資料全留，但一天的總影響力最多等於 `player_day_cap` 筆。
- `w_cap` 用於決策樹、傾向分數、葉子評估與離線評估。

---

## 6. 快層特徵（`GP_`／`SY_`／`NGP_`）

### 6.1 原則

- 在決策點「下注後、開獎前」計算：可用 5.2 的狀態與當手 `spin_ts`、`bet`、`balance_before`、`is_buy`；不可用當手 `prize`、`balance_after`、`is_free`。
- dataset 的快層欄位 = `model.yaml` `fast` 列出的欄位，含註解掉、暫不放進 X 的（目前 `GP_dailyNoWin_x_spins`、`GP_flag_dryLong`、`GP_lastSpinGapSec`）；`model.yaml` 沒列的不產生。
- 前綴：`GP_` 水池（只用當手之前的手）、`SY_` 系統端狀態、`NGP_` 兩者組合。
- 水池特徵只用日週期的 count 與 mean；不使用前一個月。
- 除以 0 → 缺值；建模時依 `model.yaml` 的 `missing` 填補（第 8 節）。

### 6.2 日水池（9 項）

| 特徵 | 算法 |
|---|---|
| `GP_dailySpinCount` | 今日手數 |
| `GP_dailyRate_{NO_WIN, TINY_WIN, SMALL_WIN, MEDIUM_WIN, BIG_WIN}` | 今日各區間次數 ÷ 今日手數 |
| `GP_dailyRtp` | 今日 Σprize ÷ Σbet（現行分派依此切換版本，必須放入 X） |
| `GP_dailyMaxMultiplier` | 今日最大倍數：今日當手之前各手 prize ÷ bet 的最大值（BUY 手也算）；今日首手缺值 |
| `GP_dailyRate_FREE_GAME` | 今日含 FreeGame 的手數 ÷ 今日手數（不含當手；BUY 手也算） |

### 6.3 交互作用與多條件（2 項）

| 特徵 | 算法 |
|---|---|
| `GP_dailyNoWin_x_spins` | NO_WIN 比率 × log1p(今日手數) |
| `GP_flag_dryLong` | 今日手數 ≥ `dry_min_spins` 且 MEDIUM ＋ BIG 比率 = 0 → 1 |

旗標任一條件為缺值時記為 0。這些是特徵，不是分派規則。

### 6.4 非水池

| 特徵 | 算法 |
|---|---|
| `SY_bet` | 當手下注金額 |
| `SY_isBuyFeature` | 當手是否購買特色 |
| `SY_balance` | 當手下注前的 balance |
| `SY_balanceToBet` | `SY_balance` ÷ `SY_bet`（以當手下注額還能玩幾手） |
| `SY_first_balance` | 本 session 第一手下注前的 balance（整個 session 固定） |
| `NGP_dailyTotalWinToBet` | 今日到當手之前的 Σprize（遊戲端 gamePotSave `totalWin` 的日版本）÷ `SY_bet` |

### 6.5 上一手與今日注額

對應遊戲端 gamePot 可每手更新的欄位；都只用當手之前的手（間隔秒數用當手時間）。

| 特徵 | 算法 |
|---|---|
| `GP_noWinStreak` | 本 session 當手之前連續 NO_WIN 的手數（session 第一手 = 0）；BUY 手照常計入 |
| `GP_lastSpinGapSec` | 距同玩家上一個付費手的秒數，不因 session 或日期歸零；上限 `pre_hours`（超過或之前沒有付費手 → 上限）。上限等於讀取範圍往前多讀的長度，dataset 的手往前 `pre_hours` 內的付費手一定讀得到，一天的值與 build 一次建幾天無關 |
| `GP_lastBet` | 本 session 上一個非 BUY 手的 `bet`（BUY 手的下注額是購買價，不是注額檔位）；session 內之前沒有非 BUY 手 → 缺值 |
| `GP_dailyPeakBalance`、`GP_dailyLowBalance` | 今日最高／最低餘額：今日當手之前各手 `balance_before` 與 `balance_after`（之前各手已開獎）的最高／最低值；不含當手 `balance_before`；今日首手缺值 |
| `GP_dailyBetMax` | 今日當手之前非 BUY 手 `bet` 的最大值（BUY 手的下注額是購買價）；今日還沒有非 BUY 手 → 缺值 |
| `GP_dailyBetUpCount`、`GP_dailyBetDownCount` | 今日當手之前，非 BUY 手的 `bet` 比今日前一個非 BUY 手高／低的次數；當手這一次的升降不算（可由 `SY_bet` 與 `GP_lastBet` 看出） |

### 6.6 玩家等級

| 特徵 | 算法 |
|---|---|
| `SY_slotLevel` | 當手時間 t 落在「玩家 × 等級」區間 (上一級最後出現, 本級最後出現] 的那一級，即最後出現 ≥ t 的最低一級；t 晚於最高一級的最後出現 → 最高一級；等級表沒有該玩家 → 缺值 |

- 區間檔是等級表在整段期間每位玩家每個等級最後出現的時間（UTC），build 合併各桶後依決策點附加。檔名的期間（當地日，含頭尾）要涵蓋每個 build 日與隔天，否則 build 在讀注單前停下。
- 限制：等級表只在玩家有動作時記錄，升級到第一次被記錄之間有空窗（實測約 1/4 的下注落在空窗）；用「最後出現」切，空窗中的下注會拿到之後才記錄到的等級，而之後有沒有被記錄取決於玩家有沒有繼續玩，和 Y 相關。改用「最早出現」（區間檔的 `first_utc`）可避免，但會把升級前的下注判成較低等級。

---

## 7. 慢層標籤

| `model.yaml` tags | 加入 X 的欄位 |
|---|---|
| `none` | 無 |
| `lifecycle` | `TAG_lifecycle`：一般、新手、下滑、活躍、回流（流失併入回流） |
| `value` | `TAG_value_combined`：本週無下注、低、中、高、手數過低、無紀錄（one-hot 只取低／中／高） |
| `lifecycle_value` | 以上兩欄 |
| `card` | `TAG_card`：決策週 W 的前一週（W − 1，美東週一～週日）有卡牌局 → 1，否則 0 |
| `all` | `TAG_lifecycle`、`TAG_value_combined`、`TAG_card`，以及週標籤表其他 6 個類別標籤：`TAG_bet_points`（總下注額）、`TAG_avg_bet_points`（平均下注額）、`TAG_bet_counts`（下注手數）、`TAG_fund_level`（資金水位）、`TAG_buy_feature`（購買特色）、`TAG_bet_intensity`（下注強度） |

- 決策點所在美東週為 W，取該玩家 `week_index` < W 的**最新一筆**（含補零列）。
- 標籤表的週以 UTC 週一 0 點換週，比美東早 4 小時（冬令 5 小時）：W − 1 週的標籤在美東 W 週開始前就已截止，不會用到 W 週的資料；美東週日最後 4～5 小時的下注算進標籤表的下一週，只在這段時間才開始玩的玩家會是無紀錄。
- 完全沒有紀錄 → `TAG_lifecycle` = 新手、`TAG_value_combined` 與其他 6 個類別標籤 = 無紀錄。
- 流失併入回流：dataset 與 build 報告保留原本六類；run、evaluate 讀入時依 `config.yaml` 的 `regroup` 把 `TAG_lifecycle` 與 `SEG_lifecycle` 的流失改成回流，X、傾向分數、分群都只看到五類。改 `regroup` 不用重新 build，要重跑 run。
- 只讀 `member_account`、`week_index`、`is_zero_fill`、`lifecycle_tag`、`value_combined_tag`，以及 `bet_points_tag`、`avg_bet_points_tag`、`bet_counts_tag`、`fund_level_tag`、`buy_feature_tag`、`bet_intensity_tag`（各對應上表的 `TAG_` 欄位，類別照標籤表，不併類；one-hot 依訓練資料出現的全部類別）。週標籤表其他類別欄位在所有週都是空值，不讀。
- `TAG_card` 不在週標籤表，暫由 `tmp_tagger/card.py` 從注單快取補：卡牌局 = `game_version` 以 `{game_id}_card` 開頭、`bet_points` = 0 的列，依美東時間歸週；只有 W − 1 週整週在注單快取內的套用週才寫入週檔（manifest 的 `apply_weeks`），build 遇到不在其中的週會停下，不把沒出現的玩家判為 0。
- 寫入 dataset 的欄位：`TAG_lifecycle`、`TAG_value_combined`、`TAG_card` 與其他 6 個類別標籤（X），以及 `TAG_source`（W-1／更早／無紀錄）、`TAG_week_index`（取到的那筆標籤的週；決策週 W 本身存為索引 `week_index`）、`TAG_is_zero_fill`。
- 報告列出：取到 W − 1 週、更早週、無紀錄的人數與流失率。

---

## 8. 流失風險決策樹

- 訓練期間訓練、驗證期間預測；`DecisionTreeClassifier`，不用 `class_weight`，`sample_weight` = `w_cap`，Y = `churnNext20`。超參數在 `config.yaml` 的 `tree`（all 樹與分群樹共用）；`min_impurity_decrease` 讓改善太小的切分不切。
- X 由 `model.yaml` 決定：`fast`（每個實驗都放）＋ `tags[實驗的 tags]`（不累加）。只能放 `GP_`／`SY_`／`NGP_`／`TAG_` 開頭的欄位；`arm`、`arm_ratio`（用到之後 20 手）、`SEG_`、Y、`w_cap`、索引放入會報錯。每個欄位寫成「欄位: 中文名稱」，中文名稱用在樹圖與規則。
- 編碼：數值缺值填 `missing.fill`（−1），`missing.add_isna` 為 true 時另加 `<欄位>_isna`；文字欄位依訓練資料的類別 one-hot（驗證期間未見過的類別 → 全 0）；訓練資料中為常數的欄移除。
- `model.yaml` 的 `categories` 限定文字欄位只對哪些類別做 one-hot，其他類別全為 0、不會單獨成為分支條件。目前 `TAG_value_combined: [低, 中, 高]`。
- 輸出 `output/{run}/model/{split}/tag_{tags}/`（供程式讀取）：`tree_rules.json`（節點的左右子節點、提問、訓練期間筆數與加權流失率；葉子規則；X 欄位、超參數、model.yaml 路徑與指紋、run 當時的 dataset 簽章與 `regroup`）、`valid_predictions.parquet`（驗證期間每筆的群、樹、葉子、預測流失機率）。
- `run --clean`（`run_experiments.sh` 預設）先清掉舊的實驗結果，避免殘留舊設定或已移出清單的實驗。
- 節點的提問（`tree_rules.json` 的 `text`）：數值「X ≤ t？」（左 = 是；整數欄位寫成整數）；門檻落在缺值填補值與最小觀測值之間 →「X 缺值？」；門檻落在最小與次小觀測值之間 →「X = 最小值？」；左分支含缺值時註明「含缺值」；one-hot、0／1 欄位 →「X = 類別？」「X = 1？」（左 = 否）。
- 葉子規則：同一欄位同方向只留最嚴格的門檻；數值欄位兩個方向都有時寫成區間「a < x ≤ b」。

### 8.1 三種切分

| split | 群 | 做法 |
|---|---|---|
| `all` | 1 群 | 一棵樹 |
| `lifecycle` | `SEG_lifecycle`（= `TAG_lifecycle`）五類：一般、新手、下滑、活躍、回流（流失併入回流，第 7 節） | 每群各自訓練樹、評估葉子 |
| `value` | `SEG_value`（= `TAG_value_combined`）只建模 `splits.groups.value` 列出的低、中、高 | 三群各自訓練樹、評估葉子；無紀錄、本週無下注、手數過低不建模、不評估 |

- 分群只用決策週 W 之前的標籤，不得用當日下注分群（上線時決策前就要知道）。
- 分群欄位在群內為常數，對應的 `TAG_` 特徵自動從 X 移除。
- 群的訓練期間樣本 < `min_segment_train_n` → 不訓練，沿用 `all` 的樹，仍納入驗證期間評估（`splits.groups` 列出的群也一樣）。all 樹本身也要達到這個門檻。
- 自建樹的群在驗證期間沒有決策點 → 該群不預測，其他群照常。
- 葉子編號加群名（例如 `新手/L3`）。

### 8.2 實驗比較（AUC ＋ 信心）

`run` 結束時（或 `compare`）讀所有已跑過的 `valid_predictions.parquet`，依 `model.yaml` 的 `experiments_fast_slow` 排序（清單外的附在最後並標示），輸出 `output/{run}/summary.json`（每個實驗的 AUC 與區間、與基準的差與判定、中高葉子佔比、共同樣本大小）；`evaluate` 結束時再重做一次，加入中高葉子佔比。不放留存率（避免被誤用）。

- 共同樣本：每個實驗都有預測的驗證期間決策點（value 只建模低／中／高 → 共同樣本 = 這三群），AUC 在同一批決策點上計算。
- **AUC**：以 `w_cap` 加權，只看分不分得出誰會離開。95% 區間與「與基準 all／無的差」用玩家層級 Poisson(1) bootstrap `bootstrap_reps` 次，所有實驗同一組重抽權重；差的 95% 區間不含 0 才寫「較佳／較差」，否則「無顯著差異」。
- **中高葉子佔比** = 信心中或高的葉子片數 ÷ 全部葉子片數（含低、無法比較、維持現狀），每片葉子一樣重、不看決策點多寡；另列各信心等級的片數。以合併相近建議後的葉子計算（9.2，不含 9.4 的補位）；尚未 evaluate（`leaf_confidence.json` 比預測舊）時不給。中、高 = 最佳版本平衡，建議可用；信心等級的定義見 9.2。
- AUC 看分不分得出誰會離開，信心看版本建議可不可信；兩者都高的實驗最值得採用。

---

## 9. 葉子 × arm 評估

只用驗證期間，排除 arm 不明（R4）的樣本。evaluate 只讀驗證期間的日子。

**開始前的檢查**：run 把 dataset 簽章（每天的 build 與列數）與 `regroup` 記進 `tree_rules.json`。任一實驗的簽章、`regroup`，或 X 欄位、缺值填補、one-hot 類別與現在不同 → 全部不評估，請先重跑 run；驗證期間預測有任何一筆在 dataset 找不到 → 中止（不靜默丟列）。

### 9.1 傾向分數、共同範圍與葉子內校準

只用資料，不用遊戲端的分派規則。

- **傾向分數** p(arm | x)：只配適一次、所有實驗共用；x = `model.yaml` 的快層特徵 ＋ 所有 `TAG_` 標籤（含分群用的標籤）；依玩家分 5 折交叉配適（每筆的機率來自沒看過這位玩家的模型）；`sample_weight` = `w_cap`。
- 模型（`leaf_eval.propensity_model`）：`logistic` = 多項式邏輯迴歸（預設；特徵截斷頭尾 1%、非負取 `log1p`、標準化，0／1 欄位不截斷、不取 log；數值缺值填中位數並加 `_isna`）；`gbm` = 梯度提升樹（數值保留原值與缺值）。實測 gbm 的權重較極端、有效樣本較少、信心較差，所以預設 logistic。
- **結果模型**：同樣只配適一次、依玩家 5 折交叉配適；每個 arm 一個邏輯迴歸（只用拿到該 arm 的決策點），用同一組共變數預測「拿到該 arm 時」的留存率 m_arm(x)。
- **共同範圍**：每片葉子挑要比較的 arm 組合 C；共同範圍 S = 葉子內「C 的每個 arm 傾向分數都 ≥ `overlap_min`」的決策點；C 的每個 arm 在 S 內都要 ≥ `min_n_per_arm` 筆。S 涵蓋葉子 ≥ `min_overlap_share` 的組合中挑 arm 最多的（同數量挑涵蓋最多）；都做不到 → 挑涵蓋最多的（信心最多「低」）；沒有任何兩個 arm 可行 → 不比較。目的：現行規則幾乎只給某個版本的狀態不拿來比，避免把「誰拿到」當成「版本效果」。
- 權重：S 內拿到比較 arm 的決策點 W = `w_cap` ÷ p(實際 arm)。
- **葉子內校準**（`leaf_eval.balance_calibration`）：傾向分數對全體配適，不保證每片葉子內平衡。S 內每個比較 arm（樣本 ≥ 20）以 W 為起點找最接近的權重（近似 entropy balancing），讓各共變數的加權平均與 S 相差 ≤ `balance_tolerance` 個標準差；比 W 更平衡才採用，對不齊時照實判未平衡。代價是權重不均、有效樣本（Kish：(ΣW)² ÷ ΣW²）變少、區間變寬。

### 9.2 每個葉子 × arm

| 欄位 | 算法 |
|---|---|
| `n`、原始留存率 | 共同範圍內的樣本數；整片葉子的 `w_cap` 加權留存率 |
| 加權留存率（DR） | S 內 m_arm 的 `w_cap` 加權平均 ＋ S 內拿到該 arm 者 (y − m_arm) 的校準權重平均（y = 1 − churnNext20） |
| `max_smd` | 加權後該 arm 與共同範圍 S 各共變數標準化平均差的最大值 |
| 樣本足夠／平衡 | 納入比較（arm ∈ C）；`max_smd` ≤ `smd_threshold` |
| `uplift`、`uplift_ci`（第 10 節用） | (基準流失率 − 該 arm 流失率) × 100；玩家層級 bootstrap 95% 區間。基準 arm 不合格時改用 `n` 最大的合格 arm 作臨時基準並標示 |

- **最高留存 arm**：每片葉子在比較 arm（C）中挑加權留存率最高者，與次高、與臨時基準（`n` 最大者）比較差距與 bootstrap 95% 區間。
- **信心**（平衡只看最高留存 arm）：高 = 平衡且顯著高於次高；中 = 平衡但不顯著；低 = 未平衡，或共同範圍不到葉子的 `min_overlap_share`；無法比較 = 比較 arm 不到兩個（不標最高留存 arm）；維持現狀 = 比較 arm 不到兩個，且最多的 arm 佔葉子決策點超過 `dominant_share`（沿用該版本）。未平衡時差距可能來自玩家狀態，不能當版本效果。
- **合併無法比較的葉子**：由下往上，某個節點的子節點中有無法比較的葉子 → 把該節點底下全部合併成一片葉子（名稱 = 涵蓋的原葉子編號，例如 `高/L3–L6`），重挑共同範圍並重算；重複到每片葉子都可比較，或已合併到根。維持現狀的葉子不合併。判斷只用各 arm 的樣本數與傾向分數（不看結果）。
- **合併相近建議**：接著由下往上，同一個上層節點底下的兩片葉子建議相同版本（高／中／低 → 最高留存 arm；維持現狀 → 最多的 arm；無法比較不併）就合併，可一路往上；建議不同但都不是高信心的，只在這棵樹仍超過 `similar_merge_over_leaves` 片時合併。合併後重算再合併，直到不再變化（最多 10 輪）。
- 兩種合併都只影響版本建議，決策樹與 AUC 不變。
- bootstrap：先聚合成「玩家 × 葉子 × arm」的加總（稀疏矩陣），每次給每位玩家一個 Poisson(1) 權重，以矩陣運算算完（W 固定）。
- 輸出（`output/{run}/model/{split}/tag_{tags}/`）：`leaf_confidence.json`（每片葉子的信心與合併對照，供 summary.json 算中高葉子佔比；`simple_nodes`、`simple_best` = 合併相近建議後的葉子節點與每片葉子的建議版本、信心、建議與次高版本的加權留存率）；`evaluation/`（三種葉子的葉子 × arm 統計、95% 區間、兩次合併的節點、補位結果；`evaluation/bundle.py`）。

### 9.3 驗收範例

一個葉子分兩個子狀態，以子狀態內 arm 佔比為傾向分數：

| 子狀態 | 佔葉子 | 保護傘（n，流失率） | 原模組 | 深模組 | 高倍數 |
|---|---|---|---|---|---|
| A | 40% | 1,600，32% | 100，40% | 100，38% | 2,200，30% |
| B | 60% | 400，20% | 400，28% | 700，24% | 4,500，22% |

預期（±0.1 個百分點）：保護傘 raw 29.6% / ipw 24.8%；原模組 30.4% / 32.8%；深模組 25.75% / 29.6%。
以原模組為基準：M1 `uplift` = 8.0、M6 `uplift` = 3.2。
DR 檢查（同一份資料）：結果模型給錯（常數）但傾向分數正確，或傾向分數給錯（均勻）但結果模型正確，加權留存率都等於上面的 ipw（雙重穩健）。

### 9.4 五個體感補位

目標：每個體感都至少是一條規則的建議，且整體留存最高（`config.yaml` 的 `five_feelings`；程式 `evaluation/five.py`）。

1. **有用到的版本**：以「合併相近建議」為準；高／中／低 → 最高留存 arm，維持現狀_X → X，無法比較不算；以整個實驗計（分群實驗的多棵樹合起來）。沒用到的版本 v 才補位。
2. **候選**：每片有建議（r）的葉子，可比區 O = 「v 與 r 的傾向分數都 ≥ `overlap_min`」。葉子內用深度 ≤ `sub_rule_depth` 的小樹描述 O（X = 該實驗決策樹的特徵與編碼，y = 是否在 O，`min_samples_leaf` = `min_n_per_arm`，`sample_weight` = `w_cap`；不看留存）。小樹每個節點（含根 = 整片葉子）中，v、r 在「節點 ∩ O」內各 ≥ `min_n_per_arm` 者，取 O 佔比最高（同佔比取筆數多）的當子規則；沒有 → 沒有可比區。
3. **比較**：子規則內，共同範圍 = O、比較組合固定 {v, r}，沿用 9.1–9.2 的權重、校準、DR 加權留存率、`max_smd` 與 bootstrap。差距 = r − v（百分點）；整體影響 = 子規則佔全部驗證決策點的比例（`w_cap` 加權）× 差距。
4. **挑位置**：差距點估計 ≤ `max_loss_pp`、且可比較比例（子規則內 O 的佔比）≥ `min_comparable_share` 的候選中（可比較比例太低時差距多半是選擇偏差），每個 v 一條（決策樹超過 `many_trees` 棵時 `placements_many_trees` 條、分在不同的樹）、每片葉子最多一個版本，以整數規劃先求補到的片數最多、再求整體影響總和最小。沒補滿時寫原因：沒有可比區／可比較比例都不到門檻／最小差距 x pp／可行的葉子已分給其他版本。
   - 4a. **每棵樹至少補幾片**（`min_per_tree` > 0）：目標依序為「每棵樹補到 `min_per_tree` 片」→「每個 v 補到上面的片數」→ 片數最少 → 整體影響最小。版本片數不設上限，每個（v, 樹）仍 ≤ 1 片、每片葉子 ≤ 1 個版本，門檻不變。補不到的樹寫原因，也寫進 `five_feelings.json` 的 `unfilled_trees`。
   - 4b. **一定要補到**（`force_coverage`）：門檻內補不到時，改用門檻外、有比出差距的候選；目標在「每個 v 補到片數」之後加「門檻外的片數最少」。選中的門檻外候選標「超過門檻」並寫超過哪些門檻（`five_feelings.json` 的 `outside`）。仍補不到只會是沒有可比區或葉子已分給其他版本。
   - 4c. **每棵樹都有每個版本**（`every_version_per_tree`）：改以每棵樹計，該樹的葉子沒建議到的版本都在該樹的葉子內補一片。一片葉子可依序補多個版本，後補的在扣掉前面子規則後的其餘部分重挖子規則（r 不變）。每棵樹窮舉每個 v 的位置與先後，依序取：補到的 v 最多 → 門檻外的片數最少 → 整體影響最小；不看 `placements_many_trees`、`min_per_tree`。`five_feelings.json` 加 `need`（每棵樹要補的版本）；`unplaced` 帶 `tree`，後補的 `placed` 帶 `after`（先補的版本）。
   - 4d. **4c 的差距上限**：差距點估計一律 ≤ `max_loss_pp`，`force_coverage` 只放寬可比較比例；只剩差距超過的候選時寫「最小差距 x.xx pp > 上限」。
   - 4e. **任何一群的預估局數都不能下降**（`no_spin_loss`）：每棵樹（一群玩家）補位的整體影響總和 ≤ 該樹建議規則的預估留存提升 `rule_gain_pp`（= Σ葉子 共同範圍內 `w_cap` 總和 ×（建議版本 − 實際的加權留存率），分母為全部驗證決策點的 `w_cap` 總和，與整體影響同尺度；為負時預算 = 0）。留存不降，局數就不降。整數規劃與 4c 的窮舉都受這個預算限制；因預算補不到時寫「補了會讓這群玩家的預估局數下降」。`five_feelings.json` 的 `no_spin_loss` 記每棵樹的 `rule_gain_pp`、`fill_impact_pp`、`net_pp`。
5. **輸出**：每個實驗都做兩種補位：「五個體感1」= `five_feelings`（每個版本在整個實驗至少出現一次）；「五個體感2」= `five_feelings` 再覆蓋 `five_feelings_2`（每棵樹都要有每個版本）。結果寫 `five_feelings.json`（五個體感2 為 `five_feelings_2.json`；`placed` 的 `rules` = 子規則的數值條件，完整精度）並存進 `evaluation/`。`summary.json`、`leaf_confidence.json` 不受影響。
6. **限制**：子規則的位置與挑選都在驗證期間，挑損失最小的候選會讓損失偏樂觀；子規則內 O 以外的決策點也給 v，但沒有證據（看可比較比例）。要在更多狀態評估少用的版本，需要遊戲端小比例隨機發放。

### 9.5 交付檔

交付檔（規則檔、走樹函式、標籤資料、報告）由本機的 `reporter/` 產生，說明在 `reporter/README.md`。`feel_trainer` 提供的欄位：`tree_rules.json` 內部節點的 `split`（X 欄位、類型、原欄位、類別、完整精度門檻）、`leaf_confidence.json` 的 `simple_nodes` 與 `simple_best`、`five_feelings*.json` 補位的 `rules`。

---

## 10. 策略表

尚未實作（需先填 `version_map` 才能換算 M1–M7）。

### 10.1 每個葉子的排序

1. 合格 arm 展開成模組（同一原版本對應的模組共用 `uplift`）；只保留可上線模組。目前不考慮 RTP 成本，只看留存。
2. 顯著 = `uplift_ci` 下限 > 0；M2 視為顯著、`uplift` = 0。
3. 排序：顯著模組依 `uplift` → M2 → 不顯著模組依 `uplift`；同一原版本對應的模組（M4、M5）並列。
4. 信心：高 = 第一名顯著且 `max_smd` 合格；中 = 第一名不顯著但樣本足夠；低 = 第一名未平衡、共同範圍不到 `min_overlap_share`，或用臨時基準。
5. 沒有資料的模組列為 `untested_modules`。
6. 單一版本葉子（合格 arm 只有一個）：不計 `uplift`，維持該 arm 對應模組，信心 = 低，標示 `single_arm`；報告列出這類葉子的數量與樣本佔比。

### 10.2 `choose_module(row, policy)`

1. 依 split 找出所屬的群（沿用 all 的群用 all 的策略），再找葉子。
2. 取該葉子排序清單的第一個模組。目前不考慮成本，不設 RTP 護欄。

輸出（每個 split）：`leaf_report.csv`、`policy.json`（群、葉子條件、排序清單、信心、`untested_modules`）。

---

## 11. 離線評估

尚未實作。

### 11.1 每個 split

用驗證期間：

1. π(x) = `choose_module`，換回 arm（M4、M5 → 高倍數）。
2. 預期留存（SNIPS）：V = Σ[1(arm = π) × W × retained] ÷ Σ[1(arm = π) × W]。
3. 與現況（以 `w_cap` 加權的平均 `retained`）比較：整體與每個葉子的 V、差距、bootstrap 95% 區間、覆蓋率、ESS = (ΣW)² ÷ ΣW²；ESS < `min_n_per_arm` 標示「評估不可靠」。
4. 另列：落在 `untested_modules` 的佔比、每 4 小時的差距。
5. 依價值、生命週期各分組列一次；另輸出下注額加權的留存（權重再乘當手 `SY_bet`）。

結果加進該實驗的評估結果：各葉子選定模組、離線評估、單一版本葉子。

### 11.2 實驗比較（策略）

輸出加進 `summary.json` 或另一份結果（實驗與順序同 8.2；實作時再與使用者確認呈現內容）：

| 表 | 內容 |
|---|---|
| 整體 | 各實驗的 V、差距、95% 區間、ESS、覆蓋率、`untested_modules` 佔比 |
| 差距 | 基準 all／無、同資訊 all、同 split 無標籤（同一次重抽計算） |
| 依群 | 每個生命週期群、價值群在各實驗下的 V |
| 下注額加權 | 以上三表的加權版 |
| 複雜度 | 群數、葉子總數、沿用 all 的群 |

只有差距區間不含 0 才寫「較佳」，否則寫「無顯著差異，建議用 all」。

---

## 12. 資料檢查與成本

| 代碼 | 檢查 | 判定 |
|---|---|---|
| R1 | manifest 對帳（只看 `data.currency` 的幣別） | 不符則中止 |
| R2 | 日檔內 `id` 重複 | 去重 |
| R3 | `last_points = points − bet_points + prize` 比例 | 只報告 |
| R4 | `game_version` 為空或不在 `version_map` 的比例與各版本手數 | > 1% 警告；這些樣本不進第 9–11 節 |
| R5 | 相鄰付費手 balance 不相接比例 | 只報告 |
| R6 | 找不到前一個付費手的免費局列 | 排除 |
| R7 | 快取是否涵蓋讀取範圍 | 前段（讀取範圍起點）或分析日不足 → 中止；只有後段不足 → 警告並截尾（快取補上後該日視為過期，5.0） |
| R8 | 建模前檢查：去重後的原始列依美東日期 × 付費手（`bet_points` > 0）／免費手（`bet_points` = 0，不併入付費手）× `game_version`，算 hit_rate（`prize` > 0 的列數 ÷ 列數）與 RTP（Σ`prize` ÷ Σ`bet_points`，只算付費手；免費手下注為 0，只列贏分）。報告分兩個角度：每日（每日 × 版本）與每個版本（本 run 全部日子），另列每日總局數（列數）與總下注 | 只報告，不設門檻 |

成本：第一段每次只載入一個日檔；第二段逐桶處理，逐手狀態不落地。實測（21 天、595 萬個決策點，48 桶、2 個 worker）：第一段約 30 秒、第二段約 85 秒。

---

## 13. 測試

### 13.1 `test_build.py`

**逐手序列**

- 付費手 bet 100、prize 0，之後兩筆免費局 prize 300、200 → 合併為 prize 500、SMALL_WIN。
- 倍數邊界：0 → NO_WIN；0.5 → TINY；1.0 → SMALL；7.0 → MEDIUM；30.0 → BIG。
- 同秒兩筆依檔內順序；免費局的 `game_version` 不影響合併後的 arm。
- R8：兩位玩家的付費手、免費手（含版本為空）、美東前一天 23:59 與隔天 00:01 的列 → 只算當天，各版本的列數、`prize` > 0 列數、Σbet、Σprize 與手算相同；分兩桶算再相加 = 一起算。報告的每日總局數與總下注、hit_rate、RTP 與手算相同，免費手不列 RTP、不出現警告。

**特徵**：一位玩家、同 session、同美東日、間隔 1 分鐘：

| 手 | 0 | 1 | 2 | 3 | 4 | 5 | 6（測試點） |
|---|---|---|---|---|---|---|---|
| bet | 100 | 100 | 100 | 100 | 100 | 100 | 200 |
| prize | 0 | 50 | 0 | 800 | 0 | 0 | 3,500 |
| balance_before | 10,000 | 9,900 | 9,850 | 9,750 | 10,450 | 10,350 | 10,250 |

第 6 手預期：

| 特徵 | 預期 | 特徵 | 預期 |
|---|---|---|---|
| `GP_dailySpinCount` | 6 | `SY_bet` | 200 |
| `GP_dailyRate_NO_WIN` | 0.6667 | `SY_isBuyFeature` | 0 |
| `GP_dailyRate_TINY_WIN` | 0.1667 | `SY_first_balance` | 10,000 |
| `GP_dailyRate_MEDIUM_WIN` | 0.1667 | `SY_balance` | 10,250 |
| `GP_dailyRate_BIG_WIN` | 0 | `SY_balanceToBet` | 51.25（10,250 ÷ 200） |
| `GP_dailyRtp` | 1.4167 | `NGP_dailyTotalWinToBet` | 4.25（850 ÷ 200） |
| `GP_dailyMaxMultiplier` | 8（第 3 手 800 ÷ 100） | `GP_dailyNoWin_x_spins` | 1.2973 |
| `GP_dailyRate_FREE_GAME` | 0 | `GP_flag_dryLong` | 0 |
| `GP_noWinStreak` | 2（第 4、5 手） | `GP_lastBet` | 100 |
| `GP_lastSpinGapSec` | 60 | `GP_dailyBetMax` | 100 |
| `GP_dailyPeakBalance` | 10,450（第 3 手開獎後） | `GP_dailyLowBalance` | 9,750（第 2 手開獎後） |
| `GP_dailyBetUpCount`、`GP_dailyBetDownCount` | 0、0 | | |

另外驗證：

- 預期表的欄位 = dataset 的全部快層欄位（`SY_slotLevel` 除外，合併後才附加）。
- 第 6 手 prize 改為 0 或 100,000 → 第 6 手特徵全部不變。
- 美東日界：UTC 03:59 與 04:01（8 月）兩手 → 第二手 `GP_dailySpinCount` = 0；1 月以 UTC 05:00 為界。
- 多條件：連續 120 手 NO_WIN → `GP_flag_dryLong` = 1。
- BUY 手：第 3 手改 `game_mode = 19` → 第 6 手水池特徵不變；第 3 手 `SY_isBuyFeature` = 1。
- FreeGame：第 3 手 `game_mode = 3` → 第 6 手 `GP_dailyRate_FREE_GAME` = 1/6、第 3 手 = 0；第 6 手（當手）`game_mode = 3` → 第 6 手特徵全部不變。
- 新 session 第一手 `balance_before` 8,000 → 該 session 各手 `SY_first_balance` = 8,000，`session_spin_idx` 從 0 起。
- 6.5：贏分 0、0、50、0、0、0、（隔 2 小時）0 → `GP_noWinStreak` 0、1、2、0、1、2、0。注額 100、BUY 5,000、300、200、（隔 100 分鐘）400 → `GP_lastBet` 缺、100、100、300、缺。間隔 2 分、120 分、7 小時 → `GP_lastSpinGapSec` 上限、120、7,200、上限（`pre_hours` 6）。美東 23:58 起四手（跨午夜仍同 session）→ `GP_dailyPeakBalance` 缺、1,000、缺、1,800，`GP_dailyLowBalance` 缺、900、缺、1,700；兩手之間儲值、當手餘額 5,000 → 第二手最高餘額仍是 1,000。倍數 0、5、BUY 20、0、0 → `GP_dailyMaxMultiplier` 缺、0、5、20、20。非 BUY 注額 100、200、200、100、（BUY）、300、300 → 升注 0、0、1、1、1、1、2，降注 0、0、0、0、1、1、1，`GP_dailyBetMax` 缺、100、200、200、200、200、300；當天第一手是 BUY → 下一手的 `GP_dailyBetMax` 仍缺值。
- 6.6：等級 3 最後出現 14:00、等級 5 最後出現 16:00（UTC）→ 09:00、14:00 為 3；14:01、20:00 為 5；等級表沒有的玩家 → 缺值；保持輸入順序。區間檔 `_20260901_20261027` 涵蓋 09-01～10-26 的 build 日，10-27、08-31 → 停下。

**Y 與決策點**

- 25 手後中斷 2 天：第 0 手 `churnNext20` = 0、第 20 手 = 1；中斷 2 小時：第 20 手 = 0。
- 50 手 session → 第 0、20、40 手三筆，只有第 40 手可能為 1。
- 窗口 17 手保護傘、3 手高倍數 → 抽入，arm = 保護傘；15 對 5 → 不抽入。
- session 結束 + 24 小時超過資料終點 → 整個 session 不抽入；資料夠長時三個決策點都抽入。當天 23:00 開始、隔天 12:30 才結束的 session → 不抽入（即使資料夠長）；11:30 結束 → 抽入。
- 同一天單獨建、或和前一天一起建 → 決策點與 `session_id` 完全相同；`session_id` = 20260818001、20260818002（前一天 23:50 開始的 session 歸 08-17）。各天的統計相加 = 整段統計。
- 前一天 23:50 開始、跨過午夜的 session 不出決策點（整段歸前一天）；當天 23:50 開始、跨過午夜的 session，午夜後的決策點也算當天（`session_date` = 當天）。`pre_hours` 與後段資料計入 session 序號與 Y。
- 範圍起點前 10 分鐘還有付費手 → 範圍內第一個 session 不抽決策點、之後的 session 照常；間隔 40 分鐘或範圍前沒玩 → 照常抽。範圍前檢查只取付費手、只取窗口內。
- 讀取範圍：訓練期間從 08-28 起、驗證期間 08-29、`post_hours` = 12 → 美東 08-27 18:00 至 08-31 12:00，讀 UTC 08-27 至 08-31，R7 通過。只建 08-29 → 08-28 18:00 至 08-31 12:00。驗證期間 08-31 → 分析日本身超出快取，R7 中止。快取從 08-21 起：只建 08-29 通過；只建 08-21 → 讀取範圍起點 08-20 18:00 早於快取，R7 中止。
- 一起處理：訓練期間最後一天 23:50 開始、跨午夜的 session 只出現在訓練；驗證期間 09:00 開始的 session 只出現在驗證。
- 1,000 手隨機序列上，session 表算出的 Y 與逐手往後檢查 20 手完全相同。

**權重、標籤、分桶**

- 同一天 100 個決策點、cap 50 → 全部保留，每筆 `w_cap` = 0.5；30 個 → 每筆 1；Y 與特徵不變。
- 標籤（W = 202635）：有 202634 → 取 202634；最新為 202625 → 取 202625 的值；最新為 202630 補零列「流失」→ 流失；202635 以後的列不得使用；完全無紀錄 → 新手、無紀錄（其他 6 個類別標籤也是無紀錄，有紀錄時取同一筆標籤列的值）。卡牌週檔有該玩家 → `TAG_card` = 1，其他 0；套用週不在 manifest → 停下。
- 同一玩家只在同一桶；分桶前後總列數相同。

### 13.1a `test_store.py`

- 日期依連續區段分組；指紋只隨 build 相關設定改變（期間、`compute`、`tree` 不影響；旗標門檻 `features.derived` 會）；`config.yaml` 的 `features` 只有兩個旗標的門檻。
- 某天：沒有檔案 → 還沒建；指紋不同 → 設定或程式已改（換 `level_file` 也算）；建置時用到的注單日檔列數、或標籤週的列數／最後 ETL 時間、或卡牌週檔該週的玩家數／列數與現在不同 → 快取已重抓（別週的卡牌變動不影響）；都相同 → 可用。
- 建置時快取尾端不足而被截尾的日子：快取補上後 → 過期；同一次 build 中尾端看得完的日子、或快取沒有變長時 → 可用。
- dataset 簽章：同一批日子順序無關；任一天重建就不同。
- 讀指定日子的 dataset；缺日子 → 報錯。所有引用某 build 的日子都重建後，該 build 紀錄刪除。

### 13.2 `test_model.py`

- `model.yaml`：dataset 的快層 = `fast` 列出的欄位（含註解掉的）；實驗的 X = fast ＋ tags[名稱]（不累加）；`experiments_fast_slow` 預設 8 組且順序固定；舊的 `slow`、已改名的 `experiments`（→ `experiments_fast_slow`）與 `fast_tags`（→ `fast_splits`、`experiments_fast`）、不認得的 split／tags、重複欄位、不存在的欄位、`churnNext20`／`w_cap`／`arm`／`arm_ratio`／`SEG_`／索引 → 報錯。
- 編碼：缺值 → −1 ＋ `_isna`；one-hot 依訓練類別，未見過的類別 → 全 0；常數欄移除。
- 葉子規則可讀（`≤`／`>`、`= 類別`／`≠ 類別`），同欄位條件合併；葉子編號 `群/Lk` 由左到右。
- `sample_weight` = `w_cap`：流失列加權後葉子流失率上升。
- 訓練期間長樹、驗證期間預測與 AUC；樹的節點（左右子節點、提問、筆數）完整寫進 `tree_rules.json`；提問的讀法（缺值、= 最小值、整數門檻、one-hot、0／1）；內部節點記下完整精度的切分（`split`）；路徑轉數值條件（同方向留最嚴格、one-hot 讀成 ==／!=）；`tree_rules.json` 記下 dataset 簽章。
- split = value：群內 `TAG_value_combined` 不放入 X；訓練期間不足的群沿用 all（`splits.groups` 列出的群也一樣）；未列出的群不建模、不評估；all 樹也要達到訓練樣本門檻。
- 自建樹的群在驗證期間沒有決策點 → 該群不預測（驗證 0 筆），其他群照常。
- `categories` 白名單：未列出的類別 one-hot 全為 0。
- `regroup`：`TAG_` 與對應的 `SEG_` 一起改、其他欄位不動；只能指定 dataset 中的 `TAG_` 欄位；`config.yaml` 是流失併入回流；`tree_rules.json` 記下 `regroup`。

### 13.3 `test_compare.py`

- 加權 AUC（大量同分）= sklearn `roc_auc_score`；bootstrap 依玩家重抽權重。
- 共同樣本 = 每個實驗都有預測的決策點；相同模型的 AUC 差距 = 0、判定「無顯著差異」；基準本身標「基準」。
- 判定（較佳／較差／無顯著差異）。
- 中高葉子佔比：合併相近建議後的葉子（`simple`）中，中或高的片數 ÷ 全部片數；維持現狀計入分母、不算中高；`維持現狀_X` 併成維持現狀計片數；沒有葉子時不給。

### 13.4 `test_evaluate.py`

- 9.3 驗收範例（raw／IPW 流失率；IPW 後 max_smd = 0）。
- 雙重穩健：結果模型錯（常數）但傾向分數對、或傾向分數錯（均勻）但結果模型對，加權留存率都等於子狀態標準化後的真值；bootstrap 點估計 = 直接計算的 DR。
- 共同範圍：加入只在少數狀態出現的版本會讓涵蓋 < `min_overlap_share` → 不比該版本；門檻放寬則多比；都不到門檻選涵蓋最多；沒有可行組合 → 不比較、不修剪；合併後重挑共同範圍；共同範圍不到門檻 → 信心最多低。
- 最高留存 arm：樣本不足的 arm 不當候選；信心高需最高留存 arm 平衡且顯著（次高未平衡也可）；最高留存 arm 未平衡或只有一個 arm → 信心低。
- 合併：子節點有無法比較的葉子 → 父節點合併（名稱 `L1–L2`）；一路合到根仍無法比較時停在根；全部可比較時不合併。
- 合併相近建議：兩個子葉子建議同一版本 → 合併，可一路併到根；建議不同但兩片都不是高信心 → 只在這棵樹併完相同建議後仍超過 `similar_merge_over_leaves` 片時合併（這一輪不再往上）；有一邊是高信心或無法比較就不併。
- 維持現狀：版本 a 佔 90% 且只有 a 樣本足夠 → `dominant_share` 0.8 時判維持現狀、0.9 時判低（要「超過」門檻）；維持現狀的葉子在「合併無法比較」時不合併；「合併相近建議」時當成版本 X，可和建議 X 的葉子合併。
- 葉子內校準：平均偏 0.6 個標準差的 arm 校準後對齊到 ±0.05 內、判平衡、有效樣本變少；完全不重疊的 arm 對不齊、仍判未平衡。
- `simple_best`：建議版本（無法比較 = null、維持現狀 = 最多版本、留存用葉子實際留存）、次高版本與加權留存率。
- evaluate 前的檢查：dataset 簽章不同、`regroup` 與 run 時不同（沒記的舊輸出 = 沒合併）、或 X 欄位／缺值設定與 `model.yaml` 不同 → 回報原因；舊輸出沒有簽章時不擋；預測在 dataset 找不到的筆數。
- 第 10–11 節實作時補：高倍數展開成 M4、M5（`uplift` 相同、並列）；單一版本葉子（只有保護傘合格 → 清單 [M1]、信心低、`single_arm`）；各實驗的 W 逐筆相同，差距用同一組 Poisson 權重，區間含 0 → 「無顯著差異」。

### 13.5 `test_config.py`、`test_bundle.py`

- `config.yaml`：`train_start` ≤ `train_end` < `valid_start` ≤ `valid_end`；快取與輸出資料夾由 `agent_code`／`currency`／`game_id` 決定（不含日期）；舊鍵名 `merchant`、`game` 報錯（要改成資料來源的名稱）；舊的 `analysis_date`、`train_date`、`bet_records_dir`、`tag_dir` 報錯；輸出路徑 = `{agent_code}_{currency}_{game_id}/train_{起}-{迄}_valid_{起}[-{迄}]`；`output` 直接放 `{run}`，`result` 不分 key，放在 `train_…/`（`build/`、`fast_slow/`、`fast/`、`deliver/`）底下。
- 評估結果（`evaluation/`）寫入再讀回不變（表格、合併節點、補位結果）；`feel_trainer` 不 import 產生頁面的程式（`report`）。

### 13.6 其他

- `test_five.py`：9.4 的子規則、挑位置與各補位選項。
- `test_cli.py`：evaluate 只讀驗證期間的日子；run 讀訓練期間與驗證期間；讀入時套用 `regroup`。
- `test_level_intervals.py`：等級區間表（`data_loader/level_loader.py`）：錨點 10:00:30 的 totalBet 含該分鐘下注、之後一分鐘的下注跨過門檻 → 下一分鐘起升級；錨點之前倒推；沒有錨點的玩家不出現、查詢回 null 且保持順序；錨點互相矛盾時等級不倒退；每個錨點重設偏移。
- `tmp_tagger/tests/test_card.py`：卡牌局依美東週歸週、套用到下一週（UTC 週一 03:00 = 美東週日 23:00 屬前一週）；一般版本的免費局、卡牌版本的付費手不算；只有整週在注單快取內的週才算完整（UTC 08-01～10-27 → 套用週 08-10～10-26）。
- 頁面與交付檔的測試在 `reporter/tests/`（本機）。
