# report：頁面與交付檔

讀 `feel_trainer` 的資料檔產生給人看的頁面與交付檔；不重算模型。演算法、資料檔的格式與欄位見專案根目錄的 `SPEC.md`；`feel_trainer` 不會 import 這裡的程式。

```
reporter/
├── cli.py                       # python -m reporter.cli pages／deliver
├── config.yaml                  # 交付檔設定（deliver）
├── paths.py                     # 頁面與交付檔的路徑
├── pages.py                     # HTML 元件：決策樹 SVG、留存率熱圖、五個體感補位表、AUC 圖、頁面框架
├── experiment.py                # 每個實驗一頁：讀 evaluation/ 與 tree_rules.json
├── summary.py                   # 實驗比較 summary.html：讀 summary.json
├── deliver/                     # 交付檔
│   ├── rules.py                 # 規則檔（JSON；每棵樹一個）、批次走樹、特徵公式
│   ├── pick_arm.py              # 固定的走樹函式（交付給後端，只用標準函式庫）
│   ├── text.py                  # 報告的口語條件
│   ├── report.py                # 報告的數字（預期效果、版本配比）與輸出
│   └── build.py                 # 主流程：驗證後寫檔、標籤資料、樹圖 PNG、兩份說明 md
├── templates/deliver_report.html   # 交付報告的模板
└── tests/                       # python -m pytest reporter/tests
```

## 指令（在專案根目錄執行）

```
python -m feel_trainer.cli run && python -m feel_trainer.cli evaluate   # 先產生資料檔
python -m reporter.cli pages                        # 實驗頁（每個實驗一頁）＋ summary.html
python -m reporter.cli deliver                      # 交付檔：config.yaml 的 deliver.experiments
python -m reporter.cli deliver --exp lifecycle/none # 只產生指定的實驗（可逗號分隔）
```

`bash run_experiments.sh` 在 evaluate 之後會自動執行 `reporter.cli pages`（有 reporter/ 時）。

## 頁面（`reporter.cli pages`）

先清掉 `result/train_…/fast_slow/` 的 `summary.html` 與 `*_tag_*.html`（只限本程式產生的檔案），再依目前的資料檔全部重寫。
評估結果比驗證期間預測舊（run 之後還沒 evaluate）的實驗不產生頁面。

- `result/train_…/fast_slow/summary.html`：實驗比較（`summary.json`）。依序為總覽表、AUC（圖與表）、信心（表與評分依據）；尚未 evaluate 的實驗標「尚未 evaluate」；清單中尚未跑、清單外已跑過的實驗在頁首標示。
- `result/train_…/fast_slow/{split}_tag_{tags}.html`：每個實驗一頁（`output/{run}/model/{split}/tag_{tags}/evaluation/`），分頁「原始葉子」「合併無法比較的葉子」「合併相近建議」，有補位時再加「五個體感1」「五個體感2」；多棵樹的實驗上方有「切換決策樹」按鈕。每棵樹：
  - 決策樹（SVG，開啟時縮到一個畫面內，可縮放）：內部節點寫提問與訓練期間筆數、留存率，線上標「是／否」；葉子寫編號、最佳 arm（以 arm 顏色填色）、信心，無法比較為灰色；維持現狀寫葉子的整體留存率。
  - 葉子 × arm 留存率熱圖：列 = 葉子編號（不寫規則），另列驗證決策點、驗證玩家數、整體留存；欄 = arm，格內加權留存率與共同範圍內的「玩家數／決策點筆數」，★ = 最高，樣本不足或未納入比較為灰色只標 n；最後兩欄 = 最佳 arm、信心；滑鼠停留顯示 95% 區間、有效樣本與明細。
  - 五個體感分頁：樹圖在被選中的葉子下接子規則（子規則的問題方塊一律以「(補)」開頭，交付報告與樹圖 PNG 相同；新增的葉子標驗證期間筆數）、葉子 × 版本留存率表、補位結果表、其他候選（收合）。

## 交付檔（`reporter.cli deliver`）

`reporter/config.yaml` 的 `deliver.experiments`（`--exp` 可另指定）一個實驗一個資料夾 `result/train_…/deliver/V2實驗N_{split}_tag_{tags}/`（程式 `reporter/deliver/`；資料夾與檔名開頭是 `V2實驗N`，檔案內容的代號仍是 `V2_N`；`config.yaml` 有 `experiment_code` 時用它取代 `V2`，例如 `V2b_N`、`V2b實驗N`）；與實驗無關的走樹函式 `pick_arm.py`、訓練資料 CSV 與欄位說明、特徵計算說明只放一份在同一個 `deliver/` 底下，所有實驗共用（快層分層的交付也在這裡）。`reporter.cli pages` 與 `feel_trainer.cli run --clean` 都不會清到這裡；重跑 deliver 會整個實驗資料夾重寫；交付出去的版本另存在專案根目錄的 `release/`（SPEC 第 2 節）。

| 檔案 | 給誰 | 內容 |
|---|---|---|
| `V2實驗N_{樹}_決策樹規則檔.json` | 後端 | 每棵樹一個：這棵樹（合併相近建議後）＋補位，葉子只有版本代號 |
| `V2實驗N_{樹}_決策樹.png` | 後端、業務 | 每棵樹的是／否樹圖：同報告的樹圖，葉子寫版本代號、信心、預估留存（無介面的 Chrome 轉檔；找不到 Chrome 時不產生並提醒，路徑可設 `deliver.chrome`） |
| `result/train_…/deliver/pick_arm.py` | 後端 | 固定的走樹函式，只用標準函式庫；可一次載入一個實驗資料夾的規則檔，依玩家分群挑樹；所有實驗共用，重訓只換規則檔 |
| `result/train_…/deliver/tag_data_{agent_code}_{currency}_{game_id}_for_{應用週起}_{應用週迄}.csv`（日期 YYYYMMDD） | 後端 | 訓練期間最後一週（美東週一起）有決策點的玩家，一人一列，英文欄名（有對應的沿用標籤表欄名）：`start_date`／`end_date`（標籤來源週，週一～週日；無紀錄 = 空白）、`apply_week_start`／`apply_week_end`（標籤應用週）、`agent_code`、`currency`、`game_id`、`member_account`、`lifecycle_tag`（依 `regroup` 併類別，同模型：流失併入回流）、`value_combined_tag`（系統原值；無紀錄 = 新手／無紀錄，同第 7 節）。`value_combined_tag` 是本週無下注／手數過低（標籤表 `need_prev_tag_fill` = 1）時，從標籤來源週往前最多 `deliver.value_backfill_weeks`（4）週取最近一週的低／中／高補上，找不到維持原值；`tag_filled` = 1 表示補值，`value_combined_tag_raw` = 原價值標籤。`SY_slotLevel` = 該玩家 `start_date`～`end_date` 最後一手付費下注時的玩家等級；那一週沒下注 = 等級表到 `end_date` 為止的最後等級（不看之後才出現的）；無紀錄、或等級表到 `end_date` 還沒有的玩家留空；等級檔用 `deliver.level_file`。補值只在這份 CSV，建模與規則檔仍用原值 |
| `result/train_…/deliver/tag_data_欄位說明.md` | 應用者 | 簡短說明：訓練資料每個欄位的意思與例子（不寫分群欄位）；最後一欄標出 `deliver.previous_dir`（上一版交付資料夾）沒有的欄位，特徵計算說明相同（但新增的 `TAG_` 不列、只在表格下方註記；規則檔有用到就報錯） |
| `result/train_…/deliver/決策樹規則檔_特徵計算說明.md` | 應用者 | 對方的特徵名稱可能不同：`model.yaml` 每個候選特徵（fast ＋ tags，依 `model.yaml` 順序）用下注紀錄 bet_records 的欄名（`create_at`、`bet_points`、`prize`、`points`、`game_mode`）寫公式，前面列付費手、一手贏分與倍數、當手、今日、session、上週標籤、缺值的定義；公式在 `reporter/deliver/rules.py` 的 `FEATURE_FORMULAS`，候選特徵沒有公式就不產生 |
| `V2實驗N_體感決策樹報告.html` | 業務／企劃 | 分頁：重點、決策規則、五個體感補位、預期效果、版本變化、說明；不分階段 |
| `V2實驗N_簡易體感決策樹報告.html` | 業務／企劃 | 同上但拿掉預期效果：沒有「預期效果」分頁，「重點」的局數提升與整體留存、「五個體感補位」的「補不補位，差多少」與「各棵樹：建議規則與補位對該群留存的影響」也拿掉；估計值不放進檔案（看原始碼也沒有）。保留每一條補位的留存差異。模板同 `deliver_report.html`，以 `full`／`simple` 區塊標記切換 |

快層分層（本機 `fast_tagger/` 的 `deliver`）沿用這裡的程式：`rules.merge_tiers` 把各層的樹合成一個規則檔（根節點判斷分層欄位），`report.GROUP_INFO` 由 fast_tagger 登記分群說明；說明在 `fast_tagger/README.md`。

1. **來源**：SPEC 9.5 列的 `feel_trainer` 欄位；補位結果依 `deliver.five_feelings`（1 = `five_feelings.json`、2 = `five_feelings_2.json`、0 = 不補位）。缺這些欄位或 run 輸出過期（同 evaluate 的檢查）→ 不產生，要先重跑 run／evaluate。
2. **規則檔**（每棵樹一個；`tree` = 樹名；`agent_code`、`currency`、`game_id` = 建模資料的商戶、幣別、遊戲代號，只做說明、走樹不用）：
   - `group`：分群欄位（`SEG_lifecycle`／`SEG_value`；all 為 null，全部走 `default_tree`）、`regroup`（併進這棵樹的類別，先併再查）、`trees`（走這棵樹的群；沿用 all 的群 → `all`）。沒有任何規則檔列出的群（不建模）→ 不套用規則。
   - `category_regroup`：這棵樹用到的類別特徵的併類別（同 `feel_trainer/config/config.yaml` 的 `regroup`）。`missing.fill`：數值缺值以 −1 代入再比較。`features`：這棵樹用到的特徵、類型（numeric／category）與定義。
   - 節點（`id` = 在 `nodes` 中的位置，從 `root` 走）：問題 `{feature, op, threshold | value, yes, no}`（`yes` = sklearn 左分支：數值 `<=`、one-hot 為 `!=` 該類別）；補位 `{all: [條件…], yes, no}`（全部成立走 `yes`）；葉子 `{arm}`（null = 維持現行分派）。同一片葉子的補位依 `after` 由少到多串接，後補的只在前面沒拿走的決策點裡找。
3. **驗證**（任一項不通過就不寫這個實驗的檔案）：規則檔判出的葉子與驗證期間預測經 `simple_map` 合併後的葉子逐筆相同；每條補位判到的決策點數 = `decision_points`；`pick_arm.py` 載入每棵樹的規則檔逐筆走樹，與批次版相同（全部驗證決策點）。
4. **預期效果**（驗證期間、arm 已知的決策點）：每片葉子只在共同範圍內換成建議版本，留存 = 範圍內結果模型預測的 `w_cap` 加權和 ＋ 範圍內 `w_cap` 總和 × 實際拿到建議版本者的校準後殘差平均（= 9.2 的 DR 加權留存率；與 9.4 4e 的 `rule_gain_pp` 同一算法）；共同範圍外與沒有規則的決策點維持現況（不外推結果模型）。補位的整體影響（`impact_pp` 正 = 留存損失，取負成留存變化）依補位族群的 `w_cap` 分攤到各群。局數提升率 = 現況離場率 ÷ 照規則離場率 − 1；全部玩家 = 各群局數提升率依各群驗證期局數比例加權（局數 = 逐日 `stats.spins` 合計，依各群 session 局數的比例分攤；不建模的群計 0）。95% 區間：玩家層級 Poisson(1) 重抽 `bootstrap_reps` 次（權重與結果模型固定），補位以 `impact_ci` 寬度 ÷ 3.92 當標準誤加入。保守估計：玩家隨機對半，一半在共同範圍內挑每片葉子 DR 留存最高的版本、另一半評估，兩個方向 × `crossfit_reps` 次平均。
5. **報告的其他數字**：特徵重要度 = 所有樹切分的 `w_cap` 加權 Gini 下降（訓練期間）；留存 × 餘額還夠下幾注（≤5、5–10、10–13、13–20、20–40、40–80、80–160、>160 注；≤ 13 注 = 流失熱點）與版本配比都是未加權決策點。條件寫成口語（`reporter/deliver/text.py`），問句方塊用 `tree_rules` 的提問。報告的體感名稱取 `deliver.version_names`；PNG 的葉子改寫版本代號。

## 測試

`python -m pytest reporter/tests`：頁面元件（決策樹 SVG、熱圖、五個體感、summary）、五個體感樹圖的子規則、交付檔（規則檔、`pick_arm` 與批次走樹一致、標籤資料、口語條件、預期效果的算法、報告輸出、兩份說明 md）。
