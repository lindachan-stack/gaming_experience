# fast_tagger：快層分層的決策樹比較

用快層欄位（例如當手下注額、錢包餘額）依分位數分層，各層各建一棵決策樹，和「不分層、一棵樹」比較。用途是取代上線有困難的慢層標籤（週標籤）分群。run、evaluate 只用 feel_trainer；pages、deliver 要用本機的 `reporter/`（不在 repo）。

- 設定：`feel_trainer/config/model.yaml` 的 `fast_splits`（分層定義）與 `experiments_fast`（實驗清單）；feel_trainer 不讀這兩段。
- 演算法：照 feel_trainer 原本的做法（`SPEC.md` 第 8、9 節），樹的設定、傾向分數、信心、五個體感補位都相同；本資料夾不改 feel_trainer 的任何檔案，只在執行時把分層登記成 split。
- 頁面：用本機 `reporter/` 的元件產生，格式同原本的 `summary.html` 與實驗頁；summary 另列各分層的切點與每層的佔比、流失率。
- 實驗代號寫成 V2_F ＋ `experiments_fast` 的順序（V2_F1、V2_F2…），頁面、交付資料夾與檔名、報告標題、規則檔的 `rule_set_id` 與 `experiment.no` 都用這個寫法；快層＋慢層的實驗是 V2_1、V2_2…；`V2` 可由 `config.yaml` 的 `experiment_code` 換掉（`reporter/paths.py` 的 `exp_prefix`）。

## 分層的做法（`tiers.py`）

- 固定切點（分層沒有 `window_hours`）：訓練期間決策點的 `w_cap` 加權分位數（累積權重第一次 ≥ q 的值），每次 run 重算一次，整個驗證期間都用同一組；下注額是固定檔位，分位數會落在檔位上，重複的切點只留一個。群名 = `label` ＋ 範圍（例如「注額≤180」「注額180–600」「注額>600」）。
- 浮動切點（`window_hours`、`update_minutes`）：當手下注時，全體玩家過去 `window_hours` 小時決策點的分位數（不加權，線上可算），每 `update_minutes` 分鐘更新一次；時點 h 到下一個時點之間的決策點用 [h − window, h) 算出的切點，只用到當手之前的資料。run 會多讀訓練期間之前一個窗口的 dataset（只讀需要的欄位）。群名只寫高低（例如「注額低」「注額中」「注額高」）。
- 金額單位：切點一律存原始值（實際金額 × 100，同 feel_trainer 的樹門檻）；群名、log 與頁面預設也用原始值，run 加 `--money php` 才 ÷100 顯示（群名在 run 時寫進樹與預測，pages 照 run 時的單位）。
- 分層：x ≤ 切點1 → 第一層，切點1 < x ≤ 切點2 → 第二層，…，x > 最後一個切點 → 最後一層；缺值（含浮動窗口內沒有資料）另成一群、不建模。群名也是樹名與葉子名稱的前綴。
- 分層用的欄位仍在 X 中；群內為常數時照原本的規則移出。BUY 手照當手下注額分層，有無 BUY 由樹的 `SY_isBuyFeature` 判斷。

## 指令（在專案根目錄執行）

```bash
python -m fast_tagger.cli all        # run → evaluate → pages
python -m fast_tagger.cli run        # 算切點、每個實驗長樹與驗證期間預測、summary.json
python -m fast_tagger.cli evaluate   # 葉子 × 版本評估、信心、五個體感補位，更新 summary.json
python -m fast_tagger.cli pages      # summary.html ＋ 每個實驗一頁
python -m fast_tagger.cli deliver --exp bet_q2/none   # 交付檔（需先 run、evaluate；只限固定切點的分層，可逗號分隔）
python -m pytest -q fast_tagger/tests
```

交付檔（`deliver`）：格式同 `reporter.cli deliver`（說明見 `reporter/README.md`），差別是
- 各層的樹合成一個規則檔 `V2實驗FN_決策樹規則檔.json`：根節點直接判斷分層欄位（例如 `SY_bet ≤ 300`，原始值 ×100），`group.column` 為 null，後端只傳特徵給 `pick_arm.py`；產生時驗證合成檔與「先分層再走各層的樹」逐筆相同。
- 樹圖仍是每層一張（檔名的 `>` 寫成「超過」）；報告的分群說明寫切點與判斷方式。
- 交付資料夾與快＋慢層共用（`result/train_…/deliver/`）：共用的 `pick_arm.py` 與特徵計算說明同一份，不放週標籤的訓練資料（快層分層不用週標籤；tag_data 由 `reporter.cli deliver` 產生在同一層）。
- 浮動切點的分層切點隨時間變，不能交付。

期間、樹的設定、`leaf_eval`、`five_feelings` 都讀 `feel_trainer/config/config.yaml`；需要的逐日 dataset 要先用 feel_trainer build 好。

## 結果在哪

| 路徑 | 內容 |
|---|---|
| `output/{key}/fast_tags/{train…_valid…}/model/{split}/tag_{tags}/` | 同原本的 run：`tree_rules.json`、`valid_predictions.parquet`、`leaf_confidence.json`、`five_feelings*.json`、`evaluation/` |
| `output/{key}/fast_tags/{train…_valid…}/summary.json` | 實驗比較（AUC 與信心） |
| `output/{key}/fast_tags/{train…_valid…}/fast_tags_cuts.json` | 各分層的切點（浮動切點列最小、P10、中位、P90、最大）、群名，訓練與驗證期間每層的決策點、佔比、流失率 |
| `output/{key}/fast_tags/{train…_valid…}/fast_tags_rolling_cuts.parquet` | 浮動切點的時間表：每個分層 × 每個時點的窗口決策點數與切點 |
| `result/train_…/fast/summary.html`、`{split}_tag_{tags}.html` | 頁面 |
| `result/train_…/deliver/` | 交付檔：`V2實驗FN_{split}_tag_{tags}/`（合成的規則檔、每層的樹圖、報告）、共用的 `pick_arm.py` 與特徵計算說明（與快＋慢層同一份） |
