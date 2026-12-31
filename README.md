# 體感模組（feel_trainer）

依 `SPEC.md` 從注單（bet_records）與週標籤建立決策點樣本，訓練「20 手內是否離場」的決策樹，並評估每片葉子在各遊戲版本下的留存。`feel_trainer` 只寫資料檔（JSON／parquet）；給人看的頁面與交付檔由本機的 `reporter/` 產生（不在 repo）。定義、目錄結構與測試規則見 `SPEC.md`，目前狀態與待確認事項在本機的 `STATUS.md`；本文件只列指令與結果位置。

- **`{run}`**：結果資料夾 `{agent_code}_{currency}_{game_id}/train_{起}-{迄}_valid_{起}[-{迄}]/`，例如 `TCG_PHP_22071/train_20260928-20261011_valid_20261012-20261018/`。

執行方式：

- 所有指令都在**專案根目錄**執行。
- Python 用 conda `game_experience`（polars、scikit-learn 等，含背景執行 `test.ipynb` 用的 nbclient）：`/Users/linda_chan/miniconda3/envs/game_experience/bin/python`。下文的 `python` 都指它。

## 最常用：一次跑完實驗

```bash
bash run_experiments.sh            # 清掉舊結果 → 跑 model.yaml 的實驗清單 → 每個實驗的評估結果 ＋ summary.json（有 reporter/ 時再產生頁面）
bash run_experiments.sh --build    # 先 build 再跑（改了 config.yaml 的日期、Y、權重、特徵設定時）
MODEL_CONFIG=feel_trainer/config/my_model.yaml bash run_experiments.sh   # 換一份特徵與實驗設定檔
```

換訓練期間／驗證期間：改 `config.yaml` 的 `data` 再跑 `--build`；不同期間的結果放在不同資料夾，不會覆蓋。

保留預設設定、另跑一個期間：用另一份設定檔（`--config` 放在子指令前面）。11 月期間（代號 V2b）：

```bash
python -m feel_trainer.cli --config feel_trainer/config/config_V2b.yaml build --provisional-arm
python -m feel_trainer.cli --config feel_trainer/config/config_V2b.yaml run --model-config feel_trainer/config/model_V2b.yaml
python -m feel_trainer.cli --config feel_trainer/config/config_V2b.yaml evaluate --model-config feel_trainer/config/model_V2b.yaml
python -m reporter.cli --config feel_trainer/config/config_V2b.yaml pages      # 本機
```

## 補抓資料（只抓缺的日子）

```bash
python data_loader/bet_records_loader.py --start 2026-09-26 --end 2026-09-30   # 注單：UTC 日期 [start, end)
python data_loader/tag_loader.py --start 2026-09-28 --end 2026-10-05          # 週標籤：注單日期涵蓋的注單週
python data_loader/level_loader.py --start 2026-09-26 --end 2026-10-27        # 玩家等級：當地日（UTC−4）[start, end)，一天約 3 分鐘
python data_loader/bet_minute_loader.py --start 2026-09-26 --end 2026-10-27   # 全遊戲分鐘下注：UTC 日期 [start, end)，一次查 7 天
python data_loader/level_loader.py --start 2026-09-26 --end 2026-10-27 --intervals   # 等級區間表：用上面兩份快取，不連 DB
python data_loader/level_loader.py --start 2026-09-01 --end 2026-10-27 --per-level   # 玩家 × 等級的最早／最後出現時間：整段一次查（SY_slotLevel 用這份，檔名填進 config.yaml data.level_file）
python -m tmp_tagger.card                                                 # 上週是否用卡牌（TAG_card）：由整個注單快取產生，不連 DB；補抓注單後重跑
```

驗證期間最後一天是 D（美東）時，注單要抓到 UTC D + 2 天（隔天 12:00 前結束的 session ＋ 24 小時的 Y）。

## 指令

| 指令 | 做什麼 |
|---|---|
| `python -m feel_trainer.cli build --provisional-arm` | 建本 run 還沒有或已過期的日子：資料檢查（R1–R7）→ 逐日 dataset → build 報告。`version_map` 未填時要加 `--provisional-arm`（以 `game_version` 暫代版本）；`--rebuild` 全部重建 |
| `python -m feel_trainer.cli run --clean` | 清掉舊結果後，跑 `model.yaml` 的 `experiments_fast_slow` 全部（訓練期間長樹、驗證期間預測），並更新 summary.json |
| `python -m feel_trainer.cli run --split value --tags none` | 只跑指定的實驗（可逗號分隔，跑所有組合）；不清其他結果 |
| `python -m feel_trainer.cli run --model-config my.yaml` | 用另一份特徵與實驗設定檔 |
| `python -m feel_trainer.cli evaluate` | 每片葉子 × 版本的留存率、信心與補位，每個實驗寫一份評估結果（`evaluation/`），並在 summary.json 加入中高葉子佔比（需先 `run`；`run` 之後 dataset 重建過、`regroup` 或 `model.yaml` 的欄位改過會要求重跑 `run`） |
| `python -m feel_trainer.cli compare` | 只重做 `summary.json` |
| `python -m feel_trainer.cli --help`、`run --help` | 列出子指令與參數 |

## 設定檔

- `feel_trainer/config/model.yaml`（特徵、TAG_ 組合、實驗清單）改了 → `bash run_experiments.sh`。
- `feel_trainer/config/config.yaml` 各區塊改了要重跑哪一步見 SPEC 第 3 節：要重跑 build 的 → `bash run_experiments.sh --build`，其他 → `bash run_experiments.sh`。

## 結果在哪

| 路徑 | 內容 |
|---|---|
| `output/{run}/summary.json` | **實驗比較**：各實驗的 AUC（95% 區間、與基準 all／無的差距）與中高葉子佔比 |
| `output/{run}/model/{split}/tag_{tags}/` | 每個實驗：`tree_rules.json`、`valid_predictions.parquet`、`leaf_confidence.json`、`five_feelings.json`、`five_feelings_2.json`、`evaluation/`（三種葉子的統計、合併節點、補位） |
| `data_modeling/TCG_PHP_22071/dataset/` | 逐日 dataset：`{日期}.parquet`（決策點）、`{日期}.json`（指紋、逐日統計）、`builds/`（每次 build 的紀錄） |
| `result/train_…/build/` | 資料檢查與 build 報告（dataset 層級，快層與快＋慢層共用） |
| `release/{agent_code}_{currency}_{game_id}/{封存日}_{run}/` | 上線版本封存（本機）：重現步驟在該資料夾的 `README.md` |

頁面（`result/train_…/fast_slow/summary.html`、每個實驗一頁）與交付檔（`result/train_…/deliver/`：每個實驗一個資料夾，加上共用的 `pick_arm.py`、tag_data、特徵計算說明）由本機的 `reporter/` 產生。`model.yaml` 的 `fast_splits`、`experiments_fast`（快層分層的決策樹比較）由本機的 `fast_tagger/` 執行（`python -m fast_tagger.cli all`），結果在 `output/{agent_code}_{currency}_{game_id}/fast_tags/train_…/`，頁面在 `result/train_…/fast/`。

## 檢查程式與資料

```bash
python -m pytest -q feel_trainer/tests   # 單元測試（合成資料）
```

`test.ipynb`：dataset 長相與資料檢查，包含不經過 build 程式、從注單快取獨立重算抽樣玩家的逐欄比對（kernel 用 `game_experience` 或 `player_label`）。
