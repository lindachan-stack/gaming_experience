# -*- coding: utf-8 -*-
"""
專案目錄（SPEC 第 2 節）。每份資料只存一份：原始快取逐日累積、dataset 逐日存，期間不同的 run 共用。

  data/bet_records/bet_records_{商戶}_{遊戲}_tz+0/   注單逐日快取（UTC 日檔；資料夾不含日期，延伸期間只補新的日子）
  data/tags/dwt_player_game_tag_wi_test_{商戶}_{幣別}_{遊戲}_lag1w_asof/   週標籤（apply_week=W.parquet）
  data/tags/card_lastweek_{商戶}_{幣別}_{遊戲}.parquet／.json   上週是否用卡牌（tmp_tagger/ 由注單快取產生，暫代標籤表）
  data/level/{config.yaml data.level_file}            「玩家 × 等級」區間（data_loader/level_loader.py --per-level）
  {key} = {商戶}_{幣別}_{遊戲}（例：TCG_PHP_22071）
  data_modeling/{key}/dataset/{美東日}.parquet       決策點，依 session_date 一天一檔（所有 run 共用，可重跑產生）
  data_modeling/{key}/dataset/{美東日}.json          該日的建置指紋、列數、逐日統計（build 報告用）
  data_modeling/{key}/dataset/builds/{build_id}.json 一次 build 讀了哪些日檔、R1–R7 檢查結果（資料檢查報告用）
  data_modeling/{key}/_build_tmp/                    build 中的暫存（分桶、讀取範圍起點前最後一個付費手）；build 結束即刪
  {run} = {key}/train_{起}-{迄}_valid_{起}[-{迄}]（例：TCG_PHP_22071/train_20260831-20260913_valid_20260921-20260927）
  output/{run}/model/              各實驗的樹結構（tree_rules.json）、驗證期間預測、evaluate 的信心、補位與評估結果（evaluation/）
  output/{run}/summary.json        實驗比較：AUC ＋ 中高葉子佔比（run、evaluate、compare 更新）
  output/{run}/state_debug/        build 時隨機 5 位玩家的完整逐手狀態
  result/train_…/build/            build 報告（data_quality_report.md、build_report.md；dataset 層級，快層與快＋慢層共用；result 不分 key，train_… 是 {run} 去掉 key）
  result/train_…/fast_slow/        快層＋慢層的實驗頁（本機 reporter/ 寫入）
  result/train_…/fast/             快層分層（本機 fast_tagger/）的頁面
  result/train_…/deliver/          交付檔（本機 reporter/、fast_tagger/ 寫入）：每個實驗一個資料夾與共用檔
  result/analysis/                 臨時分析的圖、表與程式（手動執行，與 run 無關）
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
CONFIG_PATH = PACKAGE_DIR / "config" / "config.yaml"
MODEL_CONFIG_PATH = PACKAGE_DIR / "config" / "model.yaml"     # 決策樹要放進 X 的欄位

DATA_DIR = PROJECT_ROOT / "data"
BET_RECORDS_ROOT = DATA_DIR / "bet_records"
TAG_ROOT = DATA_DIR / "tags"
LEVEL_ROOT = DATA_DIR / "level"
DATA_MODELING_ROOT = PROJECT_ROOT / "data_modeling"   # 逐日 dataset（建模樣本，由 build 從 data/ 算出）
OUTPUT_ROOT = PROJECT_ROOT / "output"
RESULT_ROOT = PROJECT_ROOT / "result"
RESULT_GROUP = "fast_slow"          # result/train_…/ 底下：fast_slow = 快層＋慢層的實驗（本程式）；fast = 快層分層（本機 fast_tagger/）；deliver = 交付檔


def bet_records_dir(agent_code: str, game_id: str) -> Path:
    """注單快取（UTC 日檔）；與 data_loader/bet_records_loader.py 的 cache_dir 同名。"""
    return BET_RECORDS_ROOT / f"bet_records_{agent_code}_{game_id}_tz+0"


def tag_dir(agent_code: str, currency: str, game_id: str) -> Path:
    """週標籤快取（延遲一週、往回取最新）；與 data_loader/tag_loader.py 的 cache_dir 同名。"""
    return TAG_ROOT / f"dwt_player_game_tag_wi_test_{agent_code}_{currency}_{game_id}_lag1w_asof"


def card_tag_path(agent_code: str, currency: str, game_id: str) -> Path:
    """上週是否用卡牌（tmp_tagger/card.py 產生；同名 .json 是 manifest：完整的套用週）。"""
    return TAG_ROOT / f"card_lastweek_{agent_code}_{currency}_{game_id}.parquet"


def level_path(file_name: str) -> Path:
    """「玩家 × 等級」區間檔（config.yaml data.level_file；data_loader/level_loader.py --per-level 產生）。"""
    return LEVEL_ROOT / file_name


@dataclass(frozen=True)
class StorePaths:
    """data_modeling/{key}/：同一商戶 × 幣別 × 遊戲共用的逐日 dataset 與 build 暫存。可 pickle，傳給 worker 行程使用。"""

    key: str

    @property
    def dataset_dir(self) -> Path:
        return DATA_MODELING_ROOT / self.key / "dataset"

    def day(self, d: date | str) -> Path:
        return self.dataset_dir / f"{d}.parquet"

    def day_meta(self, d: date | str) -> Path:
        return self.dataset_dir / f"{d}.json"

    @property
    def builds_dir(self) -> Path:
        return self.dataset_dir / "builds"

    def build_meta(self, build_id: str) -> Path:
        return self.builds_dir / f"{build_id}.json"

    # data_modeling/{key}/_build_tmp/：build 中的暫存，結束即刪
    @property
    def tmp_dir(self) -> Path:
        return DATA_MODELING_ROOT / self.key / "_build_tmp"

    @property
    def buckets(self) -> Path:
        return self.tmp_dir / "buckets"

    @property
    def pre_range_last(self) -> Path:
        """讀取範圍起點前 session_gap 內，每位玩家最後一個付費手的時間（判斷 session 起點是否被切到）。"""
        return self.tmp_dir / "pre_range_last.parquet"

    @property
    def dataset_parts(self) -> Path:
        return self.tmp_dir / "dataset_parts"


@dataclass(frozen=True)
class RunPaths:
    """一次實驗的輸出路徑；name = data.run_name(cfg)（商戶_幣別_遊戲/訓練期間_驗證期間）。可 pickle，傳給 worker 行程使用。"""

    name: str

    @property
    def store(self) -> StorePaths:
        return StorePaths(self.name.split("/", 1)[0])

    @property
    def output_dir(self) -> Path:
        return OUTPUT_ROOT / self.name

    @property
    def result_run_dir(self) -> Path:
        """result/train_…_valid_…/（output 是 output/{run}/；result 不分 key，各組成果與交付檔放在它底下）。"""
        return RESULT_ROOT / self.name.split("/", 1)[1]

    @property
    def result_dir(self) -> Path:
        """result/train_…_valid_…/fast_slow/。"""
        return self.result_run_dir / RESULT_GROUP

    @property
    def state_debug(self) -> Path:
        return self.output_dir / "state_debug"

    # result/train_…/build/（dataset 層級，快層與快＋慢層共用）
    @property
    def build_dir(self) -> Path:
        return self.result_run_dir / "build"

    @property
    def dq_report(self) -> Path:
        return self.build_dir / "data_quality_report.md"

    @property
    def build_report(self) -> Path:
        return self.build_dir / "build_report.md"

    # 實驗 = split × tags（model.yaml）
    def model_dir(self, split: str, tags: str) -> Path:
        """output/{run}/model/{split}/tag_{tags}/：程式讀取用（樹結構、驗證期間預測）。"""
        return self.output_dir / "model" / split / f"tag_{tags}"

    def tree_rules(self, split: str, tags: str) -> Path:
        return self.model_dir(split, tags) / "tree_rules.json"

    def model_predictions(self, split: str, tags: str) -> Path:
        return self.model_dir(split, tags) / "valid_predictions.parquet"

    def leaf_confidence(self, split: str, tags: str) -> Path:
        """evaluate 寫入：每片葉子的信心（原始、合併後）與合併對照，供 summary.json 算中高葉子佔比。"""
        return self.model_dir(split, tags) / "leaf_confidence.json"

    def five_feelings(self, split: str, tags: str, mode: str = "") -> Path:
        """evaluate 寫入：五個體感補位選中的子規則與放不進去的版本（SPEC 9.4）；mode = "2" → 五個體感2 的 five_feelings_2.json。"""
        return self.model_dir(split, tags) / f"five_feelings{'_' + mode if mode else ''}.json"

    def evaluation_dir(self, split: str, tags: str) -> Path:
        """evaluate 寫入：三種葉子的統計、合併節點與補位（evaluation/bundle.py），頁面程式讀取用。"""
        return self.model_dir(split, tags) / "evaluation"

    def stem(self, split: str, tags: str) -> str:
        """實驗的名稱 {split}_tag_{tags}（頁面檔名用）。"""
        return f"{split}_tag_{tags}"

    @property
    def summary_json(self) -> Path:
        return self.output_dir / "summary.json"


def run_paths(name: str) -> RunPaths:
    return RunPaths(str(name))


def rel(path: Path) -> str:
    """報告與 log 中顯示相對專案根目錄的路徑。"""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
