#!/usr/bin/env bash
# =============================================================================
# 體感模組實驗：跑 model.yaml 的 experiments_fast_slow 全部（run --clean → evaluate）
#
#   bash run_experiments.sh            # 跑實驗清單
#   bash run_experiments.sh --build    # 先 build（只建還沒有或已過期的日子）再跑
#   MODEL_CONFIG=feel_trainer/config/my_model.yaml bash run_experiments.sh   # 換一份特徵與實驗設定檔
#
# 換訓練期間／驗證期間：改 config.yaml 的 data 再加 --build；不同期間的結果寫到不同資料夾。
# 資料檔：output/<run>/summary.json（實驗比較）、output/<run>/model/<split>/tag_<tags>/（每個實驗的樹、預測、評估結果）。
# 有本機的 reporter/ 時最後產生頁面：result/<run>/summary.html、result/<run>/<split>_tag_<tags>.html。
# 注意：不同設定檔的結果會寫到同一個 split／tag 位置（後跑的覆蓋先跑的）。
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/Users/linda_chan/miniconda3/envs/game_experience/bin/python}"   # 需要 polars、scikit-learn
MODEL_CONFIG="${MODEL_CONFIG:-feel_trainer/config/model.yaml}"

if [[ "${1:-}" == "--build" ]]; then
  # version_map 填好後拿掉 --provisional-arm
  "$PY" -m feel_trainer.cli build --provisional-arm
fi

"$PY" -m feel_trainer.cli run --model-config "$MODEL_CONFIG" --clean   # 先清掉舊結果；訓練 → 驗證期間預測 → summary.json
"$PY" -m feel_trainer.cli evaluate --model-config "$MODEL_CONFIG"     # 第 9 節：每個實驗一份評估結果
if [[ -d reporter ]]; then
  "$PY" -m reporter.cli pages                                          # 本機的頁面程式（不在 repo）
  echo "完成：用瀏覽器打開 result/<run>/summary.html（點實驗名稱看每個實驗）"
else
  echo "完成：結果在 output/<run>/（summary.json、model/）"
fi
