#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: bash scripts/run_id.sh DATASET {10|25|50|100} OUTPUT_ROOT [SEED]" >&2
  exit 2
fi

dataset="$1"
percentage="$2"
output_root="$3"
seed="${4:-666}"
case "$dataset" in BUSI|Kvasir|BTMRI|ISIC|Covid19|EUS) ;; *) echo "Unknown source: $dataset" >&2; exit 2 ;; esac
case "$percentage" in 10|25|50|100) ;; *) echo "Invalid percentage: $percentage" >&2; exit 2 ;; esac
[[ -f "configs/$dataset.yaml" ]] || { echo "Missing config" >&2; exit 2; }
python_bin="${PYTHON:-python}"
command -v "$python_bin" >/dev/null || { echo "Python not found: $python_bin" >&2; exit 2; }
run_name="$dataset"
[[ "$percentage" == 100 ]] || run_name="${dataset}_${percentage}"
checkpoint="$output_root/$run_name/trained_models/seed$seed/MedCLIPSeg_unimedclip_ViT-B-16_MAIL_FGAlignConstrained_latest.pth"
[[ ! -e "$checkpoint" ]] || { echo "Refusing to overwrite existing checkpoint: $checkpoint" >&2; exit 2; }

"$python_bin" train.py --config-file "configs/$dataset.yaml" --output-dir "$output_root" --seed "$seed" --data_percentage "$percentage"
"$python_bin" test.py --config-file "configs/$dataset.yaml" --output-dir "$output_root" --source_dataset "$dataset" --seed "$seed" --data_percentage "$percentage"
"$python_bin" utils/eval.py --config-file "configs/$dataset.yaml" --output-dir "$output_root" --seed "$seed" --data_percentage "$percentage"
