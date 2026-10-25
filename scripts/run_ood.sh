#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: bash scripts/run_ood.sh SOURCE TARGET SOURCE_OUTPUT_ROOT [SEED]" >&2
  exit 2
fi

source_dataset="$1"
target_dataset="$2"
output_root="$3"
seed="${4:-666}"
case "$source_dataset:$target_dataset" in
  BUSI:BUSBRA|BUSI:BUSUC|BUSI:BUID|BUSI:UDIAT|Kvasir:ColonDB|Kvasir:ClinicDB|Kvasir:CVC300|Kvasir:BKAI|BTMRI:BRISC|ISIC:UWaterlooSkinCancer) ;;
  *) echo "Unsupported source-to-target pair: $source_dataset -> $target_dataset" >&2; exit 2 ;;
esac
[[ -f "configs/$target_dataset.yaml" ]] || { echo "Missing target config" >&2; exit 2; }
checkpoint="$output_root/$source_dataset/trained_models/seed$seed/MedCLIPSeg_unimedclip_ViT-B-16_MAIL_FGAlignConstrained_latest.pth"
[[ -s "$checkpoint" ]] || { echo "Source latest checkpoint missing: $checkpoint" >&2; exit 2; }
python_bin="${PYTHON:-python}"
command -v "$python_bin" >/dev/null || { echo "Python not found: $python_bin" >&2; exit 2; }

"$python_bin" test.py --config-file "configs/$target_dataset.yaml" --output-dir "$output_root" --source_dataset "$source_dataset" --seed "$seed"
"$python_bin" utils/eval.py --config-file "configs/$target_dataset.yaml" --output-dir "$output_root" --seed "$seed"
