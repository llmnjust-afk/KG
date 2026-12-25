#!/usr/bin/env bash
#SBATCH --job-name=afd-acl-g1
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --dependency=singleton
#SBATCH --output=cache/afd_acl_generalization_%j.log
#SBATCH --open-mode=append

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?请在 KG 根目录用 sbatch 提交}"
cd "${SLURM_SUBMIT_DIR:?}"
trap 'rc=$?; printf "%s  exit_code=%s\n" "$(date -Is)" "$rc"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
step=${1-check}
if (( $# > 1 )); then
    echo "请只指定一个阶段" >&2
    exit 2
fi
case "$step" in
    check|prepare|verify|adjudicate|freeze|rank|score) ;;
    *) echo "未知阶段 $step" >&2; exit 2 ;;
esac
printf '%s  job=%s  step=%s\n' "$(date -Is)" "$SLURM_JOB_ID" "$step"
.venv/bin/python -B -u scripts/run_afd_acl_generalization.py "$step"
