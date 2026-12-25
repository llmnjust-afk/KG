#!/usr/bin/env bash
#SBATCH --job-name=afd-acl-h1
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --dependency=singleton
#SBATCH --output=cache/afd_acl_holdout_%j.log
#SBATCH --open-mode=append

set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?请在 KG 根目录用 sbatch 提交}"
cd "${SLURM_SUBMIT_DIR:?}"
trap 'rc=$?; printf "%s  exit_code=%s\n" "$(date -Is)" "$rc"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

step=${1-prepare}
if (( $# > 1 )); then
    echo "请只指定一个阶段" >&2
    exit 2
fi
case "$step" in
    prepare|check|verify|adjudicate|freeze|score) python=.venv/bin/python ;;
    rank) python=.venv-neural/bin/python ;;
    *) echo "未知阶段 $step" >&2; exit 2 ;;
esac
printf '%s  job=%s  node=%s  step=%s\n' "$(date -Is)" "$SLURM_JOB_ID" "$(hostname)" "$step"
"$python" -B -u scripts/run_afd_acl_holdout.py "$step"
