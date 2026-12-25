#!/usr/bin/env bash
#SBATCH --job-name=afd-acl-sens1
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --dependency=singleton
#SBATCH --output=cache/afd_acl_sensitivity_%j.log

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
trap 'rc=$?; printf "%s  exit_code=%s\n" "$(date -Is)" "$rc"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf '%s  job=%s  node=%s\n' "$(date -Is)" "${SLURM_JOB_ID:?}" "$(hostname)"
.venv/bin/python -B -u scripts/eval_afd_acl_holdout_sensitivity.py "$@"
