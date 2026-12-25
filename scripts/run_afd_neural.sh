#!/usr/bin/env bash
# One-command, detached neural-baseline supplement for the frozen AfD study.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo_root"
device="${AFD_DEVICE:-cpu}"
batch_size="${AFD_BATCH_SIZE:-8}"
threads="${AFD_THREADS:-1}"
case "$device" in
  cpu|cuda) ;;
  *) printf 'AFD_DEVICE 只能为 cpu 或 cuda；收到：%s\n' "$device" >&2; exit 2 ;;
esac
for value in "$batch_size" "$threads"; do
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    printf 'AFD_BATCH_SIZE 和 AFD_THREADS 必须为正整数。\n' >&2
    exit 2
  fi
done

if [ "${1:-}" = --worker ]; then
  if [ "$#" -ne 2 ] || [ ! -d "$2" ]; then
    printf '后台任务缺少有效实验目录。\n' >&2
    exit 2
  fi
  run_dir="$(cd -- "$2" && pwd -P)"
  case "$run_dir" in
    "$repo_root"/cache/afd_neural.*) ;;
    *) printf '拒绝使用项目 cache 之外的后台实验目录。\n' >&2; exit 2 ;;
  esac
  trap 'run_status=$?; trap - EXIT; printf "%s\n" "$run_status" > "$run_dir/exit_code"; exit "$run_status"' EXIT
  trap 'exit 143' TERM
  trap 'exit 130' INT
  export AFD_DEVICE="$device" AFD_BATCH_SIZE="$batch_size" AFD_THREADS="$threads"
  export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
  export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-90}"
  export OPENBLAS_NUM_THREADS="$threads" OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
  if [ "$device" = cpu ]; then
    export CUDA_VISIBLE_DEVICES=""
  fi
  printf '开始时间：%s\n设备：%s；batch size：%s；线程数：%s\n' "$(date -u +%FT%TZ)" "$device" "$batch_size" "$threads"
  printf '阶段 1/2：准备并核验独立神经环境。\n'
  bash "$repo_root/scripts/setup_afd_neural.sh"
  cp "$repo_root/.venv-neural/.afd-neural-ready.json" "$run_dir/runtime.json"
  date -u +%FT%TZ > "$run_dir/setup.complete"
  printf '阶段 2/2：下载或复用固定版本权重，生成两种神经方法的排名及补充评审池。\n'
  "$repo_root/.venv-neural/bin/python" -u "$repo_root/scripts/eval_afd_neural.py" \
    --source-run "$repo_root/cache/afd_graph_mechanism.8cYK3X/results" \
    --prior-judged "$repo_root/cache/afd_graph_mechanism.8cYK3X/results/review/review_pool_judged.csv" \
    --labels "$repo_root/data/afd/formal_test_v1/frozen_labels_v1" \
    --raw "$repo_root/raw/wiki-articles-for-deletion-corpus/utterances.jsonl" \
    --model-lock "$repo_root/configs/afd_neural_models_v1.json" \
    --model-cache "$repo_root/cache/huggingface" \
    --device "$device" --batch-size "$batch_size" --threads "$threads" \
    --out "$run_dir/results" --score-if-complete
  printf '计算阶段成功结束：%s\n' "$(date -u +%FT%TZ)"
  exit 0
fi

if [ "$#" -ne 0 ]; then
  printf '用法：bash scripts/run_afd_neural.sh；可配置 AFD_DEVICE、AFD_BATCH_SIZE、AFD_THREADS。\n' >&2
  exit 2
fi
for command in nohup flock; do
  if ! command -v "$command" >/dev/null 2>&1; then
    printf '缺少命令：%s\n' "$command" >&2
    exit 1
  fi
done
for required in \
  scripts/setup_afd_neural.sh \
  scripts/eval_afd_neural.py \
  scripts/afd_neural_models.py \
  scripts/score_afd_neural_pool.py \
  configs/afd_neural_models_v1.json \
  cache/afd_graph_mechanism.8cYK3X/results/manifest.json \
  cache/afd_graph_mechanism.8cYK3X/results/review/review_pool_judged.csv \
  data/afd/formal_test_v1/frozen_labels_v1/manifest.json \
  raw/wiki-articles-for-deletion-corpus/utterances.jsonl; do
  if [ ! -f "$repo_root/$required" ]; then
    printf '缺少输入文件：%s/%s\n' "$repo_root" "$required" >&2
    exit 1
  fi
done

mkdir -p "$repo_root/cache"
run_dir="$(mktemp -d "$repo_root/cache/afd_neural.XXXXXX")"
nohup bash "$repo_root/scripts/run_afd_neural.sh" --worker "$run_dir" \
  </dev/null >"$run_dir/run.log" 2>&1 &
job_pid=$!
printf '%s\n' "$job_pid" > "$run_dir/pid"
latest_tmp="$(mktemp "$repo_root/cache/.afd_neural.latest_run.XXXXXX")"
printf '%s\n' "$run_dir" > "$latest_tmp"
mv "$latest_tmp" "$repo_root/cache/afd_neural.latest_run"
printf '已启动后台实验，PID：%s\n实验目录：%s\n日志：%s/run.log\n' "$job_pid" "$run_dir" "$run_dir"
printf '默认使用 CPU；首次运行会准备环境和下载固定版本模型。\n'
printf 'exit_code=0 表示计算阶段完成；新候选仍可能需要补充人工评审，请查看日志中的 pending 数量。\n'
