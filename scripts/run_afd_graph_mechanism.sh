#!/usr/bin/env bash
# Launch the frozen-input mechanism experiment on CPU, detached with nohup.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
if [ ! -x "$repo_root/.venv/bin/python" ]; then
  printf '找不到项目 Python：%s/.venv/bin/python\n' "$repo_root" >&2
  exit 1
fi
for required in \
  scripts/eval_afd_graph_mechanism.py \
  scripts/score_afd_graph_mechanism.py \
  cache/afd_formal_v1.r3zDsK/results/manifest.json \
  cache/afd_formal_v1.r3zDsK/results/review/review_pool_judged_confirmed.csv; do
  if [ ! -f "$repo_root/$required" ]; then
    printf '缺少输入文件：%s/%s\n' "$repo_root" "$required" >&2
    exit 1
  fi
done

mkdir -p "$repo_root/cache"
run_dir="$(mktemp -d "$repo_root/cache/afd_graph_mechanism.XXXXXX")"
nohup bash -c '
  env CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$1/.venv/bin/python" -u "$1/scripts/eval_afd_graph_mechanism.py" \
    --source-run "$1/cache/afd_formal_v1.r3zDsK/results" \
    --prior-judged "$1/cache/afd_formal_v1.r3zDsK/results/review/review_pool_judged_confirmed.csv" \
    --out "$2/results" --score-if-complete
  run_status=$?
  printf "%s\n" "$run_status" > "$2/exit_code"
  exit "$run_status"
' _ "$repo_root" "$run_dir" </dev/null >"$run_dir/run.log" 2>&1 &
job_pid=$!
printf '%s\n' "$job_pid" > "$run_dir/pid"
printf '%s\n' "$run_dir" > "$repo_root/cache/afd_graph_mechanism.latest_run"
printf '已启动后台实验，PID：%s\n实验目录：%s\n日志：%s/run.log\n' "$job_pid" "$run_dir" "$run_dir"
printf '结束后会生成 exit_code（0 表示计算阶段成功）；是否需要补充评审请看日志中的 pending 数量。\n'
