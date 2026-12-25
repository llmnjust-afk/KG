#!/usr/bin/env bash
# Reuse the verified Conda runtime without changing it or the classical .venv.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
neural_env="$repo_root/.venv-neural"
base_python="${AFD_BASE_PYTHON:-$(command -v python3)}"

if [ ! -x "$base_python" ]; then
  printf '找不到神经实验基础 Python：%s\n' "$base_python" >&2
  exit 1
fi
if ! command -v flock >/dev/null 2>&1; then
  printf '缺少 flock；请先安装 util-linux。\n' >&2
  exit 1
fi
mkdir -p "$repo_root/cache"
exec 9>"$repo_root/cache/afd_neural.setup.lock"
printf '等待神经环境准备锁……\n'
flock 9

export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${AFD_THREADS:-1}" OMP_NUM_THREADS="${AFD_THREADS:-1}"
export MKL_NUM_THREADS="${AFD_THREADS:-1}" TOKENIZERS_PARALLELISM=false

# This same check runs before and after creating the isolated entry-point env.
# Do not silently upgrade a dependency: that would change the frozen protocol.
check_runtime() {
  "$1" - "$repo_root" "${2:-}" "$base_python" <<'PY'
import importlib.metadata
import json
import platform
import sys
import sysconfig
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1]).resolve()
env = Path(sys.argv[2]).resolve() if sys.argv[2] else None
base_python = Path(sys.argv[3]).resolve()
expected = {
    "torch": "2.2.0", "transformers": "4.39.0",
    "huggingface-hub": "0.21.4", "safetensors": "0.4.2",
    "tokenizers": "0.15.2", "numpy": "1.26.4", "scipy": "1.12.0",
    "scikit-learn": "1.4.1.post1", "pandas": "2.2.1",
    "networkx": "3.1", "PyYAML": "6.0.1",
}
errors = []
if platform.python_version() != "3.12.2":
    errors.append(f"Python: expected 3.12.2; found {platform.python_version()}")
actual = {}
for package, version in expected.items():
    try:
        actual[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        actual[package] = None
    if actual[package] != version:
        errors.append(f"{package}: expected {version}; found {actual[package]}")
if errors:
    raise SystemExit("Frozen neural runtime mismatch; no packages were changed:\n" + "\n".join(errors))

import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

if env is not None:
    if Path(sys.prefix).resolve() != env:
        raise SystemExit("Refusing to prepare a different Python environment")
    if Path(sys.base_prefix).resolve() != base_python.parent.parent:
        raise SystemExit("Existing .venv-neural uses a different base interpreter")
    purelib = Path(sysconfig.get_path("purelib")).resolve()
    if not purelib.is_relative_to(env):
        raise SystemExit("Refusing to write outside .venv-neural")
    # Only this new venv receives the project source path; no editable install
    # and no dependency installation modifies the pre-existing environments.
    source = root / "src"
    if not (source / "kgor" / "__init__.py").is_file():
        raise SystemExit(f"Missing project source: {source}")
    (purelib / "afd_kgor_source.pth").write_text(str(source) + "\n", encoding="utf-8")
    sys.path.insert(0, str(source))
    import kgor
    if not Path(kgor.__file__).resolve().is_relative_to(source):
        raise SystemExit("kgor resolves outside the current repository")
    ready = {
        "protocol": "afd-neural-runtime-v1", "repo_root": str(root),
        "venv": str(env), "base_python": str(base_python),
        "python": platform.python_version(), "packages": actual,
        "environment_mode": "venv-with-verified-conda-system-site-packages",
        "cuda_build": torch.version.cuda,
        "cuda_available_at_setup": torch.cuda.is_available(),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    temporary = env / ".afd-neural-ready.json.tmp"
    temporary.write_text(json.dumps(ready, indent=2) + "\n", encoding="utf-8")
    temporary.replace(env / ".afd-neural-ready.json")
print(f"Verified Python {platform.python_version()}, torch {torch.__version__}, "
      f"transformers {actual['transformers']}; CUDA available: {torch.cuda.is_available()}", flush=True)
PY
}

printf '核验基础环境精确版本及真实 import……\n'
check_runtime "$base_python"
if [ ! -e "$neural_env" ]; then
  printf '创建独立入口环境：%s\n' "$neural_env"
  "$base_python" -m venv --system-site-packages "$neural_env"
elif [ ! -f "$neural_env/pyvenv.cfg" ] || [ ! -x "$neural_env/bin/python" ]; then
  printf '%s 已存在但不是完整 venv；请检查后再运行，不会自动删除。\n' "$neural_env" >&2
  exit 1
fi
check_runtime "$neural_env/bin/python" "$neural_env"
printf '神经环境已准备：%s/bin/python\n' "$neural_env"
printf '版本记录：%s/.afd-neural-ready.json\n' "$neural_env"
