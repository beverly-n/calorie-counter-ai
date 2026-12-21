#!/bin/zsh
set -eu

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  print -u2 'This launcher needs an Apple Silicon Mac for the MLX backend.'
  exit 1
fi
if (( $# > 1 )); then
  print -u2 'Usage: zsh ./run-local.command [local-model-directory]'
  exit 1
fi

# Finder does not load the shell profile that normally puts uv on PATH.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  print -u2 'uv is missing. Install uv using https://docs.astral.sh/uv/, then run this launcher again.'
  exit 1
fi

model_arg="${1:-}"
if [[ -n "$model_arg" && "$model_arg" != /* && "$model_arg" != '~'* ]]; then
  model_arg="$PWD/$model_arg"
fi
repo_dir="${0:A:h}"
cd "$repo_dir"
export UV_PROJECT_ENVIRONMENT="$repo_dir/.venv"
export GRADIO_ANALYTICS_ENABLED=False
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1

print 'Checking the locked local MLX environment...'
if ! uv sync --frozen --extra mlx; then
  print -u2 'Environment setup failed. See the uv error above and the README Local setup section.'
  exit 1
fi

# Reuse this app, but do not mistake an unrelated service for the calorie app.
probe=0
"$repo_dir/.venv/bin/python" - <<'PY' || probe=$?
import json
import socket
import sys
import urllib.error
import urllib.request

url = "http://127.0.0.1:7860"
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{url}/config", timeout=2) as response:
        config = json.load(response)
except (urllib.error.URLError, TimeoutError, ValueError):
    with socket.socket() as connection:
        connection.settimeout(1)
        sys.exit(2 if connection.connect_ex(("127.0.0.1", 7860)) == 0 else 1)
sys.exit(0 if isinstance(config, dict) and config.get("title") == "Meal calorie experiment" else 2)
PY

show_usage() {
  print 'Open http://127.0.0.1:7860 in your browser.'
  print 'Try: 100 g cooked white rice and 150 g roasted chicken breast'
  print 'The saved adapter check returned 377.5 kcal. Review every extracted food and amount.'
}
if (( probe == 0 )); then
  print 'The meal calorie app is already running. No second server was started.'
  show_usage
  exit 0
elif (( probe != 1 )); then
  print -u2 'Port 7860 is occupied by another service or an unrecognized app. Stop it before retrying.'
  exit 1
fi

model_path="$("$repo_dir/.venv/bin/python" - "$model_arg" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from calorie_counter.runtime import BASE_MODEL, BASE_REVISION

try:
    model = (
        Path(sys.argv[1]).expanduser()
        if sys.argv[1]
        else Path(snapshot_download(
            repo_id=BASE_MODEL, revision=BASE_REVISION, local_files_only=True
        ))
    )
    if not (model / "config.json").is_file():
        raise ValueError("The model directory must contain config.json.")
except Exception as error:
    print(f"Local model unavailable: {error}", file=sys.stderr)
    print("Download the pinned base explicitly, as described in README Local setup:", file=sys.stderr)
    print(f"uv run hf download {BASE_MODEL} --revision {BASE_REVISION}", file=sys.stderr)
    print("Then rerun this launcher, optionally passing the downloaded directory.", file=sys.stderr)
    sys.exit(1)
print(model.resolve())
PY
)" || exit 1

show_usage
print 'Starting the local server. Keep this Terminal window open; press Control-C to stop it.'
exec "$repo_dir/.venv/bin/calorie-counter" serve --model "$model_path" --adapter artifacts/lora --backend mlx
