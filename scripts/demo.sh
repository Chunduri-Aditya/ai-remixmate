#!/usr/bin/env bash
# Mix two songs with the real engine and check the result. See scripts/demo.py.
#   ./scripts/demo.sh                       two sample songs, made on the spot
#   ./scripts/demo.sh first.mp3 second.mp3  two songs of your own
#   ./scripts/demo.sh --split first.mp3 second.mp3  the same, split into stems first
#   ./scripts/demo.sh --silence 0.48        the sample songs, another silence before the second
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  echo "The Python packages are not installed yet. Run ./start.sh setup first." >&2
  exit 1
fi
exec "$ROOT/.venv/bin/python" "$ROOT/scripts/demo.py" "$@"
