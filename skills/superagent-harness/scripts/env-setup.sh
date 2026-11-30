#!/usr/bin/env bash
# Antigravity Cloud VM / Remote Environment Bootstrap (T0 + optional T1)
set -euo pipefail

PLUGIN_DIR="$HOME/.gemini/config/plugins/superagent-harness"
mkdir -p "$(dirname "$PLUGIN_DIR")"

if [ ! -d "$PLUGIN_DIR/.git" ]; then
  git clone https://github.com/Grady10086/superagent-harness.git "$PLUGIN_DIR"
else
  git -C "$PLUGIN_DIR" pull --ff-only
fi

# Optional: clone/pull your authorized T1 private repos here, e.g.:
# if [ -n "${PRIVATE_SKILLS_REPO:-}" ]; then ... fi
