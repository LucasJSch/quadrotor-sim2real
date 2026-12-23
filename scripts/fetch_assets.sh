#!/usr/bin/env bash
# Fetch the Crazyflie 2 model from MuJoCo Menagerie (sparse checkout, model only).
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=third_party/mujoco_menagerie
if [ -d "$DEST/.git" ]; then
  git -C "$DEST" pull -q
else
  mkdir -p third_party
  git clone -q --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
  git -C "$DEST" sparse-checkout set bitcraze_crazyflie_2
fi
echo "Crazyflie model at $DEST/bitcraze_crazyflie_2"
