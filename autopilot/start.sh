#!/bin/bash
# Keeps the Mac awake while it works. Leave it plugged in with the lid open.
cd "$(dirname "$0")/.." || exit 1
exec caffeinate -is node autopilot/run.mjs "$@"
