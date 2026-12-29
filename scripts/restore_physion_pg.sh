#!/usr/bin/env bash
set -euo pipefail
exec /usr/bin/python3 /home/andrew/physion/scripts/restore_physion_pg.py "$@"
