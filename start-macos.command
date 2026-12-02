#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PATH
if ! python3 -I -c 'import sys, tomllib; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; then
  printf '%s\n' 'Local Engineer requires Python 3.11 or newer.' >&2
  exit 1
fi
if [ "$#" -eq 0 ]; then
  set -- doctor
fi
exec python3 -B -m engineer "$@"
