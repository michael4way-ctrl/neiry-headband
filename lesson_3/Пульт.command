#!/bin/zsh
cd "${0:A:h}" || exit 1
if [[ -x ../.venv/bin/python ]]; then
    exec ../.venv/bin/python panel.py "$@"
fi
exec python3 panel.py "$@"
