#!/bin/zsh
cd "${0:A:h}" || exit 1
if [[ -f .serial ]]; then
    export HEADBAND_SERIAL="$(<.serial)"
fi
exec python3 alpha_car.py "$@"
