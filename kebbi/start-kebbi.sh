#!/bin/sh
# Runs 小慈 for Kebbi on a Linux server, beside the MedCare Docker containers (README: "On another server").
cd "$(dirname "$0")" || exit 1
HOME="$PWD/home" PYTHONUTF8=1 exec venv/bin/python -m host "$@"
