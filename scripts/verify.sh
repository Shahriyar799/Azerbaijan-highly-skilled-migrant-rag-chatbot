#!/usr/bin/env sh
set -eu
python -m compileall -q app scripts gradio tests
python -m unittest discover -v
