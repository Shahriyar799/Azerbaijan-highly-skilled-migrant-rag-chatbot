$ErrorActionPreference = 'Stop'
.\.venv\Scripts\python.exe -m compileall -q app scripts gradio tests
.\.venv\Scripts\python.exe -m unittest discover -v
