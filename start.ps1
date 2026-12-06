$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

$venvPython = ".\.venv\Scripts\python.exe"

& $venvPython -c "import fastapi, uvicorn, pydantic, streamlit" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $venvPython -m pip install -r requirements.lock.txt
}

& $venvPython run.py --load-demo @args
