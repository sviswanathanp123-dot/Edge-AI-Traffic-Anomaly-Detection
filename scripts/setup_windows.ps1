# Run from the project folder in the VS Code terminal (PowerShell):
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#   .\scripts\setup_windows.ps1
$ErrorActionPreference = "Stop"
py -3.11 -m venv .venv 2>$null; if ($LASTEXITCODE -ne 0) { py -3 -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_model.py
python -m unittest discover -s tests -t . -v
Write-Host "Setup finished. Start the app with:  streamlit run app.py"
