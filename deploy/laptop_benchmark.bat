@echo off
REM One-command benchmark for a Windows laptop (tested target: Intel Core i5 6th gen, 8 GB DDR4, Intel HD/UHD graphics).
REM Usage: double-click, or run "deploy\laptop_benchmark.bat" from the repository root. Needs Python 3.10-3.13 on PATH.
cd /d "%~dp0\.."
if not exist .venv-deploy (
  python -m venv .venv-deploy || goto :err
  .venv-deploy\Scripts\python -m pip install -q --upgrade pip
  .venv-deploy\Scripts\python -m pip install -q --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 || goto :err
  .venv-deploy\Scripts\python -m pip install -q -r deploy\requirements-deploy.txt || goto :err
)
.venv-deploy\Scripts\python deploy\laptop_benchmark.py %*
goto :eof
:err
echo Setup failed - see the messages above.
