@echo off
cd /d "%~dp0"
python run_revision.py --profile full --device cuda --out outputs_final
if errorlevel 1 (
  echo Run failed. Check the console and outputs_final\run.log. No completion marker means incomplete results.
  exit /b 1
)
echo Full run completed. Read outputs_final\RESULTS.md
