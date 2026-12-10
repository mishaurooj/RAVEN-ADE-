@echo off
cd /d "%~dp0"
python run_revision.py --profile pilot --device cuda --out outputs_pilot
if errorlevel 1 exit /b 1
echo Pilot complete; do not use pilot metrics as publication results.
