@echo off
cd /d "%~dp0"
python run_tnsm_baselines.py --source outputs_final --out outputs_tnsm --device cuda
if errorlevel 1 echo Run stopped. Read the error before choosing a new output directory.
pause
