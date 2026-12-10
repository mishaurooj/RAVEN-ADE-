@echo off
cd /d "%~dp0"
python recover_metrics.py --source outputs_final --out outputs_recovered_v2 --device cuda
pause
