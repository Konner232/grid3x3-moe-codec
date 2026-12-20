@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PY=C:\Users\Konrad\AppData\Local\Programs\Python\Python311\python.exe
echo Starte Qwen3-30B-A3B (3x3-Gitter Triton Engine) auf http://127.0.0.1:7861 ...
start "" http://127.0.0.1:7861
"%PY%" -u web_ui_30b.py
pause
