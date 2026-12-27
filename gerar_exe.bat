@echo off
rem Gera dist\816 Sound Studio\816 Sound Studio.exe
cd /d "%~dp0"
.venv\Scripts\python -m PyInstaller --noconfirm --log-level WARN --windowed ^
  --name "816 Sound Studio" --add-data "studio816\modelos;studio816\modelos" ^
  --collect-binaries onnxruntime ^
  --exclude-module tkinter --exclude-module matplotlib --exclude-module pytest iniciar.py
