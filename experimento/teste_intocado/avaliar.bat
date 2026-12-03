@echo off
REM Avaliacao UNICA. So funciona a partir de 31/10/2026 e apenas uma vez.
cd /d "%~dp0..\.."
call "%~dp0preparar_ambiente.bat" auto || goto :fim
.venv\Scripts\python.exe experimento\teste_intocado\avaliar.py
:fim
pause
