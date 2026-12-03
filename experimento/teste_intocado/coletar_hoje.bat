@echo off
REM Coleta diaria do teste intocado. Rode uma vez por dia, de 17/10 a 30/10/2026.
cd /d "%~dp0..\.."
call "%~dp0preparar_ambiente.bat" auto || goto :fim
REM Uma pasta de dia vazia = coleta interrompida antes de salvar (PC desligado/dormiu). rd sem /s so apaga pasta vazia, entao pastas com dados nunca sao tocadas.
for /d %%D in (experimento\teste_intocado\coletas\20*) do rd "%%D" 2>nul && echo Pasta vazia de coleta interrompida removida: %%~nxD
.venv\Scripts\python.exe -u experimento\teste_intocado\executar_coleta.py
:fim
pause
