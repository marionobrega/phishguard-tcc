@echo off
REM Versao sem pausa, usada pela tarefa agendada. A saida vai para coletas\log_automatico.txt.
cd /d "%~dp0..\.."
if not exist experimento\teste_intocado\coletas mkdir experimento\teste_intocado\coletas
set LOG=experimento\teste_intocado\coletas\log_automatico.txt
echo ===== %date% %time% ===== >> "%LOG%"
call "%~dp0preparar_ambiente.bat" auto >> "%LOG%" 2>&1 || exit /b 1
REM Uma pasta de dia vazia = coleta interrompida antes de salvar (PC desligado/dormiu). rd sem /s so apaga pasta vazia, entao pastas com dados nunca sao tocadas.
for /d %%D in (experimento\teste_intocado\coletas\20*) do rd "%%D" 2>nul && echo Pasta vazia de coleta interrompida removida: %%~nxD>> "%LOG%"
.venv\Scripts\python.exe -u experimento\teste_intocado\executar_coleta.py >> "%LOG%" 2>&1
exit /b %errorlevel%
