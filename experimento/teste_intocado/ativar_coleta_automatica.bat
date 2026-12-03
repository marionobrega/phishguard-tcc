@echo off
REM Dois cliques para ativar a coleta automatica diaria.
cd /d "%~dp0..\.."
if not exist experimento\teste_intocado\coletar.py (
  echo ERRO: esta copia nao esta dentro do projeto. Use os arquivos da pasta
  echo Projeto_Final_Revisado_9\experimento\teste_intocado ^(a que tem coletar.py e protocolo.json^).
  pause
  exit /b 1
)
echo Pasta do projeto: %cd%
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0agendar_coleta.ps1"
pause
