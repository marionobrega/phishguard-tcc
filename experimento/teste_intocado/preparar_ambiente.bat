@echo off
REM Cria o ambiente .venv na pasta do projeto e instala as bibliotecas (so na primeira vez).
cd /d "%~dp0..\.."
echo Pasta do projeto: %cd%
if not exist experimento\teste_intocado\coletar.py (
  echo ERRO: esta copia nao esta dentro do projeto. Use os arquivos da pasta
  echo Projeto_Final_Revisado_8\experimento\teste_intocado ^(a que tem coletar.py e protocolo.json^).
  if "%~1"=="" pause
  exit /b 1
)
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import bs4, requests, tldextract, pandas, sklearn, joblib, scipy" 2>nul && (echo Ambiente pronto. & (if "%~1"=="" pause) & exit /b 0)
  goto :instalar
)
echo Criando o ambiente Python do projeto...
py -3.13 -m venv .venv 2>nul || py -3.12 -m venv .venv 2>nul || py -m venv .venv 2>nul || python -m venv .venv
if not exist .venv\Scripts\python.exe (
  echo ERRO: nao consegui criar o ambiente. Verifique se o Python esta instalado ^(python.org, marcar "Add to PATH"^).
  if "%~1"=="" pause
  exit /b 1
)
:instalar
.venv\Scripts\python.exe --version
echo Instalando as bibliotecas (pode levar alguns minutos)...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r experimento\teste_intocado\requirements-teste.txt
if errorlevel 1 (
  echo ERRO na instalacao. Copie esta tela e mande para revisao.
  if "%~1"=="" pause
  exit /b 1
)
echo Ambiente pronto.
if "%~1"=="" pause
exit /b 0
