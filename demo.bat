@echo off
rem Demonstracao do projeto: usa o Python do venv direto, sem precisar ativa-lo.
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist "venv\Scripts\python.exe" (
  echo Ambiente virtual nao encontrado em venv\. Veja "Como Executar" no README.
  pause
  exit /b 1
)
"venv\Scripts\python.exe" -m src.inference.demo %*
set CODIGO=%ERRORLEVEL%
rem Sem argumentos (duplo clique): mantem a janela aberta no final
if "%~1"=="" pause
exit /b %CODIGO%
