@echo off
REM Remove a tarefa agendada (use depois de 30/10 ou se quiser parar).
powershell -NoProfile -Command "Unregister-ScheduledTask -TaskName 'PhishGuard-Teste-Intocado' -Confirm:$false"
echo Coleta automatica desativada.
pause
