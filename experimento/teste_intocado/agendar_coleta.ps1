# Cria a tarefa agendada da coleta diaria (17/10 a 30/10/2026, as 10h).
# Se o computador estiver desligado nesse horario, a coleta roda assim que ele ligar.
# Roda com a janela escondida pelo PowerShell (sem .vbs, que antivirus costumam remover).
$bat = Join-Path $PSScriptRoot "coletar_automatico.bat"
$acao = New-ScheduledTaskAction -Execute "powershell.exe" `
  -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command `"& '$bat'; exit `$LASTEXITCODE`""
$gatilho = New-ScheduledTaskTrigger -Daily -At ([datetime]"2026-10-17T10:00:00")
$gatilho.EndBoundary = "2026-10-31T00:00:00"
$config = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -WakeToRun `
  -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -DontStopOnIdleEnd -MultipleInstances IgnoreNew -Priority 4 `
  -ExecutionTimeLimit (New-TimeSpan -Hours 2) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName "PhishGuard-Teste-Intocado" -Action $acao -Trigger $gatilho `
  -Settings $config -Description "Coleta diaria do teste intocado do TCC (17/10 a 30/10/2026)" -Force | Out-Null
Write-Host ""
Write-Host "Coleta automatica ativada: todo dia as 10h, de 17/10 a 30/10/2026."
Write-Host "Log de cada execucao: experimento\teste_intocado\coletas\log_automatico.txt"
Write-Host "Nao mova nem renomeie a pasta do projeto enquanto a coleta estiver ativa."
