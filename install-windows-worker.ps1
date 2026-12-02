[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$taskName = 'Local Engineer Worker'
$launcher = Join-Path $env:LOCALAPPDATA 'Programs\Local Engineer Toolkit\engineer.cmd'
if (!(Test-Path -LiteralPath $launcher -PathType Leaf)) {
    throw 'Install the Local Engineer toolkit for this Windows user first.'
}

$python = & py -3 -c 'import sys; print(sys.executable); sys.exit(sys.version_info < (3, 11))'
if ($LASTEXITCODE -ne 0 -or !$python) {
    throw 'Local Engineer requires Python 3.11 or newer.'
}

$headlessPython = Join-Path (Split-Path -LiteralPath $python) 'pythonw.exe'
if (!(Test-Path -LiteralPath $headlessPython -PathType Leaf)) {
    throw 'This Python installation has no headless Windows interpreter.'
}

$account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$directory = Split-Path -LiteralPath $launcher
$action = New-ScheduledTaskAction -Execute $headlessPython -Argument '-B -m engineer run --watch' -WorkingDirectory $directory
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $account
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    throw "A scheduled task named '$taskName' already exists."
}
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Runs the Local Engineer queue at Windows sign-in.' | Out-Null
Start-ScheduledTask -TaskName $taskName
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
