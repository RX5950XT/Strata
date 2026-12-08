@echo off
setlocal
rem Strata native dashboard (upstream app/host): manages installed & custom local models, API server, monitor, chat & agent.
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "NODE_EXE=%USERPROFILE%\.local\node24\node.exe"
if not exist "%NODE_EXE%" (
  for /f "delims=" %%I in ('where node 2^>nul') do if not defined NODE_FOUND (
    set "NODE_EXE=%%I"
    set "NODE_FOUND=1"
  )
)
if not exist "%NODE_EXE%" (
  echo Node.js 24+ not found. Install Node 24 or put it in "%USERPROFILE%\.local\node24".
  pause
  exit /b 1
)

if not exist "%ROOT%\app\host\dist\index.html" (
  echo Building native dashboard UI ^(app\host\dist^)...
  pushd "%ROOT%\app\host"
  call npm run build
  if errorlevel 1 (
    popd
    pause
    exit /b 1
  )
  popd
)

set "STRATA_NATIVE_REPO=%ROOT%"
if exist "%ROOT%\.venv\Scripts\python.exe" set "STRATA_PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not defined STRATA_PORT set "STRATA_PORT=8791"
set "URL=http://127.0.0.1:%STRATA_PORT%"
set "OPEN_URL=%URL%/#/models"

rem If already running on STRATA_PORT, just open the browser.
powershell -NoProfile -Command "try { $null = Invoke-WebRequest -UseBasicParsing -Uri '%URL%/api/health' -TimeoutSec 2; exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
  start "" "%OPEN_URL%"
  exit /b 0
)

rem Start upstream app/host in background (hidden window) and wait until ready.
powershell -NoProfile -Command ^
  "$env:STRATA_NATIVE_REPO = '%ROOT%';" ^
  "if (Test-Path '%ROOT%\.venv\Scripts\python.exe') { $env:STRATA_PYTHON = '%ROOT%\.venv\Scripts\python.exe' };" ^
  "$env:STRATA_PORT = '%STRATA_PORT%';" ^
  "$env:STRATA_UI_MODE = 'browser';" ^
  "Start-Process -FilePath '%NODE_EXE%' -ArgumentList @('server/index.mjs','--dist','dist') -WorkingDirectory '%ROOT%\app\host' -WindowStyle Hidden;" ^
  "for ($i=0; $i -lt 40; $i++) { Start-Sleep -Milliseconds 250; try { $null = Invoke-WebRequest -UseBasicParsing -Uri '%URL%/api/health' -TimeoutSec 2; Start-Process '%OPEN_URL%'; exit 0 } catch {} };" ^
  "Start-Process '%OPEN_URL%'"
exit /b 0
