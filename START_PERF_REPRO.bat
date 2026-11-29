@echo off
cd /d "%~dp0"
echo =======================================================================
echo   BCPack GPU SDK - Real-Workload Performance Repro & Parameter Tuner
echo =======================================================================
if exist "target\release\bcpack-perf-repro.exe" (
    target\release\bcpack-perf-repro.exe %*
) else (
    cargo run --release --bin bcpack-perf-repro -- %*
)
if errorlevel 1 exit /b 1
if "%~1"=="" pause
