@echo off
cd /d "%~dp0"
echo ===========================================================================
echo   3D DX12 UMA Tech Demo: BEFORE (Legacy UMA) vs AFTER (Optimized UMA)
echo   Hotkeys: F1=BEFORE | F2=AFTER | 1-5=Toggle opts | V=PSNR/SSIM Evaluator
echo ===========================================================================
if exist "target\release\bcpack-uma-before-after.exe" (
    target\release\bcpack-uma-before-after.exe %*
) else (
    cargo run --release --bin bcpack-uma-before-after -- %*
)
if errorlevel 1 exit /b 1
if "%~1"=="" pause
