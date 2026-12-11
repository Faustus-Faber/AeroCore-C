@echo off
setlocal enabledelayedexpansion

REM Strictly keep all compiler temp & build artifacts off C:\
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "BUILD_DIR=%ROOT%\build"
set "TMP_DIR=%BUILD_DIR%\tmp"

if not exist "%BUILD_DIR%" mkdir "%BUILD_DIR%"
if not exist "%TMP_DIR%" mkdir "%TMP_DIR%"
set "TMP=%TMP_DIR%"
set "TEMP=%TMP_DIR%"

REM Load MSVC x64 environment from D:\Visual Studio\Community
if not defined VSCMD_VER (
    if exist "D:\Visual Studio\Community\VC\Auxiliary\Build\vcvars64.bat" (
        call "D:\Visual Studio\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
    ) else (
        echo [ERROR] vcvars64.bat not found at D:\Visual Studio\Community
        exit /b 1
    )
)

cmake -S "%ROOT%" -B "%BUILD_DIR%" -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_C_COMPILER=cl.exe ^
    -DCMAKE_CUDA_ARCHITECTURES=89 ^
    -DCMAKE_CUDA_FLAGS="--allow-unsupported-compiler"
if errorlevel 1 exit /b 1

cmake --build "%BUILD_DIR%" --parallel
if errorlevel 1 exit /b 1

if "%~1"=="test" (
    ctest --test-dir "%BUILD_DIR%" --output-on-failure
    if errorlevel 1 exit /b 1
)

echo [OK] AeroCore-C build succeeded in %BUILD_DIR%
endlocal
