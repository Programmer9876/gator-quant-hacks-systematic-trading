@echo off
REM build_msvc_asan.bat -- compiles an AddressSanitizer build with MSVC.
REM
REM Plain words: MinGW g++ (our everyday compiler) does not support
REM AddressSanitizer on this machine. AddressSanitizer is a tool that
REM instantly catches memory bugs (reading/writing past the end of an
REM array, using memory after it was freed, etc.) the moment they happen,
REM instead of letting them silently corrupt results. Microsoft's compiler
REM (cl.exe, from Visual Studio 2022) DOES support it on Windows, so this
REM script uses that instead, just for this one extra safety check.
REM
REM   /std:c++17          same language version as the normal build
REM   /O1                 light optimization (fully unoptimized code can
REM                       make AddressSanitizer unbearably slow)
REM   /Zi                 debug symbols, so error reports show real file
REM                       names and line numbers
REM   /fsanitize=address  turn on AddressSanitizer
REM   /openmp             keep the parallel-for loops enabled, so a
REM                       threading-related memory bug can be caught too
REM   /EHsc               normal C++ exception handling (this program
REM                       reports errors by throwing exceptions)
REM
REM Run this by double-clicking it, or from a plain cmd.exe window -- it
REM sets up the MSVC build environment itself (by calling vcvars64.bat), so
REM you do not need to already be inside a "Developer Command Prompt".
setlocal
cd /d "%~dp0"

call "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat"
if errorlevel 1 (
    echo Could not set up the MSVC build environment ^(vcvars64.bat failed^).
    exit /b 1
)

if not exist build_asan mkdir build_asan

cl /std:c++17 /O1 /Zi /fsanitize=address /openmp /EHsc ^
    /Fe:build_asan\ml_trainer_asan.exe ^
    /Fo:build_asan\ ^
    src\*.cpp

if errorlevel 1 (
    echo Build failed.
    exit /b 1
)
echo Built build_asan\ml_trainer_asan.exe
