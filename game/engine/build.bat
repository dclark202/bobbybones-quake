@echo off
rem Build the physics engine's library (qsim5.dll: 2026-12-12, with qsim_save_one and qsim_load_one; the library before them was qsim.dll) with MSVC (Build Tools 2022) from sim_api.c and q3\.
rem   game\engine\build.bat <output folder>        (default: data\game at the repository's root; the objects go to <output>\build)
rem The same compiler flags as the first repository's sim\build.bat.
setlocal
set SRC=%~dp0
set OUT=%~1
if "%OUT%"=="" set OUT=%~dp0..\..\data\game
rem The compiler: any Visual Studio 2022 install with the C++ tools (Build Tools, Community, ...), found by Microsoft's vswhere
set VSW=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
set VS=
if exist "%VSW%" for /f "usebackq delims=" %%i in (`"%VSW%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if "%VS%"=="" set VS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools
if not exist "%VS%\VC\Auxiliary\Build\vcvars64.bat" (echo no Visual Studio C++ tools found: install Build Tools 2022 with "Desktop development with C++" & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist "%OUT%\build" mkdir "%OUT%\build"
cd /d "%SRC%"
cl /nologo /O2 /LD /MD /W2 /D_CRT_SECURE_NO_WARNINGS /DNDEBUG /Fo"%OUT%\build\\" /Fe:"%OUT%\qsim5.dll" ^
  sim_api.c q3\bg_pmove.c q3\bg_slidemove.c q3\bg_misc.c q3\q_math.c q3\q_shared.c ^
  q3\cm_load.c q3\cm_patch.c q3\cm_polylib.c q3\cm_test.c q3\cm_trace.c || exit /b 1
echo built %OUT%\qsim5.dll
