@echo off
rem Double-click once. After that, every "git am" in this folder also builds.
cd /d "%~dp0"
if not exist ".git\" goto nogit
if not exist ".git\hooks" mkdir ".git\hooks"
copy /y "scripts\post-applypatch" ".git\hooks\post-applypatch" >nul || goto fail
echo Auto build is ON.
pause
exit /b 0
:nogit
echo This folder is not a git clone.
pause
exit /b 1
:fail
echo Could not turn auto build on.
pause
exit /b 1
