@echo off
rem For Vulkan games: run_game.bat without the DirectX 12 files.
setlocal
set "GTX16_VULKAN=1"
call "%~dp0run_game.bat" %*
