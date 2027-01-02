@echo off
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
del /q logs\*.* logs.zip 2>nul
rem A folder of its own for the saved shaders, so the game's file is not touched.
if exist logs\saved rmdir /s /q logs\saved
mkdir logs\saved
set "LOCALAPPDATA=%~dp0logs\saved"
set "VK_ADD_LAYER_PATH=%~dp0."
set "VK_INSTANCE_LAYERS=VK_LAYER_GTX16_rt"
set "GTX16_TRIANGLE=1"
rem NVIDIA's ray tracing, as in the game. The program waits, so every shader gets built.
set "GTX16_DRIVER_RT=1"
set "GTX16_NO_OWN_SCENE=1"
set "GTX16_DRIVER_WAIT=1"
set "DXVK_ENABLE_NVAPI=1"
set "DXVK_LOG_PATH=%~dp0logs"
rem Without vkd3d-proton's own cache, which would hide ours.
set "VKD3D_SHADER_CACHE_PATH=0"
rem With admin rights Vulkan ignores VK_ADD_LAYER_PATH.
set "KEY=HKLM\SOFTWARE\Khronos\Vulkan\ExplicitLayers"
set "ADMIN="
net session >nul 2>&1 && set "ADMIN=1"
if defined ADMIN reg add "%KEY%" /v "%~dp0gtx16_layer.json" /t REG_DWORD /d 0 /f >nul
for %%N in (1 2) do call :run %%N
if defined ADMIN reg delete "%KEY%" /v "%~dp0gtx16_layer.json" /f >nul
powershell -NoProfile -Command "Compress-Archive -Path 'logs\*' -DestinationPath 'logs.zip' -Force"
echo.
echo Send back logs.zip
pause
exit /b

:run
set "GTX16_LOG=%~dp0logs\saved_run%1.log"
set "VKD3D_LOG_FILE=%~dp0logs\vkd3d_run%1.log"
dx12\gtx16_dx12test.exe > logs\saved_run%1.txt 2>&1
echo.
echo ---- Run %1 ----
type logs\saved_run%1.txt
findstr /c:"saved" /c:"compiling" logs\saved_run%1.log || echo No shader went through NVIDIA's ray tracing.
exit /b
