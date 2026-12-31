@echo off
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
rem Remove this test's earlier logs. Those of run_test.bat stay, to be sent together.
del /q logs\gtx16_dx12*.* logs\vkd3d*.* logs\*_dxgi.log logs.zip 2>nul
set "VK_ADD_LAYER_PATH=%~dp0."
set "VK_INSTANCE_LAYERS=VK_LAYER_GTX16_rt"
set "GTX16_LOG=%~dp0logs\gtx16_dx12_layer.log"
set "VKD3D_DEBUG=info"
set "GTX16_TRIANGLE=1"
set "DXVK_LOG_PATH=%~dp0logs"
rem DXVK hides NVIDIA cards by default. The test looks for one.
set "DXVK_ENABLE_NVAPI=1"
set "VKD3D_LOG_FILE=%~dp0logs\vkd3d.log"
del logs\gtx16_dx12_layer.log logs\vkd3d.log 2>nul
rem With admin rights Vulkan ignores VK_ADD_LAYER_PATH. Then list the layer in
rem the registry while the test runs. Only programs that ask for it use it.
set "KEY=HKLM\SOFTWARE\Khronos\Vulkan\ExplicitLayers"
set "ADMIN="
net session >nul 2>&1 && set "ADMIN=1"
if defined ADMIN reg add "%KEY%" /v "%~dp0gtx16_layer.json" /t REG_DWORD /d 0 /f >nul
rem Also save the shaders vkd3d-proton makes, to see how they name the scene.
if exist logs\shaders rmdir /s /q logs\shaders
mkdir logs\shaders
set "VKD3D_SHADER_CACHE_PATH=0"
set "VKD3D_SHADER_DUMP_PATH=%~dp0logs\shaders"
dx12\gtx16_dx12test.exe > logs\gtx16_dx12test.txt 2>&1
set "VKD3D_SHADER_DUMP_PATH="
rem And once more, without the driver's own build.
set "GTX16_SKIP_DRIVER=1"
set "GTX16_LOG=%~dp0logs\gtx16_dx12_layer_skip.log"
del logs\gtx16_dx12_layer_skip.log 2>nul
dx12\gtx16_dx12test.exe > logs\gtx16_dx12test_skip.txt 2>&1
set "GTX16_SKIP_DRIVER="
if defined ADMIN reg delete "%KEY%" /v "%~dp0gtx16_layer.json" /f >nul
type logs\gtx16_dx12test.txt
echo.
echo Without the driver's own build:
type logs\gtx16_dx12test_skip.txt
echo.
if exist logs\gtx16_dx12_layer.log (findstr /c:"layer loaded" /c:"engine:" /c:"GPU:" /c:"ray" /c:"object" /c:"scene" logs\gtx16_dx12_layer.log) else (echo The layer was NOT loaded.)
echo.
powershell -NoProfile -Command "Compress-Archive -Path 'logs\*' -DestinationPath 'logs.zip' -Force"
echo Logs are in the 'logs' folder and in logs.zip
rem Close by itself only if both runs passed and the layer was loaded.
set "BAD="
findstr /c:"RESULT: PASS" logs\gtx16_dx12test.txt >nul || set "BAD=1"
findstr /c:"RESULT: PASS" logs\gtx16_dx12test_skip.txt >nul || set "BAD=1"
if not exist logs\gtx16_dx12_layer.log set "BAD=1"
if defined BAD (pause) else (timeout /t 3 >nul)
