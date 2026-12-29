@echo off
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
rem Remove the logs of earlier runs, so only new ones are sent.
del /q logs\*.* logs.zip 2>nul
set "VK_ADD_LAYER_PATH=%~dp0."
set "VK_INSTANCE_LAYERS=VK_LAYER_GTX16_rt"
set "GTX16_LOG=%~dp0logs\gtx16_layer.log"
del logs\gtx16_layer.log 2>nul
rem Trace the rays of this test against the triangles the test program builds (stage 4).
set "GTX16_TRIANGLE=1"
rem Also measure the speed with a bigger scene.
set "GTX16_BENCH=1"
rem With admin rights Vulkan ignores VK_ADD_LAYER_PATH. Then list the layer in
rem the registry while the test runs. Only programs that ask for it use it.
set "KEY=HKLM\SOFTWARE\Khronos\Vulkan\ExplicitLayers"
set "ADMIN="
net session >nul 2>&1 && set "ADMIN=1"
if defined ADMIN reg add "%KEY%" /v "%~dp0gtx16_layer.json" /t REG_DWORD /d 0 /f >nul
gtx16_test.exe > logs\gtx16_test.txt 2>&1
rem Once more, with the search tree built on the graphics card.
set "GTX16_GPU_BUILD=1"
rem And log how long each part of the build takes.
set "GTX16_TIMES=1"
set "GTX16_LOG=%~dp0logs\gtx16_layer_gpu.log"
del logs\gtx16_layer_gpu.log 2>nul
gtx16_test.exe > logs\gtx16_test_gpu.txt 2>&1
rem And once more, without the driver's own build.
set "GTX16_SKIP_DRIVER=1"
set "GTX16_LOG=%~dp0logs\gtx16_layer_skip.log"
del logs\gtx16_layer_skip.log 2>nul
gtx16_test.exe > logs\gtx16_test_skip.txt 2>&1
rem The same without sorting the triangles, to compare.
set "GTX16_NO_SORT=1"
set "GTX16_LOG=%~dp0logs\gtx16_layer_unsorted.log"
del logs\gtx16_layer_unsorted.log 2>nul
gtx16_test.exe > logs\gtx16_test_unsorted.txt 2>&1
set "GTX16_NO_SORT="
set "GTX16_SKIP_DRIVER="
set "GTX16_GPU_BUILD="
set "GTX16_TIMES="
if defined ADMIN reg delete "%KEY%" /v "%~dp0gtx16_layer.json" /f >nul
type logs\gtx16_test.txt
echo.
echo Built on the graphics card:
type logs\gtx16_test_gpu.txt
findstr /c:"build times" logs\gtx16_layer_gpu.log
echo.
echo Without the driver's own build:
type logs\gtx16_test_skip.txt
findstr /c:"build times" logs\gtx16_layer_skip.log
echo.
echo The same without sorting:
type logs\gtx16_test_unsorted.txt
echo.
if exist logs\gtx16_layer.log (type logs\gtx16_layer.log) else (echo No layer log was written.)
echo.
powershell -NoProfile -Command "Compress-Archive -Path 'logs\*' -DestinationPath 'logs.zip' -Force"
echo Logs are in the 'logs' folder and in logs.zip
pause
