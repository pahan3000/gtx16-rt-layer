@echo off
rem Speed test only: our ray search next to the driver's own, on the same scene.
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
set "VK_ADD_LAYER_PATH=%~dp0."
set "VK_INSTANCE_LAYERS=VK_LAYER_GTX16_rt"
set "GTX16_LOG=%~dp0logs\gtx16_layer_bench.log"
del logs\gtx16_layer_bench.log 2>nul
set "GTX16_TRIANGLE=1"
set "GTX16_BENCH=1"
set "GTX16_TIMES=1"
echo Testing, this takes a little while...
gtx16_test.exe > logs\gtx16_bench.txt 2>&1
type logs\gtx16_bench.txt
echo.
echo Saved in logs\gtx16_bench.txt
pause
