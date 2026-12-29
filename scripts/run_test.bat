@echo off
setlocal
cd /d "%~dp0"
set "VK_ADD_LAYER_PATH=%~dp0."
set "VK_INSTANCE_LAYERS=VK_LAYER_GTX16_rt"
set "GTX16_LOG=%~dp0gtx16_layer.log"
del gtx16_layer.log 2>nul
gtx16_test.exe > gtx16_test.txt 2>&1
type gtx16_test.txt
echo.
if exist gtx16_layer.log (type gtx16_layer.log) else (echo No layer log was written.)
echo.
pause
