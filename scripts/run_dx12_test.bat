@echo off
setlocal
cd /d "%~dp0"
set "VK_ADD_LAYER_PATH=%~dp0."
set "VK_INSTANCE_LAYERS=VK_LAYER_GTX16_rt"
set "GTX16_LOG=%~dp0gtx16_dx12_layer.log"
set "VKD3D_DEBUG=info"
set "VKD3D_LOG_FILE=%~dp0vkd3d.log"
del gtx16_dx12_layer.log vkd3d.log 2>nul
dx12\gtx16_dx12test.exe > gtx16_dx12test.txt 2>&1
type gtx16_dx12test.txt
echo.
if exist gtx16_dx12_layer.log (findstr /c:"layer loaded" /c:"engine:" /c:"GPU:" /c:"ray" gtx16_dx12_layer.log) else (echo The layer was NOT loaded.)
echo.
pause
