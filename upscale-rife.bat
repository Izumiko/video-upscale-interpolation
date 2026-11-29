@echo off
chcp 65001 >nul
setlocal

if "%~1" == "" (
    echo 请将要处理的视频文件（支持同时拖拽多个文件）拖拽到此 .bat 文件上！
    pause
    exit /b 1
)

set "PROJECT_DIR=%~dp0."
set "SCRIPT=%~dp0src\upscale.py"

for %%F in (%*) do (
    call :process_one "%%~fF"
)

echo.
echo 全部任务结束！
pause
exit /b 0

:process_one
set "INPUT=%~f1"
set "OUTPUT=%~dpn1_1080p_10bit.mkv"

echo ============================================================
echo 正在处理: "%INPUT%"
echo 输出文件: "%OUTPUT%"
echo ============================================================

uv run --project "%PROJECT_DIR%" vspipe -a input_file="%INPUT%" -a rife=1 -c y4m "%SCRIPT%" - | ffmpeg -hide_banner -i pipe: -i "%INPUT%" -map 0:v:0 -map 1:a? -map 1:s? -map 1:t? -map_chapters 1 -c:v libx265 -crf 21 -profile:v main10 -pix_fmt yuv420p10le -x265-params "aq-mode=3" -color_primaries bt709 -color_trc bt709 -colorspace bt709 -c:a copy -c:s copy -y "%OUTPUT%"

if errorlevel 1 (
    echo [错误] 处理失败: "%INPUT%"
) else (
    echo [完成] 已输出: "%OUTPUT%"
)
exit /b
