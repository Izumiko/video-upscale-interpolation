@echo off

:: 检查是否传入了文件
if "%~1" == "" (
    echo 请将要处理的视频文件拖拽到此 .bat 文件上！
    pause
    exit /b
)
:: 获取输入文件的完整路径
set "INPUT=%~f1"
:: 自动生成输出文件名（在原文件名后加上 _1080p_10bit）
set "OUTPUT=%~dpn1_1080p_10bit.mkv"
set "SCRIPT=%~dp0src\upscale.py"

echo 正在处理: %INPUT%
echo 输出文件: %OUTPUT%

:: 执行压制命令（注意这里对音频的操作可能会因为需要提取原视频音频而稍微不同）
:: 如果要复制音频，ffmpeg 需要同时接收视频流(pipe)和原始文件的音频流
uv run --project "%~dp0." vspipe -a input_file="%INPUT%" -a rife=1 -c y4m "%SCRIPT%" - | ffmpeg -hide_banner -i pipe: -i "%INPUT%" -map 0:v -map 1:a -c:v libx265 -crf 21 -profile:v main10 -pix_fmt yuv420p10le -c:a aac -b:a 256k -y "%OUTPUT%"

echo.
echo 处理完成！
pause
