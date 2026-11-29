@echo off

:: 检查是否传入了文件
if "%~1" == "" (
    echo 请将要处理的视频文件拖拽到此 .bat 文件上！
    pause
    exit /b
)
:: 获取输入文件的完整路径
set "INPUT=%~1"
:: 自动生成输出文件名（在原文件名后加上 _1080p_10bit）
set "OUTPUT=%~dpn1_1080p_10bit.mkv"
set "SCRIPT=src\upscale.py"

echo 正在处理: %INPUT%
echo 输出文件: %OUTPUT%

@rem echo [1/2] 正在分析视频画面是否交错...
@rem :: 使用 idet 滤镜扫描前 500 帧（通常足够判断），并将输出日志存到临时文件
@rem ffmpeg -hide_banner -i "%INPUT%" -vf idet -frames:v 500 -an -f null - 2> idet_log.txt
@rem
@rem :: 在日志中查找 Single frame detection 这一行
@rem findstr "Single frame detection" idet_log.txt > idet_result.txt
@rem
@rem :: 读取结果进行粗略判断 (如果交错帧 TFF 或 BFF 大于 10，我们就认为是交错视频)
@rem set "IS_INTERLACED=0"
@rem for /f "tokens=*" %%A in (idet_result.txt) do (
@rem     echo %%A | findstr /c:"TFF:     0 BFF:     0" >nul
@rem     if errorlevel 1 (
@rem         :: 如果 TFF 和 BFF 不全为 0，说明检测到了梳状帧
@rem         set "IS_INTERLACED=1"
@rem     )
@rem )
@rem
@rem :: 清理临时文件
@rem del idet_log.txt idet_result.txt
@rem
@rem if "!IS_INTERLACED!"=="1" (
@rem     echo 检测结果: 这是一个【交错视频】，将开启反交错。
@rem ) else (
@rem     echo 检测结果: 这是一个【逐行视频】，跳过反交错。
@rem )
@rem
@rem :: 将 IS_INTERLACED 作为 deint 参数传给 vspipe
@rem vapoursynth-portable\vspipe -a input_file="%INPUT%" -a deint=!IS_INTERLACED! -c y4m amd_upscale.py - | ffmpeg -hide_banner -i pipe: -i "%INPUT%" -map 0:v -map 1:a -c:v libx265 -crf 23 -profile:v main10 -pix_fmt yuv420p10le -c:a copy -y "%OUTPUT%"

:: 执行压制命令（注意这里对音频的操作可能会因为需要提取原视频音频而稍微不同）
:: 如果要复制音频，ffmpeg 需要同时接收视频流(pipe)和原始文件的音频流
uv run vspipe -a input_file="%INPUT%" -a rife=1 -c y4m "%SCRIPT%" - | ffmpeg -hide_banner -i pipe: -i "%INPUT%" -map 0:v -map 1:a -c:v libx265 -crf 21 -profile:v main10 -pix_fmt yuv420p10le -c:a aac -b:a 256k -y "%OUTPUT%"

echo.
echo 处理完成！
pause

@rem vapoursynth-portable\vspipe -c y4m amd_upscale.py - | ffmpeg -i pipe: -c:v hevc_amf -usage transcoding -quality quality -profile:v main -pix_fmt yuv420p -c:a copy -y output_1080p.mkv