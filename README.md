# upscale + rife

针对 480p / 720p 番剧（16:9）的 VapourSynth 超分与智能插帧脚本，输出 1080p 10-bit HEVC MKV。

## 安装说明

1. 同步环境：`uv sync`
2. 下载插件 [VapourSynth-RIFE-ncnn-Vulkan](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-RIFE-ncnn-Vulkan/releases)，将 `librife_windows_x86-64.dll` 放到 `plugins` 目录
3. 下载 [RIFE 模型](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-RIFE-ncnn-Vulkan/tree/master/models)（默认使用 `rife-v4.26_ensembleFalse`）放到 `models` 目录
4. 下载 [HSR 模型](https://github.com/KyokuSai/HSR)（默认使用 `2x_HSR_V3_compact_fp16_op18.onnx`）放到 `models` 目录

## 使用说明

将一个或多个视频文件直接拖拽到 `upscale-rife.bat` 上即可批量执行超分与插帧，输出文件保存在原视频同级目录下的 `*_1080p_10bit.mkv`（无损保留原音轨、字幕、字体附件及章节）。

## 备注

部分插件依赖第三方软件源：https://github.com/Jaded-Encoding-Thaumaturgy/vs-wheels
