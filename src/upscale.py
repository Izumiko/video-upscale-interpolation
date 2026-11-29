import vapoursynth as vs
from vapoursynth import core
import os
from pathlib import Path

root_dir = Path(__file__).resolve().parents[1]

# === 设置区域 ===
# 使用 fp16 的 ONNX 模型
MODEL_PATH_HSR = str(root_dir / "models" / "2x_HSR_V3_compact_fp32_op18.onnx")
# RIFE 模型目录 (需要指向包含 rife 模型的文件夹，或者指定具体版本)
# 对应 https://github.com/styler00dollar/VapourSynth-RIFE-ncnn-Vulkan
# 如果插件已正确安装且模型在默认位置，model_path 可不填或填版本号
MODEL_PATH_RIFE = str(root_dir / "models" / "rife-v4.26_ensembleFalse")
RIFE_MODEL_VER = 72 # 72 = rife-v4.26 (ensemble=False)
# =================

# 接收名为 'input_file' 的参数，如果没有传入，则默认使用 'input.mp4' 防止脚本在编辑器中报错
VIDEO_INPUT = globals().get('input_file', 'input.mp4')
USE_RIFE = int(globals().get('rife', 0))
# needs_deint = int(globals().get('deint', 0))

if not hasattr(core, "rife"):
    core.std.LoadPlugin(
        str(root_dir / "plugins" / "librife_windows_x86-64.dll")
    )
if not hasattr(core, "vmaf"):
    core.std.LoadPlugin(
        str(root_dir / "plugins" / "VMAF.dll")
    )

# 1. 加载视频
# 优先用 ffms2，没有则尝试 lsmas
try:
    clip = core.ffms2.Source(VIDEO_INPUT)
except AttributeError:
    clip = core.lsmas.LWLibavSource(VIDEO_INPUT)

# 获取第一帧的属性
first_frame = clip.get_frame(0)
# _FieldBased: 0 = 逐行(Progressive), 1 = 底场优先(BFF), 2 = 顶场优先(TFF)
field_based = first_frame.props.get('_FieldBased', 0)

if field_based > 0:
    # 检测到交错，调用反交错滤镜
    # === IVTC (反胶卷过带) ===
    # 这一步会把 29.97fps 的隔行视频还原回 23.976fps 的无拉丝视频
    # order=1 代表 Top Field First (TFF)，绝大多数高清/DVD视频都是这个
    # 如果画面还是有拉丝，尝试改成 order=0
    clip = core.vivtc.VFM(clip, order=1)
    clip = core.vivtc.VDecimate(clip)
    print("检测到交错视频，已开启反交错处理。")
else:
    print("检测到逐行视频，跳过反交错。")

if USE_RIFE > 0:
    # 必须先进行场景检测，防止转场鬼影
    # sc_threshold 通常 0.1 到 0.15 适合动画
    # clip = core.misc.SCDetect(clip, threshold=0.15)
    clip = core.scd.Detect(clip, thresh=25) # Range is 1 to 254 * 2 ^ (bitdepth - 8)

# 2. 预处理：转换为 32位浮点 RGB (AI 模型需求)
# AI 放大在 RGB 空间进行，这样效果最好
# BT.601 NTSC: 170m
# BT.601 PAL: 470bg
# BT.709: 709
clip = core.resize.Bicubic(clip, format=vs.RGBS, matrix_in_s="470bg")

# 3. 执行 AI 超分 (2x)
# 480p (720x480) -> 变 1440x960
# 720p (1280x720) -> 变 2560x1440
clip = core.ort.Model(
    clip,
    MODEL_PATH_HSR,
    provider="DML", # AMD DirectML 加速
    fp16=True,
    verbosity=2
)
# clip = core.ncnn.Model(
#     clip,
#     MODEL_PATH,
#     fp16=True
# )

if USE_RIFE > 0:
    # 执行 RIFE
    # 文档: https://github.com/styler00dollar/VapourSynth-RIFE-ncnn-Vulkan
    # 这里演示将视频插帧到 60fps (如果你原片是 23.976，num=60000, den=1001)
    # 或者使用 multiplier=2 (翻倍)
    target_fps_num = 60000
    target_fps_den = 1001

    clip = core.rife.RIFE(
        clip,
        model_path=MODEL_PATH_RIFE,
        model=RIFE_MODEL_VER,
        fps_num=target_fps_num,
        fps_den=target_fps_den,
        sc=True,     # 开启场景检测利用
        gpu_id=0,    # 指定 GPU，通常是 0
        gpu_thread=2,# 如果显卡占用不满可适当增加
        tta=False,
        uhd=False,
        skip=True,
        skip_threshold=60.0
    )


# 4. 最终调整：统一输出为 1920x1080 (16:9)
# 这里解决了"480p是1.5:1像素比"的问题：
# 我们不关心像素比，直接将画面拉伸到目标的 16:9 (1920x1080) 方形像素分辨率即可。
# 同时设置输出格式为 YUV420P10 (10-bit)，匹配 HEVC Main 10
clip = core.resize.Lanczos(
    clip, 
    width=1920, 
    height=1080, 
    format=vs.YUV420P10, # 关键：输出 10bit 色深
    # format=vs.YUV420P8,
    matrix_s="709"
)

# def print_props(n, f):
#     print(f"Frame {n}:")
#     print(f"  Matrix: {f.props.get('_Matrix', 'Unknown')}")
#     print(f"  ColorRange: {f.props.get('_ColorRange', 'Unknown')}")
#     print(f"  Primaries: {f.props.get('_Primaries', 'Unknown')}")
#     print(f"  Transfer: {f.props.get('_Transfer', 'Unknown')}")
#     return f
#
# clip = core.std.FrameEval(clip, print_props, clip)

clip.set_output()
