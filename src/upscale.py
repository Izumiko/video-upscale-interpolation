from collections import Counter
from pathlib import Path
import sys
import vapoursynth as vs
from vapoursynth import core

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH_HSR = str(ROOT_DIR / "models" / "2x_HSR_V3_compact_fp16_op18.onnx")
MODEL_PATH_RIFE = str(ROOT_DIR / "models" / "rife-v4.26_ensembleFalse")

TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080

# VDecimate 32x32 块最大差异阈值（经 3x3 中值滤波去压缩噪点后的归一化阈值 0.95）
# 实测：重复帧/静止帧约为 0.2~0.85，微小口型变化 > 1.1，可精准区分重复帧与局部微动
DUP_BLOCK_DIFF_LIMIT = int(0.95 * 32 * 32 * 255 / 100)

VIDEO_INPUT = globals().get("input_file", "input.mp4")
USE_RIFE = int(globals().get("rife", 0))


def log(msg: str) -> None:
    print(f"[upscale] {msg}", file=sys.stderr)


def to_gray8(clip: vs.VideoNode) -> vs.VideoNode:
    if clip.format.bits_per_sample == 8:
        return core.std.ShufflePlanes(clip, 0, vs.GRAY)
    return core.resize.Point(clip, format=vs.GRAY8)


def load_source(path: str) -> vs.VideoNode:
    try:
        return core.ffms2.Source(path)
    except AttributeError:
        return core.lsmas.LWLibavSource(path)


def deinterlace(clip: vs.VideoNode) -> vs.VideoNode:
    num = clip.num_frames
    ratios = (0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90)
    sample_indices = sorted({min(num - 1, max(0, int(num * r))) for r in ratios})

    fields = [
        fb
        for idx in sample_indices
        if (fb := clip.get_frame(idx).props.get("_FieldBased", 0)) > 0
    ]
    if not fields:
        log("检测到逐行片源，跳过反交错。")
        return clip

    field_based = Counter(fields).most_common(1)[0][0]
    # VapourSynth _FieldBased: 1 = BFF, 2 = TFF；vivtc.VFM order: 0 = BFF, 1 = TFF
    order = 0 if field_based == 1 else 1
    tff = order == 1
    order_name = "TFF" if tff else "BFF"

    # 注意：vivtc.VFM 的 clip2 参数会替换全部输出帧！必须通过 FrameEval 仅在 _Combed > 0 时回退 Bob
    vfm_clip = core.vivtc.VFM(clip, order=order)
    deint_fallback = core.resize.Bob(clip, tff=tff)[::2]
    matched = core.std.FrameEval(
        vfm_clip,
        lambda n, f: deint_fallback if f.props.get("_Combed", 0) > 0 else vfm_clip,
        prop_src=vfm_clip,
    )

    fps = clip.fps_num / clip.fps_den if clip.fps_den else 0.0
    if 28.5 <= fps <= 30.5 and num >= 10:
        motion_cycles = 0
        telecine_cycles = 0
        for idx in sample_indices:
            base_idx = (idx // 5) * 5
            if base_idx < 2 or base_idx + 5 > num:
                continue
            # 先裁剪 7 帧窗口再做 VFM + VDecimate 探测，避免 VDecimate 从第 0 帧全片顺序扫描
            win = core.vivtc.VFM(clip[base_idx - 2 : base_idx + 5], order=order)
            probe = core.vivtc.VDecimate(
                core.std.Median(to_gray8(win)), chroma=False, dryrun=True
            )
            diffs = [
                probe.get_frame(2 + k).props["VDecimateMaxBlockDiff"]
                for k in range(5)
            ]
            if max(diffs) > DUP_BLOCK_DIFF_LIMIT * 2:
                motion_cycles += 1
                if min(diffs) < DUP_BLOCK_DIFF_LIMIT * 2:
                    telecine_cycles += 1

        if motion_cycles == 0 or telecine_cycles * 2 >= motion_cycles:
            log(f"检测到 3:2 Telecine 片源 ({order_name})，已执行 IVTC 还原 23.976fps。")
            return core.vivtc.VDecimate(matched)

        log(f"检测到原生 29.97i 隔行片源 ({order_name})，执行反交错并保留原帧率。")
        return matched

    log(f"检测到隔行标记 ({order_name})，执行场匹配反交错。")
    return matched


def normalize_color_props(clip: vs.VideoNode) -> vs.VideoNode:
    props = clip.get_frame(0).props
    is_hd = clip.height >= 720 or clip.width >= 1280
    fps = clip.fps_num / clip.fps_den if clip.fps_den else 0.0
    is_pal_sd = not is_hd and (
        clip.height >= 560 or 24.9 <= fps <= 25.1 or props.get("_Matrix") == 5
    )

    # H.273 标准值: 1=BT.709, 2=未指定, 5=BT.470BG(PAL), 6=SMPTE170M/BT.601(NTSC)
    default_matrix = 1 if is_hd else (5 if is_pal_sd else 6)
    default_transfer = 1 if is_hd else 6
    default_primaries = 1 if is_hd else (5 if is_pal_sd else 6)

    overrides = {}
    if props.get("_Matrix", 2) == 2:
        overrides["_Matrix"] = default_matrix
    if props.get("_Transfer", 2) == 2:
        overrides["_Transfer"] = default_transfer
    if props.get("_Primaries", 2) == 2:
        overrides["_Primaries"] = default_primaries

    if overrides:
        clip = core.std.SetFrameProps(clip, **overrides)
    return clip


def double_frames(clip: vs.VideoNode) -> vs.VideoNode:
    return core.std.Interleave([clip, clip])


def interpolate_anime_2x(base: vs.VideoNode, meta: vs.VideoNode) -> vs.VideoNode:
    """单实例 2 倍整数插帧：
    - 一拍一 (1s): 补 1/2
    - 一拍二 (2s): 直接在前后原画间均匀补 1/4, 2/4, 3/4
    - 一拍三 (3s): 直接在前后原画间均匀补 1/6, 2/6, 3/6, 4/6, 5/6
    - 刻意静止帧 (连续停留 >=4 帧) 与转场边界: 零插帧直接输出原帧
    """
    if base.num_frames < 4:
        return core.rife.RIFE(
            base,
            model_path=MODEL_PATH_RIFE,
            factor_num=2,
            factor_den=1,
            gpu_id=0,
            gpu_thread=2,
            tta=False,
            uhd=False,
            sc=True,
            skip=False,
        )

    b_p1 = base[1:] + base[-1]
    b_p2 = base[2:] + base[-1] * 2
    b_p3 = base[3:] + base[-1] * 3

    # 每个源帧 s 构造 3 组跨度对: (s, s+1), (s, s+2), (s, s+3)，共 6*N 帧
    # 使用单个 factor=12 (LCM(2,4,6)=12) 的 RIFE 节点按需惰性求值任意精确时间步
    pairs = core.std.Interleave([base, b_p1, base, b_p2, base, b_p3])
    bank = core.rife.RIFE(
        pairs,
        model_path=MODEL_PATH_RIFE,
        factor_num=12,
        factor_den=1,
        gpu_id=0,
        gpu_thread=2,
        tta=False,
        uhd=False,
        sc=False,
        skip=False,
    )

    def shifted_bank(pair_slot: int, step_k: int, shift_right: int) -> vs.VideoNode:
        c = bank[pair_slot * 24 + step_k :: 72]
        if shift_right > 0:
            c = base[:shift_right] + c[:-shift_right]
        return double_frames(c)

    out_orig = double_frames(base)
    # 1s: u = 1/2 (6/12)
    out_1s_1 = shifted_bank(0, 6, 0)
    # 2s: u = 1/4, 2/4, 3/4 (3/12, 6/12, 9/12)
    out_2s_1 = shifted_bank(1, 3, 0)
    out_2s_2 = shifted_bank(1, 6, 1)
    out_2s_3 = shifted_bank(1, 9, 1)
    # 3s: u = 1/6 .. 5/6 (2/12 .. 10/12)
    out_3s_1 = shifted_bank(2, 2, 0)
    out_3s_2 = shifted_bank(2, 4, 1)
    out_3s_3 = shifted_bank(2, 6, 1)
    out_3s_4 = shifted_bank(2, 8, 2)
    out_3s_5 = shifted_bank(2, 10, 2)

    non_dup = core.std.SetFrameProps(
        meta[0],
        VDecimateMaxBlockDiff=99_999_999,
        _SceneChangePrev=1,
        _SceneChangeNext=1,
    )
    props_2x = [
        double_frames(c)
        for c in (
            non_dup * 2 + meta[:-2],
            non_dup + meta[:-1],
            non_dup + meta[1:],
            meta[1:] + non_dup,
            meta[2:] + non_dup * 2,
            meta[3:] + non_dup * 3,
        )
    ]

    def is_dup(f: vs.VideoFrame) -> bool:
        return (
            f.props.get("_SceneChangePrev", 0) == 0
            and f.props["VDecimateMaxBlockDiff"] < DUP_BLOCK_DIFF_LIMIT
        )

    def is_cut(f: vs.VideoFrame) -> bool:
        return f.props.get("_SceneChangePrev", 0) != 0

    def select_frame(n: int, f: list[vs.VideoFrame]) -> vs.VideoNode:
        sub = n & 1
        d_m2, d_m1, d_0, d_p1, d_p2, d_p3 = (is_dup(x) for x in f)

        if not d_0:
            # 当前源帧 i 为新原画起点 s = i
            if sub == 0:
                return out_orig
            if not d_p1:
                return out_1s_1 if not is_cut(f[3]) else out_orig
            if not d_p2:
                return out_2s_1 if not is_cut(f[4]) else out_orig
            if not d_p3:
                return out_3s_1 if not is_cut(f[5]) else out_orig
            return out_orig

        if not d_m1:
            # 当前源帧 i 为第 1 个重复帧 (s = i - 1)
            if not d_p1:
                if is_cut(f[3]):
                    return out_orig
                return out_2s_2 if sub == 0 else out_2s_3
            if not d_p2:
                if is_cut(f[4]):
                    return out_orig
                return out_3s_2 if sub == 0 else out_3s_3
            return out_orig

        if not d_m2:
            # 当前源帧 i 为第 2 个重复帧 (s = i - 2)
            if not d_p1 and not is_cut(f[3]):
                return out_3s_4 if sub == 0 else out_3s_5
            return out_orig

        # 连续 >=4 帧的刻意静止画面：全程保持静止原帧；仅在静止结束恢复运动且非转场的最后一拍补半步过渡
        if sub == 1 and not d_p1 and not is_cut(f[3]):
            return out_1s_1
        return out_orig

    return core.std.FrameEval(out_orig, select_frame, prop_src=props_2x)


def process_clip(clip: vs.VideoNode, use_rife: bool) -> vs.VideoNode:
    if use_rife and not hasattr(core, "rife"):
        core.std.LoadPlugin(str(ROOT_DIR / "plugins" / "librife_windows_x86-64.dll"))

    clip = deinterlace(clip)
    clip = normalize_color_props(clip)

    meta_clip = None
    if use_rife:
        # 在超分前用低分辨率 8-bit 亮度平面完成场景切变与重复帧块差异分析（thresh=18 兼顾暗场切镜）
        sc_y8 = core.scd.Detect(to_gray8(clip), thresh=18)
        clip = core.std.CopyFrameProps(
            clip, sc_y8, props=["_SceneChangeNext", "_SceneChangePrev"]
        )
        meta_clip = core.vivtc.VDecimate(
            core.std.Median(sc_y8), chroma=False, dryrun=True
        )

    # 转换至 BT.709 色域的 16-bit 半精度浮点 RGBH，直接喂入原生 FP16 ONNX 超分模型
    clip = core.resize.Bicubic(
        clip, format=vs.RGBH, primaries_s="709", transfer_s="709"
    )
    clip = core.ort.Model(
        clip,
        MODEL_PATH_HSR,
        provider="DML",
        fp16=True,
        verbosity=2,
    )

    if use_rife and meta_clip is not None:
        # 先缩放到 1920x1080 并转为 RIFE 所需的 32-bit 浮点 RGBS，减少 720p->2K 冗余开销并修正 480p 几何比例
        clip = core.resize.Lanczos(
            clip, width=TARGET_WIDTH, height=TARGET_HEIGHT, format=vs.RGBS
        )
        clip = core.std.Limiter(clip, min=0.0, max=1.0)
        clip = interpolate_anime_2x(clip, meta_clip)
        clip = core.resize.Bicubic(clip, format=vs.YUV420P10, matrix_s="709")
    else:
        clip = core.resize.Lanczos(
            clip,
            width=TARGET_WIDTH,
            height=TARGET_HEIGHT,
            format=vs.YUV420P10,
            matrix_s="709",
        )

    props_out = dict(_SARNum=1, _SARDen=1, _FieldBased=0)
    if clip.fps_num > 0 and clip.fps_den > 0:
        props_out["_DurationNum"] = clip.fps_den
        props_out["_DurationDen"] = clip.fps_num
    return core.std.SetFrameProps(clip, **props_out)


if __name__ in ("__main__", "__vapoursynth__") or "input_file" in globals():
    output_clip = process_clip(load_source(VIDEO_INPUT), use_rife=USE_RIFE > 0)
    output_clip.set_output()
