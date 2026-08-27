# -*- coding: utf-8 -*-
"""
video_remover_gradio.py
=======================
交互式「视频移动物体消除」Web 界面。

极简流程（一键）：
  上传视频 → 选一帧 → 在帧上点选「正面点(要移除)」/「负面点(保留)」
  → 点「🚀 开始任务」：自动生成遮罩(SAM2 前向+后向跟踪) → 自动消除(含 AI 超分)
  全程在「任务日志」显示：步骤流程、每步耗时、任务总耗时；右侧「当前步骤」与进度条指示进度。

依赖: 已启动的 ComfyUI (默认 http://127.0.0.1:8188)
运行: python MiniMaxRemoverGradio/video_remover_gradio.py  ->  打开 http://127.0.0.1:7860

路径配置（不再写死）：启动后界面「⚙️ 路径与输出设置」会**自动检测**并填入
  ComfyUI 根目录 / ffmpeg / Python / ComfyUI 地址；也可手动修改，生成时以框内值为准。
  同时可设置「最终视频输出目录」与「输出文件名」（生成时自动在尾部加 01/02/03…，如 课程01.mp4）。

性能说明（对照源项目 zibojia minimax-remover）：
  源项目 578s 的关键不是参数，而是注意力后端 = sageattn + 启用 torch.compile。
  本环境 sageattention 已就绪，故默认 attention_mode="sageattn"；
  torch.compile 默认关闭（此前因 Triton 缓存目录缺失会卡死），需在 ComfyUI 启动环境
  设置 TORCHINDUCTOR_CACHE_DIR 指向可写目录后再在界面勾选「启用 torch.compile」以进一步提速。
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid

import numpy as np
import cv2
from PIL import Image, ImageDraw

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import video_remover_api as vra

# ----------------------------------------------------------------------------
# 路径配置（启动时自动检测并填入，可手动修改；不再写死）
# ----------------------------------------------------------------------------
COMFY_ROOT = ""
OUTPUT_DIR = ""
WORK_DIR = ""
FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
COMFY_API = "http://127.0.0.1:8188"
client = None
OUT_DIR = ""
OUT_NAME = "result"

# 末尾附加帧数：成品视频比原视频多出的帧数（克隆末帧实现）。
# 例如原片 118 帧 -> 最终成品 119 帧。设为 0 则保持与原片完全一致。
EXTRA_FRAMES = 1

# 设置持久化文件：存储 WebUI 中修改的路径/视频/消除参数，每次启动读取。
CONFIG_PATH = os.path.join(HERE, "settings.json")


def auto_detect_paths():
    """自动检测 ComfyUI 根目录 / ffmpeg / python / ComfyUI 地址。
    返回 (comfy_root, ffmpeg, python, api)。"""
    # 1) ComfyUI 根：从本脚本位置向上查找含 comfy/ 或 main.py 的目录
    comfy_root = ""
    cur = HERE
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "comfy")) or os.path.isfile(os.path.join(cur, "main.py")):
            comfy_root = cur
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    if not comfy_root:
        comfy_root = os.path.dirname(os.path.dirname(HERE))  # 退路：上两级
    # 2) ffmpeg（优先 PATH）
    ffmpeg = shutil.which("ffmpeg") or ""
    if not ffmpeg:
        for cand in (r"C:\ffmpeg\bin\ffmpeg.exe", r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
                     "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
            if os.path.exists(cand):
                ffmpeg = cand
                break
    # 3) python：当前解释器
    python = sys.executable or ""
    # 4) ComfyUI 地址
    api = "http://127.0.0.1:8188"
    return comfy_root, ffmpeg, python, api


def apply_paths(comfy_root, ffmpeg, api, out_dir, out_name, create=True):
    """把检测结果（或手动修改值）写入全局路径变量，并重建 ComfyUI 客户端。"""
    global COMFY_ROOT, OUTPUT_DIR, WORK_DIR, FFMPEG, FFPROBE, COMFY_API, client, OUT_DIR, OUT_NAME
    COMFY_ROOT = (comfy_root or "").strip() or os.path.dirname(os.path.dirname(HERE))
    OUTPUT_DIR = os.path.join(COMFY_ROOT, "output")
    WORK_DIR = os.path.join(COMFY_ROOT, "gradio_workspace")
    if create:
        os.makedirs(WORK_DIR, exist_ok=True)
        for sub in ("uploads", "previews", "outputs"):
            os.makedirs(os.path.join(WORK_DIR, sub), exist_ok=True)
    FFMPEG = (ffmpeg or "").strip() or "ffmpeg"
    # ffprobe 通常与 ffmpeg 同目录；从 ffmpeg 路径推导，找不到再回退到 PATH/默认名
    _ffp = FFMPEG.replace("ffmpeg", "ffprobe")
    FFPROBE = _ffp if (os.path.exists(_ffp) or not shutil.which("ffprobe") is None) else (shutil.which("ffprobe") or "ffprobe")
    COMFY_API = (api or "").strip() or "http://127.0.0.1:8188"
    client = vra.ComfyUIClient(COMFY_API)
    OUT_DIR = (out_dir or "").strip() or os.path.join(WORK_DIR, "outputs")
    os.makedirs(OUT_DIR, exist_ok=True)
    OUT_NAME = (out_name or "").strip() or "result"


# ----------------------------------------------------------------------------
# 设置持久化（WebUI 参数 -> settings.json），启动读取
# ----------------------------------------------------------------------------
def load_settings():
    """读取 settings.json，返回 dict；文件不存在/损坏则返回 {}。"""
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
    except Exception:
        pass
    return {}


def save_settings(values):
    """把当前 UI 参数合并写入 settings.json。返回是否成功。"""
    cur = load_settings()
    cur.update({k: v for k, v in values.items() if v is not None})
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cur, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


# 启动时先按检测结果初始化（保证 launch 的 allowed_paths 正确）
_d_root, _d_ff, _d_py, _d_api = auto_detect_paths()
apply_paths(_d_root, _d_ff, _d_api, "", "removed")

POS_COLOR = (46, 160, 67)     # 正面点 -> 绿
NEG_COLOR = (220, 54, 54)     # 负面点 -> 红

SAM2_MODEL = "sam2_hiera_base_plus.safetensors"


# ----------------------------------------------------------------------------
# 视频读取
# ----------------------------------------------------------------------------
def _count_frames_ffprobe(video_path):
    """用 ffprobe 真正解码统计帧数（比 cv2.CAP_PROP_FRAME_COUNT 可靠，对 VFR/非常规封装也准）。"""
    try:
        out = subprocess.run(
            [FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", video_path],
            capture_output=True, text=True, timeout=600)
        v = (out.stdout or "").strip()
        if v.isdigit():
            return int(v)
    except Exception:
        pass
    # 回退：逐帧解码（慢但一定准）
    cap = cv2.VideoCapture(video_path)
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return n


def read_video_meta(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    total = _count_frames_ffprobe(video_path)
    return total, fps, w, h


def scale_video(src, dst, max_size, max_frames, extra_frames=EXTRA_FRAMES):
    """用 ffmpeg 等比缩放视频到 max_size 以内(短边对齐偶数)，并按 max_frames 均匀降帧率。
    返回 (实际目标路径, 是否重编码, 真实帧数 real_frames)。

    real_frames = 缩放/降帧后、补齐前的帧数。最终成品帧数 = real_frames + extra_frames。
    关键：WanVideoEncode 会把 num_frames 向下吸附到 4k+1（((n-1)//4)*4+1），
    若输入非 4k+1 会丢末尾帧。这里在文件末尾克隆末帧，把输入补齐到
    >= (real_frames + extra_frames) 的最小 4k+1，使模型精确输出该帧数；
    后续 run_queue 再裁回 real_frames + extra_frames（即末尾多 1 帧）。
    返回值始终是补前的真实帧数。
    """
    total, fps, w, h = read_video_meta(src)
    real_frames = total
    vf = []
    if max_size and max(w, h) > max_size:
        if w >= h:
            vf.append(f"scale={max_size}:-2")
        else:
            vf.append(f"scale=-2:{max_size}")
    if max_frames and total > max_frames:
        target_fps = fps * max_frames / total
        vf.append(f"fps={target_fps:.3f}")
    scaled = bool(vf)
    if not vf:
        shutil.copy(src, dst)
    else:
        cmd = [FFMPEG, "-y", "-i", src, "-vf", ",".join(vf),
               "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-c:a", "aac", dst]
        subprocess.run(cmd, check=True, capture_output=True)
        real_frames = read_video_meta(dst)[0]
    # 补齐到 4k+1：WanVideoEncode 的 4k+1 吸附会在末尾丢帧；
    # 这里把输入补齐到 >= (真实帧数+额外帧数) 的最小 4k+1，使模型精确输出该帧数，
    # 后续 run_queue 再裁回 (真实帧数+额外帧数)，即末尾比原片多 extra_frames 帧。
    if real_frames > 1:
        desired = real_frames + extra_frames
        m = 4 * ((desired - 1) // 4) + 1
        if m < desired:
            m += 4
        pad = m - real_frames
        if pad > 0:
            padded = dst + ".pad.mp4"
            pcmd = [FFMPEG, "-y", "-i", dst,
                    "-vf", f"tpad=stop_mode=clone:stop={pad}",
                    "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                    "-c:a", "copy", padded]
            subprocess.run(pcmd, check=True, capture_output=True)
            shutil.move(padded, dst)
    return dst, scaled, real_frames


def extract_frame(video_path, frame_idx):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def draw_points(frame_rgb, pos_points, neg_points):
    img = Image.fromarray(frame_rgb.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    r = max(4, frame_rgb.shape[1] // 160)
    for (x, y) in pos_points:
        x, y = int(x), int(y)
        d.ellipse([x - r, y - r, x + r, y + r], outline=POS_COLOR, width=max(2, r // 2))
        d.line([x - r - 3, y, x + r + 3, y], fill=POS_COLOR, width=2)
        d.line([x, y - r - 3, x, y + r + 3], fill=POS_COLOR, width=2)
    for (x, y) in neg_points:
        x, y = int(x), int(y)
        d.ellipse([x - r, y - r, x + r, y + r], outline=NEG_COLOR, width=max(2, r // 2))
        d.line([x - r - 3, y, x + r + 3, y], fill=NEG_COLOR, width=2)
        d.line([x, y - r - 3, x, y + r + 3], fill=NEG_COLOR, width=2)
    return np.asarray(img)


# ----------------------------------------------------------------------------
# prompt 构建
# ----------------------------------------------------------------------------
def _vhs_load_inputs(video):
    return {
        "video": video,
        "force_rate": 0,
        "custom_width": 0,
        "custom_height": 0,
        "frame_load_cap": 0,
        "skip_first_frames": 0,
        "select_every_nth": 1,
        "format": "AnimateDiff",
    }


def build_mask_prompt(video_name, pos_points, neg_points, frame_index, fps, prefix):
    pos_json = json.dumps([{"x": float(p[0]), "y": float(p[1])} for p in pos_points])
    neg_json = json.dumps([{"x": float(p[0]), "y": float(p[1])} for p in neg_points])
    prompt = {
        "1": {"class_type": "VHS_LoadVideo", "inputs": _vhs_load_inputs(video_name)},
        "2": {"class_type": "DownloadAndLoadSAM2Model", "inputs": {
            "model": SAM2_MODEL, "segmentor": "video", "device": "cuda", "precision": "fp16"}},
        "3": {"class_type": "Sam2VideoSegmentationAddPoints", "inputs": {
            "sam2_model": ["2", 0],
            "coordinates_positive": pos_json,
            "frame_index": int(frame_index),
            "object_index": 0,
            "image": ["1", 0],
            "coordinates_negative": neg_json,
        }},
        "4": {"class_type": "Sam2VideoSegmentation", "inputs": {
            "sam2_model": ["3", 0], "inference_state": ["3", 1], "keep_model_loaded": False}},
        "5": {"class_type": "MaskToImage", "inputs": {"mask": ["4", 0]}},
        "6": {"class_type": "VHS_VideoCombine", "inputs": {
            "images": ["5", 0], "frame_rate": int(round(fps)), "loop_count": 0,
            "filename_prefix": prefix, "format": "video/h264-mp4",
            "pingpong": False, "save_output": True}},
    }
    return prompt, "6"


# 源项目(zibojia minimax-remover)的精确参数，从 output/Remover_00001.png 的 workflow metadata 提取
WAN_MODEL = "Wan2_1-MiniMaxRemover_1_3B_fp16.safetensors"
WAN_VAE = "Wan2_1_VAE_bf16.safetensors"

# 超分模型（放在 ComfyUI 的 models/upscale_models/ 下）。默认用已安装的 RealESRGAN_x2plus（2×）；
# 若想更强可换成 4xNomosWebPhoto_RealPLKSR.pth（4×，需自行下载放入该目录）。
UPSCALE_MODEL = "RealESRGAN_x2plus.pth"


def _image_scale_inputs(image, max_side):
    """LayerUtility: ImageScaleByAspectRatio V2 —— 按最长边缩放到 max_side（round to 16）"""
    return {
        "aspect_ratio": "original",
        "proportional_width": 1,
        "proportional_height": 1,
        "fit": "letterbox",
        "method": "lanczos",
        "round_to_multiple": "16",
        "scale_to_side": "longest",
        "scale_to_length": int(max_side),
        "background_color": "#000000",
        "image": image,
    }


def _wan_encode_inputs(vae, image):
    return {
        "enable_vae_tiling": False,
        "tile_x": 272, "tile_y": 272,
        "tile_stride_x": 160, "tile_stride_y": 128,
        "noise_aug_strength": 0.0,
        "latent_strength": 1.0,
        "vae": vae,
        "image": image,
    }


def build_removal_prompt(video_name, mask_abspath, fps, steps, iterations, seed, grow,
                         blocks_to_swap, context_frames, prefix, max_side=832,
                         attention_mode="sageattn", use_compile=False,
                         upscale_model=None, orig_longest=None):
    """用源项目 WanVideoWrapper 工作流（对照 output/Remover_00001.png）。

    节点链：视频→缩放832→全帧batch；mask→膨胀→分块；SolidMask(0.5)→MaskToImage +
    ImageCompositeMasked 构造 masked image；WanVideoEncode×2 → MiniMaxRemoverEmbeds →
    (VAE/Transformer加载+blockswap+attention) → ContextOptions + EnhanceAVideo →
    Sampler(6步 dpm++_sde cfg1 shift3) → Decode → VideoCombine。

    性能：attention_mode 默认 "sageattn"（源项目同款，比 sdpa 快很多）；use_compile=True 时
    额外挂 WanVideoTorchCompileSettings（compile_transformer_blocks_only），进一步提速，
    但需 ComfyUI 启动环境设置可写的 TORCHINDUCTOR_CACHE_DIR，否则会卡死。
    超分：upscale_model 非空时在解码后插入「UpscaleModelLoader → ImageUpscaleWithModel →
    ImageScaleByAspectRatio(缩回 orig_longest，即原视频最长边)」，从而输出接近原分辨率且带 AI 细节。
    """
    if seed is None or int(seed) < 0:
        seed = random.randint(0, 2 ** 63 - 1)

    model_inputs = {
        "model": WAN_MODEL, "base_precision": "fp16_fast",
        "quantization": "disabled", "load_device": "offload_device",
        "attention_mode": attention_mode, "rms_norm_function": "default",
        "block_swap_args": ["19", 0],
    }
    if use_compile:
        # 与源项目一致的 torch.compile 设置
        compile_node = {
            "class_type": "WanVideoTorchCompileSettings",
            "inputs": {
                "backend": "inductor", "fullgraph": False, "mode": "default",
                "dynamic": False, "dynamo_cache_size_limit": 64,
                "compile_transformer_blocks_only": True,
                "dynamo_recompile_limit": 128,
                "force_parameter_static_shapes": False,
                "allow_unmerged_lora_compile": False,
            },
        }
        model_inputs["compile_args"] = ["110", 0]
    else:
        compile_node = None

    prompt = {
        # 1-2：加载视频 + 视频信息
        "1": {"class_type": "VHS_LoadVideo", "inputs": _vhs_load_inputs(video_name)},
        "2": {"class_type": "VHS_VideoInfo", "inputs": {"video_info": ["1", 3]}},
        # 3：原视频缩放到最长边 832（round to 16）
        "3": {"class_type": "LayerUtility: ImageScaleByAspectRatio V2",
              "inputs": _image_scale_inputs(["1", 0], max_side)},
        # 4-5：加载 mask 视频并缩放到同样尺寸
        "4": {"class_type": "VHS_LoadVideoPath", "inputs": _vhs_load_inputs(mask_abspath)},
        "5": {"class_type": "LayerUtility: ImageScaleByAspectRatio V2",
              "inputs": _image_scale_inputs(["4", 0], max_side)},
        # 6-7-8：mask 转 MASK → 膨胀 → 分块
        "6": {"class_type": "ImageToMask", "inputs": {"image": ["5", 0], "channel": "red"}},
        "7": {"class_type": "GrowMaskWithBlur", "inputs": {
            "expand": int(grow), "incremental_expandrate": 0.0, "tapered_corners": True,
            "flip_input": False, "blur_radius": 0.0, "lerp_alpha": 1.0,
            "decay_factor": 1.0, "fill_holes": False, "mask": ["6", 0]}},
        "8": {"class_type": "BlockifyMask", "inputs": {
            "block_size": 32, "device": "cpu", "masks": ["7", 0]}},
        # 9：取全帧 batch（帧数以视频信息为准）
        "9": {"class_type": "GetImageRangeFromBatch", "inputs": {
            "start_index": 0, "num_frames": ["2", 6], "images": ["3", 0]}},
        # 10-11-12：构造 masked image（mask 区域填中性灰 0.5，其余保留原帧）
        "10": {"class_type": "SolidMask", "inputs": {
            "value": 0.5, "width": ["3", 3], "height": ["3", 4]}},
        "11": {"class_type": "MaskToImage", "inputs": {"mask": ["10", 0]}},
        "12": {"class_type": "ImageCompositeMasked", "inputs": {
            "x": 0, "y": 0, "resize_source": False,
            "destination": ["9", 0], "source": ["11", 0], "mask": ["8", 0]}},
        "13": {"class_type": "MaskToImage", "inputs": {"mask": ["8", 0]}},
        # 14：加载 Wan VAE
        "14": {"class_type": "WanVideoVAELoader", "inputs": {
            "model_name": WAN_VAE, "precision": "bf16"}},
        # 15-16：分别编码 masked image 和 mask
        "15": {"class_type": "WanVideoEncode", "inputs": _wan_encode_inputs(["14", 0], ["12", 0])},
        "16": {"class_type": "WanVideoEncode", "inputs": _wan_encode_inputs(["14", 0], ["13", 0])},
        # 17：组合成 MiniMax Remover embeds
        "17": {"class_type": "WanVideoMiniMaxRemoverEmbeds", "inputs": {
            "width": ["3", 3], "height": ["3", 4], "num_frames": ["2", 6],
            "latents": ["15", 0], "mask_latents": ["16", 0]}},
        # 19-20：block swap + 加载 transformer（注意力后端可配）
        "19": {"class_type": "WanVideoBlockSwap", "inputs": {
            "blocks_to_swap": int(blocks_to_swap), "offload_img_emb": False,
            "offload_txt_emb": False, "use_non_blocking": False,
            "vace_blocks_to_swap": 0, "prefetch_blocks": 0,
            "block_swap_debug": False}},
        "20": {"class_type": "WanVideoModelLoader", "inputs": model_inputs},
        # 21-22：EnhanceAVideo + ContextOptions
        "21": {"class_type": "WanVideoEnhanceAVideo", "inputs": {
            "weight": 2.0, "start_percent": 0.0, "end_percent": 1.0}},
        "22": {"class_type": "WanVideoContextOptions", "inputs": {
            "context_schedule": "uniform_standard", "context_frames": int(context_frames),
            "context_stride": 4, "context_overlap": 30,
            "freenoise": True, "verbose": False, "fuse_method": "linear"}},
        # 23：采样（6步 dpm++_sde，cfg=1 shift=3）
        "23": {"class_type": "WanVideoSampler", "inputs": {
            "steps": int(steps), "cfg": 1.0, "shift": 3.0,
            "seed": int(seed), "force_offload": False,
            "scheduler": "dpm++_sde", "riflex_freq_index": 0,
            "denoise_strength": 1.0, "batched_cfg": False,
            "rope_function": "comfy", "start_step": 0, "end_step": -1,
            "add_noise_to_samples": False,
            "model": ["20", 0], "image_embeds": ["17", 0],
            "feta_args": ["21", 0], "context_options": ["22", 0]}},
        # 24：解码
        "24": {"class_type": "WanVideoDecode", "inputs": {
            "enable_vae_tiling": False,
            "tile_x": 272, "tile_y": 272,
            "tile_stride_x": 144, "tile_stride_y": 128,
            "normalization": "default",
            "vae": ["14", 0], "samples": ["23", 0]}},
        # 25：合成视频（不带音频，避免无音轨视频在 VHS 提取音频时报错）
        "25": {"class_type": "VHS_VideoCombine", "inputs": {
            "frame_rate": ["2", 0], "loop_count": 0,
            "filename_prefix": prefix, "format": "video/h264-mp4",
            "pix_fmt": "yuv420p", "crf": 19, "save_metadata": False,
            "trim_to_audio": False, "pingpong": False, "save_output": True,
            "images": ["24", 0]}},
    }
    if upscale_model:
        # 解码后做 AI 超分，再缩回原视频分辨率（orig_longest），兼顾“原分辨率 + 清晰度”
        target_side = int(orig_longest) if orig_longest else int(max_side)
        prompt["200"] = {"class_type": "UpscaleModelLoader",
                         "inputs": {"model_name": upscale_model}}
        prompt["201"] = {"class_type": "ImageUpscaleWithModel",
                         "inputs": {"upscale_model": ["200", 0], "image": ["24", 0]}}
        prompt["202"] = {"class_type": "LayerUtility: ImageScaleByAspectRatio V2",
                         "inputs": _image_scale_inputs(["201", 0], target_side)}
        prompt["25"]["inputs"]["images"] = ["202", 0]

    if compile_node is not None:
        prompt["110"] = compile_node
    return prompt, "25"


# ----------------------------------------------------------------------------
# 实时任务日志 / 进度 基础设施
# ----------------------------------------------------------------------------
# 统一输出元组顺序 (被所有生成器 handler 复用):
#   (task_log, task_progress, result_df(结果), status, mask_preview, step_md)
def _pack(log_text, progress, ctx):
    ctx = ctx or {}
    return (
        log_text,
        progress,
        ctx.get("result", []),
        ctx.get("status", ""),
        ctx.get("preview"),
        ctx.get("step", "🟡 空闲"),
    )


class _Logger:
    def __init__(self):
        self.lines = []
        self.start = time.time()

    def add(self, msg):
        ts = time.strftime("%H:%M:%S")
        te = time.time() - self.start
        self.lines.append(f"[{ts}] {msg}  (总 {te:.0f}s)")
        return self.text()

    def text(self):
        return "\n".join(self.lines)


def _detect_error(outputs):
    st = outputs.get("status", {})
    if isinstance(st, dict) and st.get("status_str") == "error":
        parts = []
        for m in st.get("messages", []):
            if isinstance(m, list) and len(m) > 1 and isinstance(m[1], dict):
                parts.append(str(m[1].get("message", "")))
        parts = [p for p in parts if p]
        return "ComfyUI 执行错误: " + " | ".join(parts) if parts else "ComfyUI 执行错误"
    return None


def _poll_until(prompt_id, timeout, log, phase_name, progress, ctx, holder):
    """生成器：提交后轮询 /history，仅在「完成/出错/超时」时写日志；
    轮询期间每 ~15s 记录一次心跳（保活连接，避免 ComfyUI/Gradio 超时断开），不刷等待秒数到主日志。
    holder 用于回传最终 outputs；出错时置 holder['error']。"""
    deadline = time.time() + timeout
    while True:
        if time.time() > deadline:
            holder["error"] = f"{phase_name} 超时（{timeout}s）"
            yield _pack(log.add(f"❌ {phase_name} 超时（{timeout}s）"), progress,
                        {**ctx, "status": "❌ 失败"})
            return
        try:
            hist = client._get_json("/history")
        except Exception:
            hist = {}
        if prompt_id in hist:
            outputs = hist[prompt_id]
            err = _detect_error(outputs)
            if err:
                holder["error"] = err
                yield _pack(log.add(f"❌ {err}"), progress,
                            {**ctx, "status": "❌ 失败"})
                return
            holder["outputs"] = outputs
            return  # 完成：由调用方写「完成（耗时 Xs）」日志，避免重复
        time.sleep(2)


# ----------------------------------------------------------------------------
# 一键消除：点「开始任务」即在生成器内同步跑完「遮罩生成 → 消除 → 超分」，
# 不再有后台队列/消费者，避免队列僵死导致后续任务不被处理。
# ----------------------------------------------------------------------------


def _result_rows(rows):
    return [list(r) for r in rows]


def _next_output_path(base_dir, base_name):
    """返回 base_dir 下下一个未占用路径：base_name + 01/02/... .mp4（不覆盖已有）。

    例：base_name='课程' 且目录已有 课程01.mp4 → 返回 课程02.mp4。"""
    os.makedirs(base_dir, exist_ok=True)
    pat = re.compile(re.escape(base_name) + r"(\d{2,})\.mp4$")
    maxn = 0
    for f in os.listdir(base_dir):
        m = pat.match(f)
        if m:
            maxn = max(maxn, int(m.group(1)))
    n = maxn + 1
    return os.path.join(base_dir, f"{base_name}{n:02d}.mp4")


def run_queue(tasks, log, progress_start, progress_end, ctx, attention_mode, use_compile,
              upscale_model=None, out_dir=None, out_name=None, result_rows=None):
    """生成器：依次处理队列中的任务（消除阶段）。实时 yield 步骤/进度/结果；
    仅在步骤完成写一行日志（含该步耗时），任务结束写总耗时。
    result_rows：若由调用方传入（如 _consume_loop 多任务消费），则复用该列表做跨任务累积，
                 且本函数不再 yield 末尾「队列全部完成」收尾（交由调用方负责）；
                 若为 None（手动批量调用），则自建并在末尾收尾。"""
    total = len(tasks)
    result_rows_passed = result_rows is not None
    if result_rows is None:
        result_rows = []
    if total == 0:
        yield _pack(log.add("队列为空，无需处理"),
                    progress_end, {**ctx, "queue": [], "result": [],
                                   "step": "🟡 空闲", "status": "⚠️ 队列为空"})
        return
    for idx, task in enumerate(tasks, 1):
        p_start = progress_start + (progress_end - progress_start) * (idx - 1) / total
        p_end = progress_start + (progress_end - progress_start) * idx / total
        step_text = f"🟢 步骤 2/2：消除任务 {idx}/{total}（进行中 {int(p_start)}%）"
        ctx = {**ctx, "result": _result_rows(result_rows), "step": step_text,
               "status": "🔄 消除中"}
        yield _pack(log.add(f"▶ 步骤 2/2：开始消除任务 {idx}/{total}"
                            f"（遮罩 {task.get('mask_filename', '?')}）当前总进度 {int(p_start)}%"),
                    p_start, ctx)
        task_start = time.time()
        # 超分模型缺失时优雅降级：跳过超分，直接输出生成分辨率
        _up = upscale_model
        if _up and not os.path.exists(
                os.path.join(COMFY_ROOT, "models", "upscale_models", _up)):
            log.add(f"⚠️ 超分模型 {_up} 未找到，跳过超分（输出将为生成分辨率）")
            _up = None
        try:
            prefix = f"removed_{uuid.uuid4().hex[:8]}"
            prompt, _ = build_removal_prompt(
                task["comfy_name"], task["mask_abspath"], task["fps"],
                task["steps"], 6, task["seed"], task["grow"],
                task.get("blocks_to_swap", 40), task.get("context_frames", 81), prefix,
                task.get("max_size", 832), attention_mode, use_compile,
                _up, task.get("orig_longest"))
            prompt_id = client.queue_prompt(prompt)
        except Exception as e:
            result_rows.append([idx, task.get("mask_filename", ""), f"出错: {e}", ""])
            yield _pack(log.add(f"❌ 任务 {idx} 提交失败: {e}"),
                        progress_start + (progress_end - progress_start) * idx / total,
                        {**ctx, "result": _result_rows(result_rows),
                         "step": f"🔴 步骤 2/2：任务 {idx}/{total} 失败"})
            continue

        holder = {}
        for t in _poll_until(prompt_id, 3600, log, f"消除任务{idx}/{total}",
                             progress_start + (progress_end - progress_start) * (idx - 0.5) / total,
                             ctx, holder):
            yield t
        if holder.get("error"):
            result_rows.append([idx, task.get("mask_filename", ""), f"失败: {holder['error']}", ""])
            yield _pack(log.add(f"⚠️ 任务 {idx} 失败: {holder['error']}"),
                        progress_start + (progress_end - progress_start) * idx / total,
                        {**ctx, "result": _result_rows(result_rows),
                         "step": f"🔴 步骤 2/2：任务 {idx}/{total} 失败"})
            continue

        outputs = holder.get("outputs")
        videos = client.get_output_videos(outputs)
        if not videos:
            result_rows.append([idx, task.get("mask_filename", ""), "失败（无输出）", ""])
            yield _pack(log.add(f"⚠️ 任务 {idx} 无输出"),
                        progress_start + (progress_end - progress_start) * idx / total,
                        {**ctx, "result": _result_rows(result_rows),
                         "step": f"🔴 步骤 2/2：任务 {idx}/{total} 失败"})
            continue

        local = client.download_output(videos[0], os.path.join(WORK_DIR, "outputs"))
        # 裁出目标帧数（= 原片帧数 + EXTRA_FRAMES）：为兼容 WanVideo 的 4k+1 约束，scale_video 已把
        # 输入补齐到 >= (原帧数+EXTRA) 的最小 4k+1，模型会精确输出该帧数 M。
        # 目标帧数 = M - pad，其中 pad 由 (原帧数+EXTRA) 反推得到（与 scale_video 公式一致），
        # 因此成品 = (原帧数 + EXTRA) 帧，即末尾比原片多 EXTRA_FRAMES 帧。
        # 裁好后把裁后文件覆盖 ComfyUI output/ 里的原始（补齐）副本，保证“output 目录”与“手动目录”完全一致。
        try:
            # 由目标帧数反推补帧数 pad（与 scale_video 中公式一致）
            rf = int(task.get("target_frames") or 0)
            pad = 0
            if rf > 1 and (rf - 1) % 4 != 0:
                m = 4 * ((rf - 1) // 4) + 1
                if m < rf:
                    m += 4
                pad = m - rf
            M = _count_frames_ffprobe(local)
            if pad and M > pad:
                target = M - pad
                if target > 0:
                    trimmed = local + ".trim.mp4"
                    tcmd = [FFMPEG, "-y", "-i", local, "-frames:v", str(target),
                            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                            "-c:a", "copy", trimmed]
                    subprocess.run(tcmd, check=True, capture_output=True)
                    if os.path.exists(trimmed) and os.path.getsize(trimmed) > 0:
                        os.replace(trimmed, local)
                        log.add(f"ℹ️ 已裁出 {target} 帧（含末尾附加 {EXTRA_FRAMES} 帧）: 模型输出 {M} → {target}（去除补齐 {pad} 帧）")
                    else:
                        log.add(f"⚠️ 裁剪产物异常，保留原始 {M} 帧")
            elif M:
                log.add(f"ℹ️ 模型输出 {M} 帧，无需裁剪（已是目标帧数，含末尾附加 {EXTRA_FRAMES} 帧）")
            # 同步 ComfyUI output/ 副本：用裁后 local 覆盖，确保两个文件夹帧数一致
            comfy_out = _first_video_abspath(videos)
            try:
                if comfy_out and os.path.abspath(comfy_out) != os.path.abspath(local):
                    shutil.copy2(local, comfy_out)
                else:
                    fb = os.path.join(OUTPUT_DIR, videos[0]["filename"])
                    os.makedirs(OUTPUT_DIR, exist_ok=True)
                    shutil.copy2(local, fb)
                log.add("ℹ️ 已同步 output 目录副本（与手动目录一致）")
            except Exception as e:
                log.add(f"⚠️ 未能同步 output 目录副本: {e}")
        except Exception as e:
            log.add(f"⚠️ 帧数裁剪跳过（不影响出片）: {e}")
        secs = int(time.time() - task_start)
        # 复制到用户设置的「输出目录 / 文件名（自动加 01/02…）」
        base_dir = out_dir or OUT_DIR
        base_name = out_name or OUT_NAME
        final_path = _next_output_path(base_dir, base_name)
        try:
            shutil.move(local, final_path)
        except Exception:
            shutil.copy2(local, final_path)
        result_rows.append([idx, task.get("mask_filename", ""), "完成", final_path])
        yield _pack(log.add(f"✅ 步骤 2/2：任务 {idx}/{total} 消除完成，耗时 {secs}s，总进度 {int(p_end)}%"),
                    p_end,
                    {**ctx, "result": _result_rows(result_rows),
                     "step": f"✅ 步骤 2/2：任务 {idx}/{total} 完成（{secs}s，{int(p_end)}%）"})

    if result_rows_passed:
        # 由调用方（_consume_loop）负责整体收尾，这里不再重复 yield 完成日志
        return
    yield _pack(log.add(
        f"🎉 队列全部完成，共 {total} 个任务，总耗时 {int(time.time() - log.start)}s"),
        100, {**ctx, "result": _result_rows(result_rows),
              "step": "🎉 全部完成", "status": "✅ 完成"})


# ----------------------------------------------------------------------------
# ComfyUI 提交 / 下载封装
# ----------------------------------------------------------------------------
def _first_video_abspath(videos):
    if not videos:
        return None
    v = videos[0]
    return os.path.join(OUTPUT_DIR, v.get("subfolder", ""), v["filename"])


# ----------------------------------------------------------------------------
# 回调函数（Gradio 事件）
# ----------------------------------------------------------------------------
def check_comfyui():
    try:
        client._get_json("/system_stats")
        return "✅ ComfyUI 已连接 (http://127.0.0.1:8188)"
    except Exception:
        return "❌ 无法连接 ComfyUI，请先启动 ComfyUI 再使用本界面"


def on_load_paths():
    """页面加载 / 点「自动检测」时：自动检测并填入路径配置；同时应用为全局变量。"""
    cr, ff, py, api = auto_detect_paths()
    apply_paths(cr, ff, api, "", "removed")
    return cr, ff, py, api, OUT_DIR, "removed"


def on_load_all():
    """启动/重置时：优先用已保存的 settings.json 回填全部参数，缺失项自动检测；并应用全局路径。
    返回顺序需与 demo.load 的 outputs 列表一致。"""
    cfg = load_settings()
    cr, ff, py, api = auto_detect_paths()
    comfy_root = (cfg.get("comfy_root") or "").strip() or cr
    ffmpeg = (cfg.get("ffmpeg") or "").strip() or ff
    python = (cfg.get("python") or "").strip() or py
    api_url = (cfg.get("api") or "").strip() or api
    out_dir = cfg.get("out_dir") or ""
    out_name = (cfg.get("out_name") or "").strip() or "removed"
    # 应用全局路径（OUT_DIR/OUT_NAME/FFMPEG 等供后续任务使用）
    apply_paths(comfy_root, ffmpeg, api_url, out_dir, out_name)
    return (
        comfy_root, ffmpeg, python, api_url, out_dir, out_name,
        int(cfg.get("max_size", 832)),
        int(cfg.get("max_frames", 0)),
        int(cfg.get("steps", 6)),
        int(cfg.get("seed", -1)),
        int(cfg.get("grow", 20)),
        int(cfg.get("blocks_to_swap", 40)),
        int(cfg.get("context_frames", 81)),
        cfg.get("attention_mode", "sageattn"),
        bool(cfg.get("use_compile", False)),
        bool(cfg.get("use_upscale", True)),
    )


def on_auto_save(comfy_root, ffmpeg, python, api, out_dir, out_name,
                 max_size, max_frames, steps, seed, grow,
                 blocks_to_swap, context_frames, attention_mode,
                 use_compile, use_upscale):
    """任一参数变更时自动把全部 UI 参数写入 settings.json（落盘即可，无需手动点保存）。
    注意：此处只保存，不调用 apply_paths——路径类的全局应用由任务开始时
    （on_video_upload / on_start_task）统一执行，避免每次击键都重连 ComfyUI。"""
    try:
        save_settings({
            "comfy_root": comfy_root, "ffmpeg": ffmpeg, "python": python, "api": api,
            "out_dir": out_dir, "out_name": out_name,
            "max_size": int(max_size), "max_frames": int(max_frames),
            "steps": int(steps), "seed": int(seed), "grow": int(grow),
            "blocks_to_swap": int(blocks_to_swap), "context_frames": int(context_frames),
            "attention_mode": attention_mode, "use_compile": bool(use_compile),
            "use_upscale": bool(use_upscale),
        })
        return "✅ 参数已自动保存到 settings.json（下次启动自动读取）"
    except Exception as e:
        return f"⚠️ 自动保存失败: {e}"


def on_video_upload(video_path, max_size, max_frames,
                    comfy_root, ffmpeg, py_path, api, out_dir, out_name):
    apply_paths(comfy_root, ffmpeg, api, out_dir, out_name)
    if not video_path:
        return None, None, "请先上传视频", gr.update(maximum=0, value=0), None, [0, 0], 0
    try:
        total, fps, ow, oh = read_video_meta(video_path)   # 原片尺寸
        if total <= 0:
            return None, None, "无法读取视频（格式不受支持？）", gr.update(maximum=0, value=0), None, [0, 0], 0
        stable = os.path.join(WORK_DIR, f"upload_{uuid.uuid4().hex[:8]}.mp4")
        stable, scaled, real_frames = scale_video(video_path, stable, int(max_size), int(max_frames))
        _, fps, w, h = read_video_meta(stable)
        frame0 = extract_frame(stable, 0)
        tag = "（已缩放）" if scaled else ""
        info = f"原片 {ow}×{oh} · 处理 {w}×{h} · 帧数 {real_frames} · {fps:.1f} fps {tag}"
        return frame0, stable, info, gr.update(maximum=max(0, real_frames - 1), value=0), frame0, [ow, oh], real_frames
    except Exception as e:
        return None, None, f"读取失败: {e}", gr.update(maximum=0, value=0), None, [0, 0], 0


def on_frame_select(video_path, frame_idx):
    if not video_path:
        return None, [], [], None
    frame = extract_frame(video_path, frame_idx)
    return frame, [], [], frame


def on_point_click(evt: gr.SelectData, clean_frame, mode, pos_points, neg_points):
    if clean_frame is None:
        return clean_frame, pos_points, neg_points
    x, y = evt.index
    if mode == "正面点（要移除）":
        pos_points = pos_points + [[x, y]]
    else:
        neg_points = neg_points + [[x, y]]
    annotated = draw_points(clean_frame, pos_points, neg_points)
    return annotated, pos_points, neg_points


def on_clear_points(clean_frame):
    if clean_frame is None:
        return clean_frame, [], []
    return clean_frame, [], []


def on_undo_point(clean_frame, mode, pos_points, neg_points):
    if clean_frame is None:
        return clean_frame, pos_points, neg_points
    if mode == "正面点（要移除）" and pos_points:
        pos_points = pos_points[:-1]
    elif neg_points:
        neg_points = neg_points[:-1]
    annotated = draw_points(clean_frame, pos_points, neg_points)
    return annotated, pos_points, neg_points


# —— 一键开始任务：自动生成遮罩 → 入队 → 自动开始消除队列 ——
def on_start_task(video_path, frame_idx, pos_points, neg_points,
                  steps, seed, grow, blocks_to_swap, context_frames, max_size,
                  attention_mode, use_compile, use_upscale, orig_wh, stable_frames,
                  comfy_root, ffmpeg, py_path, api, out_dir, out_name):
    apply_paths(comfy_root, ffmpeg, api, out_dir, out_name)
    log = _Logger()
    if not video_path:
        yield _pack(log.add("❌ 请先上传视频"),
                    0, {"result": [], "status": "❌ 缺少视频",
                        "queue": [], "step": "🔴 缺少视频"})
        return
    if not pos_points:
        yield _pack(log.add("❌ 请先点选至少一个正面点（要移除的物体）"),
                    0, {"result": [], "status": "❌ 缺少点",
                        "queue": [], "step": "🔴 缺少点"})
        return

    ctx_base = {"result": [], "queue": [], "preview": None}
    yield _pack(log.add("▶ 开始任务：自动生成遮罩 → 消除（含 AI 超分）；单视频串行处理，完成后可再点「开始任务」处理下一个。"),
                3, {**ctx_base, "step": "🟡 步骤 1/2：准备中（3%）", "status": "🔄 初始化"})

    # ---- 步骤 1：自动生成遮罩 ----
    try:
        _, fps, _, _ = read_video_meta(video_path)
        comfy_name = client.upload_video(video_path)
        prefix = f"mask_{uuid.uuid4().hex[:8]}"
        mprompt, _ = build_mask_prompt(
            comfy_name, pos_points, neg_points, frame_idx, fps, prefix)
    except Exception as e:
        yield _pack(log.add(f"❌ 准备遮罩失败: {e}"),
                    0, {**ctx_base, "step": "🔴 步骤 1/2 失败", "status": "❌ 失败"})
        return

    yield _pack(log.add("▶ 步骤 1/2：生成遮罩（SAM2 前向+后向跟踪整段视频）…（10%）"),
                10, {**ctx_base, "step": "🟡 步骤 1/2：生成遮罩（SAM2）（10%）", "status": "🔄 生成遮罩"})

    mask_start = time.time()
    try:
        prompt_id = client.queue_prompt(mprompt)
    except Exception as e:
        yield _pack(log.add(f"❌ 提交遮罩任务失败: {e}"),
                    0, {**ctx_base, "step": "🔴 步骤 1/2 失败", "status": "❌ 失败"})
        return

    holder = {}
    for t in _poll_until(prompt_id, 1200, log, "遮罩生成", 45,
                         {**ctx_base, "step": "🟡 步骤 1/2：生成遮罩（SAM2）（45%）", "status": "🔄 生成遮罩"},
                         holder):
        yield t
    if holder.get("error"):
        yield _pack(log.add("⛔ 任务中止（遮罩生成失败）"),
                    45, {**ctx_base, "step": "🔴 步骤 1/2 失败", "status": "❌ 失败"})
        return

    outputs = holder.get("outputs")
    videos = client.get_output_videos(outputs)
    if not videos:
        yield _pack(log.add("❌ 遮罩生成失败（无输出），请检查 ComfyUI 控制台"),
                    45, {**ctx_base, "step": "🔴 步骤 1/2 失败", "status": "❌ 失败"})
        return

    mask_secs = int(time.time() - mask_start)
    mask_abspath = _first_video_abspath(videos)
    ow, oh = (list(orig_wh) + [0, 0])[:2]
    orig_longest = max(int(ow), int(oh)) if (ow and oh) else None
    task = {
        "video_path": video_path,
        "comfy_name": comfy_name,
        "fps": fps,
        "mask_abspath": mask_abspath,
        "mask_filename": videos[0]["filename"],
        "frame_index": int(frame_idx),
        "steps": int(steps),
        "seed": int(seed),
        "grow": int(grow),
        "blocks_to_swap": int(blocks_to_swap),
        "context_frames": int(context_frames),
        "max_size": int(max_size),
        "orig_w": int(ow), "orig_h": int(oh), "orig_longest": orig_longest,
        "target_frames": (int(stable_frames) + EXTRA_FRAMES) if stable_frames else None,
    }
    # ---- 步骤 2：直接单任务消除（不再入队，单视频串行处理）----
    ctx = {"result": [], "queue": [], "preview": None,
           "step": "🟡 步骤 2/2：消除中（50%）", "status": "🔄 消除中"}
    yield _pack(log.add(
        f"✅ 步骤 1/2 完成：遮罩已生成 {videos[0]['filename']}（耗时 {mask_secs}s），进入消除（进度 50%）"),
        50, ctx)
    try:
        for t in run_queue([task], log, 50, 100, ctx, attention_mode, use_compile,
                           UPSCALE_MODEL if use_upscale else None, OUT_DIR, OUT_NAME):
            yield t
    except Exception as e:
        yield _pack(log.add(f"❌ 消除阶段失败: {e}"),
                    100, {**ctx, "step": "🔴 步骤 2/2 失败", "status": "❌ 失败"})


def on_clear_all():
    # 清空日志/进度/结果
    return ("", 0, [], "", None, "🟡 空闲")


# ----------------------------------------------------------------------------
# 界面布局
# ----------------------------------------------------------------------------
def build_ui():
    with gr.Blocks(title="视频物体消除", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 视频移动物体消除（一键流程）\n"
                    "上传视频 → 选一帧 → 在帧上点选 **绿色=要移除** / **红色=要保留** → "
                    "点 **🚀 开始任务**：自动完成「生成遮罩 → 消除（含超分）」。"
                    "右侧实时显示「当前步骤 / 进度 / 每步耗时 / 总耗时」。")

        status = gr.Markdown()

        with gr.Accordion("⚙️ 路径与输出设置（启动自动检测，可手动修改）", open=False):
            gr.Markdown("启动时会**自动读取已保存设置**（settings.json），不存在则自动检测并填入下方路径；"
                        "修改任意参数会**自动保存**（路径/视频参数/消除参数全部保存）到 settings.json，下次启动自动生效；无需手动点保存。"
                        "「输出文件名」留空或填如 `课程`，生成时自动在尾部加 `01 / 02 / 03…`（如 `课程01.mp4`）。")
            with gr.Row():
                comfy_root_box = gr.Textbox(label="ComfyUI 根目录",
                                            placeholder="如 E:\\Ordrnary\\ComfyUI-aki-v3\\ComfyUI")
                ffmpeg_box = gr.Textbox(label="ffmpeg 路径", placeholder="留空=使用 PATH 中的 ffmpeg")
            with gr.Row():
                python_box = gr.Textbox(label="Python 解释器（当前运行 Gradio 的 python）",
                                        placeholder="留空=自动检测")
                api_box = gr.Textbox(label="ComfyUI 地址", value="http://127.0.0.1:8188")
            with gr.Row():
                out_dir_box = gr.Textbox(label="最终视频输出目录",
                                        placeholder="留空=ComfyUI/gradio_workspace/outputs")
                out_name_box = gr.Textbox(label="输出文件名（自动加 01/02…）", value="removed")
            with gr.Row():
                btn_detect = gr.Button("🔍 自动检测并填入路径")
            with gr.Row():
                path_status = gr.Markdown("💡 修改任意参数将**自动保存**到 settings.json，下次启动自动读取。")

        with gr.Row():
            # 左：上传 / 选帧 / 点选
            with gr.Column(scale=1, min_width=300):
                video_in = gr.Video(label="1. 上传视频", sources=["upload"])
                with gr.Row():
                    max_size = gr.Slider(256, 1920, value=832, step=64,
                                         label="视频最长边")
                    max_frames = gr.Slider(0, 300, value=0, step=12,
                                           label="最大帧数(0=不限)")
                frame_slider = gr.Slider(minimum=0, maximum=0, value=0, step=1,
                                         label="2. 选择帧", interactive=True)
                video_info = gr.Markdown("")
                mode = gr.Radio(["正面点（要移除）", "负面点（保留）"],
                                 value="正面点（要移除）", label="点选模式")
                with gr.Row():
                    btn_clear = gr.Button("清空点")
                    btn_undo = gr.Button("撤销上一个点")
                gr.Markdown("提示：在右侧图像上点击添加点；绿=要移除，红=要保留。"
                            "点「🚀 开始任务」即自动生成遮罩并消除（含超分），单视频串行处理；"
                            "处理期间请勿重复点击同一视频。")

            # 中：选帧点选 + 一键开始
            with gr.Column(scale=2, min_width=420):
                frame_view = gr.Image(label="3. 在该帧上点选", type="numpy",
                                      interactive=True, image_mode="RGB", height=460)
                btn_start = gr.Button("🚀 开始任务（自动：生成遮罩 → 消除）",
                                      variant="primary", size="lg")
                mask_preview = gr.Video(label="遮罩预览（白色=要移除区域）")

        with gr.Row():
            # 右-上：当前步骤 + 进度 + 日志（固定高度可滚动）
            with gr.Column(scale=2, min_width=420):
                step_md = gr.Markdown("🟡 空闲", elem_classes=["step-md"])
                task_progress = gr.Slider(0, 100, value=0, step=1,
                                          label="任务进度 (%)", interactive=False)
                task_log = gr.Textbox(
                    label="任务日志（步骤流程 / 每步耗时 / 总耗时）",
                    lines=16, max_lines=16, interactive=False,
                    show_copy_button=True)
            # 右-下：结果
            with gr.Column(scale=2, min_width=420):
                with gr.Row():
                    result_df = gr.Dataframe(
                        headers=["#", "遮罩文件", "状态", "输出路径"],
                        label="消除结果", interactive=False, wrap=True)
                    btn_clear_log = gr.Button("清空日志与结果")

        with gr.Accordion("消除参数", open=False):
            with gr.Row():
                steps = gr.Slider(6, 12, value=6, step=1, label="推理步数")
                seed = gr.Number(value=-1, label="随机种子(-1=随机)", precision=0)
                grow = gr.Number(value=20, label="遮罩膨胀 px", precision=0)
            with gr.Row():
                blocks_to_swap = gr.Slider(0, 40, value=40, step=1, label="交换块数")
                context_frames = gr.Slider(1, 128, value=81, step=1, label="上下文帧数")
            with gr.Row():
                # 本机实测仅 sageattn / sdpa 可用（flash_attn / sageattn_3 均未安装），
                # 故仅暴露这两个；若后续安装对应包，可自行在 build_removal_prompt 扩展。
                attention_mode = gr.Dropdown(
                    ["sdpa", "sageattn"], value="sageattn",
                    label="注意力后端（默认 sageattn，≈源项目，更快）")
                use_compile = gr.Checkbox(
                    value=False, label="启用 torch.compile（需先设 TORCHINDUCTOR_CACHE_DIR）")
                use_upscale = gr.Checkbox(
                    value=True, label="超分并调回原分辨率（RealESRGAN 2×，输出≈原片尺寸）")

        state_video = gr.State()
        state_clean_frame = gr.State()
        state_pos = gr.State([])
        state_neg = gr.State([])
        state_orig_wh = gr.State([0, 0])
        state_stable_frames = gr.State(0)

        demo.load(check_comfyui, outputs=status)
        demo.load(
            on_load_all,
            outputs=[comfy_root_box, ffmpeg_box, python_box, api_box, out_dir_box, out_name_box,
                     max_size, max_frames, steps, seed, grow, blocks_to_swap,
                     context_frames, attention_mode, use_compile, use_upscale])

        video_in.change(
            on_video_upload, inputs=[video_in, max_size, max_frames,
                    comfy_root_box, ffmpeg_box, python_box, api_box, out_dir_box, out_name_box],
            outputs=[frame_view, state_video, video_info, frame_slider,
                     state_clean_frame, state_orig_wh, state_stable_frames])

        frame_slider.change(
            on_frame_select, inputs=[state_video, frame_slider],
            outputs=[frame_view, state_pos, state_neg, state_clean_frame])

        frame_view.select(
            on_point_click, inputs=[state_clean_frame, mode, state_pos, state_neg],
            outputs=[frame_view, state_pos, state_neg])

        btn_clear.click(
            on_clear_points, inputs=[state_clean_frame],
            outputs=[frame_view, state_pos, state_neg])

        btn_undo.click(
            on_undo_point, inputs=[state_clean_frame, mode, state_pos, state_neg],
            outputs=[frame_view, state_pos, state_neg])

        # —— 一键开始任务 ——
        btn_start.click(
            on_start_task,
            inputs=[state_video, frame_slider, state_pos, state_neg,
                    steps, seed, grow, blocks_to_swap, context_frames, max_size,
                    attention_mode, use_compile, use_upscale, state_orig_wh,
                    state_stable_frames,
                    comfy_root_box, ffmpeg_box, python_box, api_box, out_dir_box, out_name_box],
            outputs=[task_log, task_progress, result_df,
                     status, mask_preview, step_md],
            concurrency_limit=8)

        # （手动分步按钮「生成遮罩/入队/消除」已移除，统一走「开始任务」单视频串行流程）

        btn_detect.click(
            on_load_paths,
            outputs=[comfy_root_box, ffmpeg_box, python_box, api_box, out_dir_box, out_name_box])

        # 任一参数变更即自动保存到 settings.json（不需要手动点保存）
        _auto_save_inputs = [comfy_root_box, ffmpeg_box, python_box, api_box, out_dir_box, out_name_box,
                             max_size, max_frames, steps, seed, grow, blocks_to_swap,
                             context_frames, attention_mode, use_compile, use_upscale]
        for _comp in _auto_save_inputs:
            _comp.change(on_auto_save, inputs=_auto_save_inputs, outputs=[path_status])

        btn_clear_log.click(
            on_clear_all, inputs=None,
            outputs=[task_log, task_progress, result_df,
                     status, mask_preview, step_md])

        demo.css = """
        .step-md { font-size: 1.05em; font-weight: 600; padding: 6px 10px;
                   background: #f3f4f6; border-radius: 8px; }
        """

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860,
                inbrowser=True, show_error=True,
                allowed_paths=[COMFY_ROOT])
