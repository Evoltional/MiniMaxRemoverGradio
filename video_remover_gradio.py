# -*- coding: utf-8 -*-
"""视频物体消除（精简版）：上传 → 选帧/正负点/扩张 → 生成遮罩 → 加入队列 → 自动处理。

输出严格保持原视频的总帧数与分辨率，并固定使用源项目同款 4× 超分。
"""
import asyncio
import collections
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw

# Windows + Python 3.13 的 Proactor 事件循环在浏览器刷新/断开 SSE 连接时，
# _ProactorBasePipeTransport._call_connection_lost 会对已关闭的 socket 调用
# shutdown(SHUT_RDWR)，抛出无害但刷屏的 ConnectionResetError [WinError 10054]。
# 切换到 Selector 事件循环可从根上避免；必须在导入 gradio/uvicorn 之前设置。
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import video_remover_api as vra

# ---------------------------- 固定参数（源项目复现） ----------------------------
PROCESS_LONGEDGE = 832       # 消除推理分辨率最长边（源项目）
SAM2_MODEL = "sam2_hiera_base_plus.safetensors"
WAN_MODEL = "Wan2_1-MiniMaxRemover_1_3B_fp16.safetensors"
WAN_VAE = "Wan2_1_VAE_bf16.safetensors"
UPSCALE_MODEL = "4xNomosWebPhoto_RealPLKSR.pth"
BLOCKS_TO_SWAP = 40
CONTEXT_FRAMES = 81
ATTENTION_MODE = "sageattn"

POS_COLOR = (46, 160, 67)    # 绿：要移除
NEG_COLOR = (220, 54, 54)    # 红：要保留

CONFIG_PATH = os.path.join(HERE, "settings.json")
DEFAULT_COMFY_ROOT = r"E:\Ordrnary\ComfyUI-aki-v3\ComfyUI"

# ---------------------------- 全局状态 ----------------------------
COMFY_ROOT = ""
OUTPUT_DIR = ""
WORK_DIR = ""
FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
COMFY_API = "http://127.0.0.1:8188"
client = vra.ComfyUIClient()

STATE_LOCK = threading.Lock()
TASK_QUEUE = []              # 待处理任务列表
CURRENT_TASK = None          # 正在处理的任务
RESULTS = []                 # 已完成结果行
LOG_LINES = collections.deque(maxlen=400)
MASK_STATE = {}              # 当前已生成的遮罩及其参数签名
ANCHORS = {}                 # 多帧锚点：{frame_idx: {"pos": [...], "neg": [...]}}
WORKER_STARTED = False
BOOT_AT = time.time()


# ---------------------------- 路径与设置 ----------------------------
def _valid_comfy_root(path):
    return bool(path and os.path.isfile(os.path.join(path, "main.py"))
                and os.path.isdir(os.path.join(path, "models", "diffusion_models"))
                and os.path.isdir(os.path.join(path, "models", "sam2")))


def load_settings():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_settings(values):
    cur = load_settings()
    cur.update({k: v for k, v in values.items() if v is not None})
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cur, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def auto_detect_paths():
    cfg = load_settings()
    candidates = [cfg.get("comfy_root", ""), DEFAULT_COMFY_ROOT]
    cur = HERE
    for _ in range(8):
        candidates.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    comfy_root = next((p for p in candidates if _valid_comfy_root(p)), DEFAULT_COMFY_ROOT)

    ffmpeg = cfg.get("ffmpeg", "") or shutil.which("ffmpeg") or ""
    if not ffmpeg:
        for cand in (r"C:\ffmpeg\bin\ffmpeg.exe", "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
            if os.path.exists(cand):
                ffmpeg = cand
                break
    api = cfg.get("api", "") or "http://127.0.0.1:8188"
    return comfy_root, ffmpeg, sys.executable or "", api


def apply_paths(comfy_root, ffmpeg, api, out_dir="", out_name="removed"):
    global COMFY_ROOT, OUTPUT_DIR, WORK_DIR, FFMPEG, FFPROBE, COMFY_API, client
    COMFY_ROOT = (comfy_root or "").strip() or DEFAULT_COMFY_ROOT
    OUTPUT_DIR = os.path.join(COMFY_ROOT, "output")
    WORK_DIR = os.path.join(COMFY_ROOT, "gradio_workspace")
    for p in (OUTPUT_DIR, WORK_DIR, os.path.join(WORK_DIR, "uploads"),
              os.path.join(WORK_DIR, "masks"), os.path.join(WORK_DIR, "outputs")):
        os.makedirs(p, exist_ok=True)
    FFMPEG = (ffmpeg or "").strip() or "ffmpeg"
    _ffp = os.path.join(os.path.dirname(FFMPEG),
                        os.path.basename(FFMPEG).lower().replace("ffmpeg", "ffprobe"))
    FFPROBE = _ffp if os.path.isfile(_ffp) else (shutil.which("ffprobe") or "ffprobe")
    COMFY_API = (api or "").strip() or "http://127.0.0.1:8188"
    client = vra.ComfyUIClient(COMFY_API)


def model_check_text():
    checks = [
        ("消除模型", os.path.join(COMFY_ROOT, "models", "diffusion_models", WAN_MODEL)),
        ("VAE", os.path.join(COMFY_ROOT, "models", "vae", WAN_VAE)),
        ("SAM2", os.path.join(COMFY_ROOT, "models", "sam2", SAM2_MODEL)),
        ("超分", os.path.join(COMFY_ROOT, "models", "upscale_models", UPSCALE_MODEL)),
    ]
    missing = [name for name, path in checks if not os.path.isfile(path)]
    return ("✅ 模型齐全（4× 自动超分已启用）" if not missing
            else "⚠️ 缺少模型: " + "、".join(missing))


# ---------------------------- 日志与状态 ----------------------------
def _log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with STATE_LOCK:
        LOG_LINES.append(line)
    return "\n".join(LOG_LINES)


def _queue_rows():
    with STATE_LOCK:
        rows = [[i + 1, t["label"], "排队中"] for i, t in enumerate(TASK_QUEUE)]
        if CURRENT_TASK is not None:
            rows.insert(0, [0, CURRENT_TASK["label"], "处理中"])
    return rows


def _result_rows():
    with STATE_LOCK:
        return [list(r) for r in RESULTS]


def _status_text():
    with STATE_LOCK:
        n = len(TASK_QUEUE)
        cur = CURRENT_TASK["label"] if CURRENT_TASK else "空闲"
    return f"**当前任务**：{cur}　｜　**排队中**：{n}　｜　{model_check_text()}"


def ui_refresh():
    with STATE_LOCK:
        log_text = "\n".join(LOG_LINES)
    return log_text, _queue_rows(), _result_rows(), _status_text()


# ---------------------------- 视频工具 ----------------------------
def _count_frames_ffprobe(video_path):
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
    return _count_frames_ffprobe(video_path), fps, w, h


def _pad_to_4k1(n):
    """返回 >= n 的最小 4k+1 帧数（WanVideo 的帧数约束）。"""
    m = 4 * ((max(1, n) - 1) // 4) + 1
    return m if m >= n else m + 4


def scale_video(src, dst):
    """缩放到 832 最长边（保持 fps/帧数），并把末尾克隆补齐到最小 4k+1。
    返回 (real_frames, padded_frames, scaled)。最终成品会精确裁回 real_frames。
    """
    total, fps, w, h = read_video_meta(src)
    if total <= 0:
        raise ValueError("无法读取视频帧数")
    # 宽高对齐到 8 的倍数，与 VHS_LoadVideo(format='AnimateDiff') 的实际输入尺寸
    # 完全一致（如 1280×720 → 832×472），避免选点坐标与 SAM2 输入存在纵向缩放偏差。
    nw, nh = w, h
    if max(nw, nh) > PROCESS_LONGEDGE:
        r = PROCESS_LONGEDGE / float(max(nw, nh))
        nw, nh = int(round(nw * r)), int(round(nh * r))
    nw = max(8, (nw + 7) // 8 * 8)
    nh = max(8, (nh + 7) // 8 * 8)
    vf = [f"scale={nw}:{nh}"] if (nw, nh) != (w, h) else []
    scaled = bool(vf)
    if scaled:
        cmd = [FFMPEG, "-y", "-i", src, "-vf", ",".join(vf),
               "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-an", dst]
        subprocess.run(cmd, check=True, capture_output=True)
        real_frames = _count_frames_ffprobe(dst)
    else:
        shutil.copy(src, dst)
        real_frames = total
    padded = _pad_to_4k1(real_frames)
    pad = padded - real_frames
    if pad > 0:
        tmp = dst + ".pad.mp4"
        cmd = [FFMPEG, "-y", "-i", dst,
               "-vf", f"tpad=stop_mode=clone:stop={pad}",
               "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-an", tmp]
        subprocess.run(cmd, check=True, capture_output=True)
        shutil.move(tmp, dst)
    ensure_silent_audio(dst)
    return real_frames, padded, scaled


def _has_audio(video_path):
    try:
        out = subprocess.run(
            [FFPROBE, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=index", "-of", "csv=p=0", video_path],
            capture_output=True, text=True, timeout=60)
        return bool((out.stdout or "").strip())
    except Exception:
        return False


def ensure_silent_audio(src, dst=None):
    """给无音轨视频补静音 AAC 轨，避免 VHS_LoadVideo 的 LazyAudioMap 在缓存释放时
    抛 'VHS failed to extract audio from ...'。视频流 copy，帧数严格不变。"""
    target = dst or src
    if _has_audio(src):
        if os.path.abspath(target) != os.path.abspath(src):
            shutil.copy(src, target)
        return target
    tmp = src + ".sil.mp4"
    cmd = [FFMPEG, "-y", "-v", "error", "-i", src,
           "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
           "-c:a", "aac", "-b:a", "128k", "-shortest", tmp]
    subprocess.run(cmd, check=True, capture_output=True)
    os.replace(tmp, target)
    return target


def align_mask_frames(src, target_frames, frame_index, dst):
    """兜底对齐遮罩帧数与推理视频严格一致，并补静音轨。
    正常情况 SAM2 双向传播后帧数已相等；若插件未打补丁，则按点选帧位置
    头部/尾部分别克隆补齐，保证时间轴对齐（避免 latents 时间维不匹配）。"""
    n = _count_frames_ffprobe(src)
    target = int(target_frames)
    vf = []
    if n < target:
        head = min(max(0, int(frame_index)), target - n)
        tail = target - n - head
        if head:
            vf.append(f"tpad=start_mode=clone:start={head}")
        if tail:
            vf.append(f"tpad=stop_mode=clone:stop={tail}")
    elif n > target:
        vf.append(f"trim=start_frame=0:end_frame={target},setpts=PTS-STARTPTS")
    cmd = [FFMPEG, "-y", "-v", "error", "-i", src]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-an", dst]
    subprocess.run(cmd, check=True, capture_output=True)
    ensure_silent_audio(dst)
    return n, _count_frames_ffprobe(dst)


def make_overlay_preview(video_path, mask_path, dst, width, height, frames):
    """在原版视频画面上以半透明红色叠加遮罩，生成便于检查效果的预览视频。"""
    w, h = max(2, int(width)), max(2, int(height))
    n = max(1, int(frames))
    vf = (
        f"[0:v]scale={w}:{h},setsar=1[base];"
        f"[1:v]scale={w}:{h},setsar=1,format=gray[gray];"
        f"color=c=red:s={w}x{h}:r=24,format=rgba[red];"
        f"[red][gray]alphamerge,colorchannelmixer=aa=0.45[tint];"
        f"[base][tint]overlay=0:0:format=auto,format=yuv420p[out]"
    )
    cmd = [FFMPEG, "-y", "-v", "error", "-i", video_path, "-i", mask_path,
           "-filter_complex", vf, "-map", "[out]", "-frames:v", str(n),
           "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-an", dst]
    subprocess.run(cmd, check=True, capture_output=True)
    ensure_silent_audio(dst)
    return dst


def trim_to_frames(src, target_frames, dst):
    """精确裁回原视频总帧数，保持输入宽高与像素格式（无音频）。"""
    cmd = [FFMPEG, "-y", "-i", src, "-frames:v", str(target_frames),
           "-c:v", "libx264", "-crf", "18", "-preset", "fast",
           "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", dst]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst


def extract_frame(video_path, frame_idx):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def draw_points(frame_rgb, pos_points, neg_points):
    img = Image.fromarray(frame_rgb.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    r = max(4, frame_rgb.shape[1] // 160)
    for points, color in ((pos_points, POS_COLOR), (neg_points, NEG_COLOR)):
        for (x, y) in points:
            x, y = int(x), int(y)
            d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=max(2, r // 2))
            d.line([x - r - 3, y, x + r + 3, y], fill=color, width=2)
            d.line([x, y - r - 3, x, y + r + 3], fill=color, width=2)
    return np.asarray(img)


def _next_output_path(base_dir, base_name):
    os.makedirs(base_dir, exist_ok=True)
    name = (base_name or "removed").strip() or "removed"
    pat = re.compile(re.escape(name) + r"(\d{2,})\.mp4$")
    maxn = 0
    for f in os.listdir(base_dir):
        m = pat.match(f)
        if m:
            maxn = max(maxn, int(m.group(1)))
    return os.path.join(base_dir, f"{name}{maxn + 1:02d}.mp4")


def _merge_anchors(frame_idx, pos_points, neg_points, anchors):
    """合并已记录的多帧锚点与当前帧点选，按帧号升序返回 [(fi, pos, neg), ...]。"""
    d = {}
    for k, v in (anchors or {}).items():
        try:
            fi = int(k)
            pos = v.get("pos") if isinstance(v, dict) else v[0]
            neg = v.get("neg") if isinstance(v, dict) else v[1]
            if pos:
                d[fi] = {"pos": [[float(p[0]), float(p[1])] for p in pos],
                         "neg": [[float(p[0]), float(p[1])] for p in (neg or [])]}
        except Exception:
            pass
    if pos_points:
        d[int(frame_idx)] = {"pos": [[float(p[0]), float(p[1])] for p in pos_points],
                             "neg": [[float(p[0]), float(p[1])] for p in (neg_points or [])]}
    return [(fi, d[fi]["pos"], d[fi]["neg"]) for fi in sorted(d)]


def _signature(video_path, anchors, expand):
    raw = json.dumps([video_path, anchors, int(expand)],
                     ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


# ---------------------------- 工作流构建 ----------------------------
def _vhs_load_inputs(video):
    return {"video": video, "force_rate": 0, "custom_width": 0, "custom_height": 0,
            "frame_load_cap": 0, "skip_first_frames": 0, "select_every_nth": 1,
            "format": "AnimateDiff"}


def build_mask_prompt(video_name, anchors, fps, expand, prefix):
    """SAM2 多帧锚点 + 双向跟踪 + 遮罩扩张，输出 mask 视频。

    镜头快速移动/缩放时单点提示容易漂移或丢失目标；按帧号依次串接
    Sam2VideoSegmentationAddPoints（后一个用 prev_inference_state 接续前一个），
    在关键帧重新注入正负点，SAM2 传播时会把这些帧都作为条件帧，显著抑制偏移。
    """
    anchors = sorted(anchors, key=lambda a: int(a[0]))
    if not anchors:
        raise ValueError("缺少锚点")
    prompt = {
        "1": {"class_type": "VHS_LoadVideo", "inputs": _vhs_load_inputs(video_name)},
        "2": {"class_type": "DownloadAndLoadSAM2Model", "inputs": {
            "model": SAM2_MODEL, "segmentor": "video", "device": "cuda", "precision": "fp16"}},
    }
    last_add = None
    for idx, (fi, pos_points, neg_points) in enumerate(anchors):
        nid = str(3 + idx)
        inp = {
            "sam2_model": ["2", 0] if last_add is None else [last_add, 0],
            "coordinates_positive": json.dumps(
                [{"x": float(p[0]), "y": float(p[1])} for p in pos_points]),
            "coordinates_negative": json.dumps(
                [{"x": float(p[0]), "y": float(p[1])} for p in (neg_points or [])]),
            "frame_index": int(fi), "object_index": 0,
        }
        if last_add is None:
            inp["image"] = ["1", 0]
        else:
            inp["prev_inference_state"] = [last_add, 1]
        prompt[nid] = {"class_type": "Sam2VideoSegmentationAddPoints", "inputs": inp}
        last_add = nid

    seg_id = str(3 + len(anchors))
    grow_id = str(4 + len(anchors))
    m2i_id = str(5 + len(anchors))
    comb_id = str(6 + len(anchors))
    prompt[seg_id] = {"class_type": "Sam2VideoSegmentation", "inputs": {
        "sam2_model": [last_add, 0], "inference_state": [last_add, 1],
        "keep_model_loaded": False}}
    # GrowMaskWithBlur 的输入/输出均为 MASK，必须在 MaskToImage 之前；
    # VHS_VideoCombine.images 只接受 IMAGE，因此最后一步必须是 MaskToImage。
    prompt[grow_id] = {"class_type": "GrowMaskWithBlur", "inputs": {
        "expand": int(expand), "incremental_expandrate": 0.0,
        "tapered_corners": True, "flip_input": False, "blur_radius": 0.0,
        "lerp_alpha": 1.0, "decay_factor": 1.0, "fill_holes": False,
        "mask": [seg_id, 0]}}
    prompt[m2i_id] = {"class_type": "MaskToImage", "inputs": {"mask": [grow_id, 0]}}
    prompt[comb_id] = {"class_type": "VHS_VideoCombine", "inputs": {
        "images": [m2i_id, 0], "frame_rate": float(fps), "loop_count": 0,
        "filename_prefix": prefix, "format": "video/h264-mp4",
        "pix_fmt": "yuv420p", "crf": 19, "save_metadata": False,
        "trim_to_audio": False, "pingpong": False, "save_output": True}}
    return prompt, comb_id


def _image_scale_inputs(image, max_side):
    return {
        "aspect_ratio": "original", "proportional_width": 1, "proportional_height": 1,
        "fit": "letterbox", "method": "lanczos", "round_to_multiple": "16",
        "scale_to_side": "longest", "scale_to_length": int(max_side),
        "background_color": "#000000", "image": image,
    }


def _wan_encode_inputs(vae, image):
    # 与源工作流完全一致：不开启 VAE tiling，避免二值遮罩在 tile 边界产生接缝/黑块。
    return {"enable_vae_tiling": False, "tile_x": 272, "tile_y": 272,
            "tile_stride_x": 160, "tile_stride_y": 128,
            "noise_aug_strength": 0.0, "latent_strength": 1.0,
            "vae": vae, "image": image}


def build_removal_prompt(video_name, mask_abspath, orig_w, orig_h, prefix):
    """源项目 WanVideo + MiniMaxRemover 消除链；固定 4× 自动超分并精确缩回原分辨率。"""
    tw = max(2, int(orig_w) - int(orig_w) % 2)
    th = max(2, int(orig_h) - int(orig_h) % 2)
    prompt = {
        "1": {"class_type": "VHS_LoadVideo", "inputs": _vhs_load_inputs(video_name)},
        "2": {"class_type": "VHS_VideoInfo", "inputs": {"video_info": ["1", 3]}},
        "3": {"class_type": "LayerUtility: ImageScaleByAspectRatio V2",
              "inputs": _image_scale_inputs(["1", 0], PROCESS_LONGEDGE)},
        "4": {"class_type": "VHS_LoadVideoPath", "inputs": _vhs_load_inputs(mask_abspath)},
        "5": {"class_type": "LayerUtility: ImageScaleByAspectRatio V2",
              "inputs": _image_scale_inputs(["4", 0], PROCESS_LONGEDGE)},
        "6": {"class_type": "ImageToMask", "inputs": {"image": ["5", 0], "channel": "red"}},
        "7": {"class_type": "BlockifyMask", "inputs": {
            "block_size": 32, "device": "cpu", "masks": ["6", 0]}},
        "8": {"class_type": "GetImageRangeFromBatch", "inputs": {
            "start_index": 0, "num_frames": ["2", 6], "images": ["3", 0]}},
        "9": {"class_type": "SolidMask", "inputs": {
            "value": 0.5, "width": ["3", 3], "height": ["3", 4]}},
        "10": {"class_type": "MaskToImage", "inputs": {"mask": ["9", 0]}},
        # 源工作流中 ImageCompositeMasked 与 mask_latents 共用同一个 BlockifyMask 输出；
        # 若合成用原始 mask、编码用 blockify mask，两者区域不一致会产生黑色色块。
        "11": {"class_type": "ImageCompositeMasked", "inputs": {
            "x": 0, "y": 0, "resize_source": False,
            "destination": ["8", 0], "source": ["10", 0], "mask": ["7", 0]}},
        "12": {"class_type": "MaskToImage", "inputs": {"mask": ["7", 0]}},
        "13": {"class_type": "WanVideoVAELoader", "inputs": {
            "model_name": WAN_VAE, "precision": "bf16"}},
        "14": {"class_type": "WanVideoEncode", "inputs": _wan_encode_inputs(["13", 0], ["11", 0])},
        "15": {"class_type": "WanVideoEncode", "inputs": _wan_encode_inputs(["13", 0], ["12", 0])},
        "16": {"class_type": "WanVideoMiniMaxRemoverEmbeds", "inputs": {
            "width": ["3", 3], "height": ["3", 4], "num_frames": ["2", 6],
            "latents": ["14", 0], "mask_latents": ["15", 0]}},
        "17": {"class_type": "WanVideoBlockSwap", "inputs": {
            "blocks_to_swap": BLOCKS_TO_SWAP, "offload_img_emb": False,
            "offload_txt_emb": False, "use_non_blocking": False,
            "vace_blocks_to_swap": 0, "prefetch_blocks": 0, "block_swap_debug": False}},
        "18": {"class_type": "WanVideoModelLoader", "inputs": {
            "model": WAN_MODEL, "base_precision": "fp16_fast",
            "quantization": "disabled", "load_device": "offload_device",
            "attention_mode": ATTENTION_MODE, "rms_norm_function": "default",
            "block_swap_args": ["17", 0]}},
        "19": {"class_type": "WanVideoEnhanceAVideo", "inputs": {
            "weight": 2.0, "start_percent": 0.0, "end_percent": 1.0}},
        "20": {"class_type": "WanVideoContextOptions", "inputs": {
            "context_schedule": "uniform_standard", "context_frames": CONTEXT_FRAMES,
            "context_stride": 4, "context_overlap": 30, "freenoise": True,
            "verbose": False, "fuse_method": "linear"}},
        "21": {"class_type": "WanVideoSampler", "inputs": {
            "steps": 6, "cfg": 1.0, "shift": 3.0, "seed": random.randint(0, 2 ** 63 - 1),
            "force_offload": False, "scheduler": "dpm++_sde", "riflex_freq_index": 0,
            "denoise_strength": 1.0, "batched_cfg": False, "rope_function": "comfy",
            "start_step": 0, "end_step": -1, "add_noise_to_samples": False,
            "model": ["18", 0], "image_embeds": ["16", 0],
            "feta_args": ["19", 0], "context_options": ["20", 0]}},
        "22": {"class_type": "WanVideoDecode", "inputs": {
            "enable_vae_tiling": False, "tile_x": 272, "tile_y": 272,
            "tile_stride_x": 144, "tile_stride_y": 128, "normalization": "default",
            "vae": ["13", 0], "samples": ["21", 0]}},
        "200": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": UPSCALE_MODEL}},
        "201": {"class_type": "ImageUpscaleWithModel", "inputs": {
            "upscale_model": ["200", 0], "image": ["22", 0]}},
        "202": {"class_type": "ImageScale", "inputs": {
            "image": ["201", 0], "upscale_method": "lanczos",
            "width": tw, "height": th, "crop": "disabled"}},
        "25": {"class_type": "VHS_VideoCombine", "inputs": {
            "frame_rate": ["2", 0], "loop_count": 0,
            "filename_prefix": prefix, "format": "video/h264-mp4",
            "pix_fmt": "yuv420p", "crf": 19, "save_metadata": False,
            "trim_to_audio": False, "pingpong": False, "save_output": True,
            "images": ["202", 0]}},
    }
    return prompt, "25"


def _detect_error(outputs):
    st = outputs.get("status", {})
    if isinstance(st, dict) and st.get("status_str") == "error":
        parts = [str(m[1].get("message", "")) for m in st.get("messages", [])
                 if isinstance(m, list) and len(m) > 1 and isinstance(m[1], dict)]
        parts = [p for p in parts if p]
        return "ComfyUI 执行错误: " + " | ".join(parts) if parts else "ComfyUI 执行错误"
    return None


def _is_conn_refused(exc):
    s = str(exc).lower()
    return any(k in s for k in ("10061", "econnrefused", "connectionrefused",
                                "actively refused", "actively-refused", "主动拒绝"))


def _wait_result(prompt_id, timeout, phase, heartbeat=True):
    """轮询单个 /history/{prompt_id}，返回 outputs；出错抛异常。
    ComfyUI 进程崩溃/端口拒绝时快速失败，不再空等 3600 秒。"""
    deadline = time.time() + timeout
    started = time.time()
    last_beep = started
    conn_fails = 0
    while time.time() < deadline:
        try:
            hist = client._get_json(f"/history/{prompt_id}", timeout=30)
            conn_fails = 0
            if prompt_id in hist:
                out = hist[prompt_id]
                err = _detect_error(out)
                if err:
                    raise RuntimeError(err)
                return out
        except Exception as e:
            if "404" not in str(e):
                _log(f"… {phase} 轮询异常: {e}")
                if _is_conn_refused(e):
                    conn_fails += 1
                    if conn_fails >= 4:
                        log_path = os.path.join(COMFY_ROOT, "user", "comfyui.log")
                        raise RuntimeError(
                            f"ComfyUI 已断开（{COMFY_API} 连续拒绝连接），{phase} 已中止，"
                            f"避免空等；请重启 ComfyUI"
                            + (f" 并查看 {log_path}" if os.path.isfile(log_path) else ""))
                else:
                    conn_fails = 0
        if heartbeat and time.time() - last_beep >= 30:
            _log(f"… {phase} 进行中，已等待 {int(time.time() - started)}s")
            last_beep = time.time()
        time.sleep(2)
    raise TimeoutError(f"{phase} 超时（{timeout}s）")


# ---------------------------- 队列后台自动处理 ----------------------------
def _process_task(task):
    t0 = time.time()
    prefix = f"removed_{uuid.uuid4().hex[:8]}"
    # 消除前强校验：遮罩与推理视频帧数必须严格相等，否则 WanVideoEncode 的
    # latents 与 mask_latents 时间维不一致，采样会失败。
    comfy_video = os.path.join(COMFY_ROOT, "input", task["comfy_name"])
    if os.path.isfile(comfy_video):
        vf = _count_frames_ffprobe(comfy_video)
        mf = _count_frames_ffprobe(task["mask_abspath"])
        if mf != vf:
            aligned = os.path.join(WORK_DIR, "masks", f"fix_{uuid.uuid4().hex[:8]}.mp4")
            before, after = align_mask_frames(task["mask_abspath"], vf, 0, aligned)
            os.replace(aligned, task["mask_abspath"])
            _log(f"… 消除前遮罩帧数对齐：{before} → {after} 帧（推理视频 {vf} 帧）")
    prompt, _ = build_removal_prompt(
        task["comfy_name"], task["mask_abspath"],
        task["orig_w"], task["orig_h"], prefix)
    _log(f"▶ 开始消除：{task['label']}（目标 {task['real_frames']} 帧 · "
         f"{task['orig_w']}×{task['orig_h']} · 4× 自动超分）")
    pid = client.queue_prompt(prompt)
    outputs = _wait_result(pid, 3600, "消除")
    videos = client.get_output_videos(outputs)
    if not videos:
        raise RuntimeError("ComfyUI 未返回视频输出")
    local = client.download_output(videos[0], os.path.join(WORK_DIR, "outputs"))
    m = _count_frames_ffprobe(local)
    target = int(task["real_frames"])
    if m != target:
        trimmed = local + ".trim.mp4"
        trim_to_frames(local, target, trimmed)
        os.replace(trimmed, local)
        _log(f"… 帧数对齐：模型输出 {m} 帧 → 裁回原片 {target} 帧")
    else:
        _log(f"… 帧数一致：{m} 帧，无需裁剪")
    final_path = _next_output_path(task["out_dir"], task["out_name"])
    shutil.move(local, final_path)
    secs = int(time.time() - t0)
    _log(f"✅ 完成：{final_path}（耗时 {secs}s）")
    with STATE_LOCK:
        RESULTS.append([len(RESULTS) + 1, task["label"], "完成", final_path])


def _worker_loop():
    while True:
        with STATE_LOCK:
            task = TASK_QUEUE.pop(0) if TASK_QUEUE else None
            if task is not None:
                CURRENT_TASK = task
        if task is None:
            time.sleep(0.5)
            continue
        try:
            _process_task(task)
        except Exception as e:
            _log(f"❌ 任务失败：{task['label']} — {e}")
            with STATE_LOCK:
                RESULTS.append([len(RESULTS) + 1, task["label"], f"失败: {e}", ""])
        finally:
            with STATE_LOCK:
                CURRENT_TASK = None


def _ensure_worker():
    global WORKER_STARTED
    with STATE_LOCK:
        if not WORKER_STARTED:
            WORKER_STARTED = True
            threading.Thread(target=_worker_loop, daemon=True, name="remover-worker").start()


# 模块加载即确定路径（保证状态查询与 allowed_paths 都基于真实 ComfyUI 根目录）
_cr0, _ff0, _py0, _api0 = auto_detect_paths()
apply_paths(_cr0, _ff0, _api0)
_ensure_worker()


# ---------------------------- 交互回调 ----------------------------
def on_load_all(comfy_root, ffmpeg, py_path, api, out_dir, out_name):
    cfg = load_settings()
    cr = (cfg.get("comfy_root") or "").strip() or comfy_root
    ff = (cfg.get("ffmpeg") or "").strip() or ffmpeg
    api_url = (cfg.get("api") or "").strip() or api
    od = (cfg.get("out_dir") or "").strip() or out_dir
    onm = (cfg.get("out_name") or "").strip() or out_name
    apply_paths(cr, ff, api_url, od, onm)
    _log("界面已加载，队列自动处理已就绪")
    return cr, ff, py_path, api_url, od, onm


def on_detect_paths():
    cr, ff, py, api = auto_detect_paths()
    apply_paths(cr, ff, api)
    _log("已自动检测路径：" + cr)
    return cr, ff, py, api


def on_auto_save(comfy_root, ffmpeg, py_path, api, out_dir, out_name, expand):
    """真实用户修改时保存路径/扩张值到 settings.json（启动回填阶段抑制）。"""
    if time.time() - BOOT_AT < 3:
        return None
    apply_paths(comfy_root, ffmpeg, api, out_dir, out_name)
    save_settings({"comfy_root": comfy_root, "ffmpeg": ffmpeg, "python": py_path,
                   "api": api, "out_dir": out_dir, "out_name": out_name,
                   "expand": int(expand or 0)})
    return None


def on_video_upload(video_path, comfy_root, ffmpeg, api, out_dir, out_name):
    apply_paths(comfy_root, ffmpeg, api, out_dir, out_name)
    if not video_path:
        return None, None, "请先上传视频", gr.update(maximum=0, value=0), None, [0, 0], 0, "请上传视频", {}
    try:
        total, fps, ow, oh = read_video_meta(video_path)
        stable = os.path.join(WORK_DIR, "uploads", f"stable_{uuid.uuid4().hex[:8]}.mp4")
        real_frames, padded_frames, scaled = scale_video(video_path, stable)
        _, sfps, sw, sh = read_video_meta(stable)
        frame0 = extract_frame(stable, 0)
        info = (f"原片 {ow}×{oh} · {total} 帧 · {fps:.2f} fps ｜ "
                f"推理 {sw}×{sh} · 补齐 {padded_frames} 帧（输出将精确裁回 {total} 帧）")
        with STATE_LOCK:
            MASK_STATE.clear()
            ANCHORS.clear()
        _log(f"上传视频：{os.path.basename(video_path)}（{info}）")
        return (frame0, stable, info, gr.update(maximum=max(0, real_frames - 1), value=0),
                frame0, [ow, oh], real_frames, "已上传，请选帧并点选正负点", {})
    except Exception as e:
        _log(f"❌ 视频读取失败：{e}")
        return None, None, f"读取失败: {e}", gr.update(maximum=0, value=0), None, [0, 0], 0, "读取失败", {}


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
    return draw_points(clean_frame, pos_points, neg_points), pos_points, neg_points


def on_clear_points(clean_frame):
    return clean_frame, [], []


def on_undo_point(clean_frame, mode, pos_points, neg_points):
    if clean_frame is None:
        return clean_frame, pos_points, neg_points
    if mode == "正面点（要移除）" and pos_points:
        pos_points = pos_points[:-1]
    elif mode != "正面点（要移除）" and neg_points:
        neg_points = neg_points[:-1]
    return draw_points(clean_frame, pos_points, neg_points), pos_points, neg_points


def _anchor_status(anchors):
    merged = _merge_anchors(-1, [], [], anchors)
    if not merged:
        return "锚点：无（当前帧点选即为一个锚点）"
    return "锚点：" + "、".join(f"帧{fi}({len(p)}正/{len(n)}负)" for fi, p, n in merged)


def on_add_anchor(frame_idx, pos_points, neg_points, anchors):
    """记录当前帧的正负点为锚点；镜头快速移动时在不同帧补点可纠正 SAM2 跟踪漂移。"""
    anchors = dict(anchors or {})
    if pos_points:
        anchors[int(frame_idx)] = {"pos": [[float(p[0]), float(p[1])] for p in pos_points],
                                   "neg": [[float(p[0]), float(p[1])] for p in (neg_points or [])]}
    with STATE_LOCK:
        ANCHORS.clear()
        ANCHORS.update(anchors)
    msg = _anchor_status(anchors)
    _log(f"📌 已记录锚点：帧 {int(frame_idx)}（共 {len(anchors)} 个锚点）")
    return anchors, msg


def on_clear_anchors():
    with STATE_LOCK:
        ANCHORS.clear()
    return {}, _anchor_status({})


def on_generate_mask(video_path, frame_idx, pos_points, neg_points, expand,
                     comfy_root, ffmpeg, api, out_dir, out_name, state_video, state_anchors):
    """独立生成遮罩：SAM2 多帧锚点双向跟踪 + 用户扩张值，输出原片叠加预览。"""
    apply_paths(comfy_root, ffmpeg, api, out_dir, out_name)
    source = state_video or video_path
    if not source:
        yield "❌ 请先上传视频", None, "请先上传视频"
        return
    anchors = _merge_anchors(frame_idx, pos_points, neg_points, state_anchors)
    if not any(p for _, p, _ in anchors):
        yield "❌ 请先在帧上点选至少一个绿色正面点", None, "缺少正面点"
        return
    try:
        _, fps, _, _ = read_video_meta(source)
        anchor_desc = _anchor_status(state_anchors)
        yield f"⏳ 正在上传并生成遮罩（SAM2 双向跟踪 · {len(anchors)} 个锚点）…", None, "生成遮罩中"
        comfy_name = client.upload_video(source)
        prompt, _ = build_mask_prompt(
            comfy_name, anchors, fps, int(expand),
            f"mask_{uuid.uuid4().hex[:8]}")
        pid = client.queue_prompt(prompt)
        t0 = time.time()
        outputs = _wait_result(pid, 1200, "遮罩生成", heartbeat=True)
        videos = client.get_output_videos(outputs)
        if not videos:
            raise RuntimeError("ComfyUI 未返回遮罩视频")
        mask_local = client.download_output(videos[0], os.path.join(WORK_DIR, "masks"))
        expected_frames = _pad_to_4k1(_count_frames_ffprobe(source))
        mask_frames = _count_frames_ffprobe(mask_local)
        if mask_frames != expected_frames or not _has_audio(mask_local):
            aligned = os.path.join(WORK_DIR, "masks", f"aligned_{uuid.uuid4().hex[:8]}.mp4")
            before, after = align_mask_frames(mask_local, expected_frames, int(frame_idx), aligned)
            os.replace(aligned, mask_local)
            if before != after:
                _log(f"… 遮罩帧数对齐：{before} → {after} 帧（与推理视频一致）")
        with STATE_LOCK:
            MASK_STATE.clear()
            MASK_STATE.update({
                "signature": _signature(source, anchors, expand),
                "path": mask_local,
                "comfy_name": comfy_name,
                "frames": expected_frames,
                "label": f"{len(anchors)} 锚点 · 扩张 {int(expand)}px",
            })
        # 基于原版视频画面生成半透明红色叠加预览，方便直接检查遮罩覆盖范围
        base_video = video_path or source
        orig_frames, _, ow, oh = read_video_meta(base_video)
        preview_path = os.path.join(WORK_DIR, "masks", f"preview_{uuid.uuid4().hex[:8]}.mp4")
        make_overlay_preview(base_video, mask_local, preview_path,
                             ow, oh, min(orig_frames, expected_frames))
        secs = int(time.time() - t0)
        msg = (f"✅ 遮罩已生成（{secs}s · {expected_frames} 帧 · {len(anchors)} 个锚点 · 红色为遮罩区），"
               f"可加入队列；若局部仍有偏移，请在偏移帧补点记录锚点后重新生成")
        _log(msg)
        yield msg, preview_path, anchor_desc
    except Exception as e:
        _log(f"❌ 遮罩生成失败：{e}")
        yield f"❌ 遮罩生成失败：{e}", None, "遮罩失败"


def on_enqueue(video_path, state_video, frame_idx, pos_points, neg_points, expand,
               out_dir, out_name, orig_wh, real_frames,
               comfy_root, ffmpeg, api, state_anchors):
    apply_paths(comfy_root, ffmpeg, api, out_dir, out_name)
    source = state_video or video_path
    if not source:
        return "❌ 请先上传视频", _queue_rows(), "\n".join(LOG_LINES), _status_text()
    anchors = _merge_anchors(frame_idx, pos_points, neg_points, state_anchors)
    if not any(p for _, p, _ in anchors):
        return "❌ 请先点选正面点并生成遮罩", _queue_rows(), "\n".join(LOG_LINES), _status_text()
    with STATE_LOCK:
        mask = dict(MASK_STATE)
    if not mask:
        return "❌ 请先点击「生成遮罩」", _queue_rows(), "\n".join(LOG_LINES), _status_text()
    sig = _signature(source, anchors, expand)
    if sig != mask.get("signature"):
        return ("⚠️ 锚点/点选/扩张已变化，请重新生成遮罩后再加入队列",
                _queue_rows(), "\n".join(LOG_LINES), _status_text())
    ow, oh = int(orig_wh[0]), int(orig_wh[1])
    if ow <= 0 or oh <= 0 or int(real_frames) <= 0:
        return "❌ 视频信息缺失，请重新上传视频", _queue_rows(), "\n".join(LOG_LINES), _status_text()
    label = (f"{os.path.basename(video_path or 'video')} · {len(anchors)} 锚点 · "
             f"扩张 {int(expand)}px · {ow}×{oh} · {int(real_frames)} 帧")
    task = {
        "label": label,
        "comfy_name": mask["comfy_name"],
        "mask_abspath": mask["path"],
        "orig_w": ow, "orig_h": oh,
        "real_frames": int(real_frames),
        "out_dir": (out_dir or "").strip() or os.path.join(WORK_DIR, "outputs"),
        "out_name": (out_name or "").strip() or "removed",
    }
    _ensure_worker()
    with STATE_LOCK:
        TASK_QUEUE.append(task)
    msg = _log(f"➕ 已加入队列（自动处理中）：{label}")
    return msg, _queue_rows(), "\n".join(LOG_LINES), _status_text()


def on_clear_queue():
    with STATE_LOCK:
        n = len(TASK_QUEUE)
        TASK_QUEUE.clear()
    return (_log(f"🗑️ 已清空待处理队列（{n} 个任务，不影响正在执行的任务）"),
            _queue_rows(), _status_text())


def on_clear_log():
    with STATE_LOCK:
        LOG_LINES.clear()
        RESULTS.clear()
    return "\n".join(LOG_LINES), _result_rows()


# ---------------------------- 界面 ----------------------------
def build_ui():
    with gr.Blocks(title="视频物体消除") as demo:
        gr.Markdown("# 视频移动物体消除\n"
                    "上传视频 → 选帧 → 点选 **绿=要移除 / 红=要保留** → 输入遮罩扩张数值 → "
                    "**生成遮罩** → **加入队列**（后台自动处理，输出自动 4× 超分并严格保持原帧数与原分辨率）。\n\n"
                    "**镜头移动/缩放导致遮罩偏移时**：在跟踪开始偏移的帧附近重新点选并点「记录此帧锚点」，"
                    "可跨多个关键帧注入 SAM2 提示，明显抑制漂移；建议每隔 20~40 帧补一个锚点。")

        status_md = gr.Markdown()
        with gr.Accordion("⚙️ 路径与输出设置", open=False):
            gr.Markdown("输出文件名会自动追加 `01 / 02 / 03…`（如 `课程01.mp4`），不会覆盖已有文件。")
            with gr.Row():
                comfy_root_box = gr.Textbox(label="ComfyUI 根目录", value=DEFAULT_COMFY_ROOT)
                ffmpeg_box = gr.Textbox(label="ffmpeg 路径", placeholder="留空=使用 PATH")
            with gr.Row():
                python_box = gr.Textbox(label="Python（当前解释器）", value=sys.executable or "")
                api_box = gr.Textbox(label="ComfyUI 地址", value="http://127.0.0.1:8188")
            with gr.Row():
                out_dir_box = gr.Textbox(label="输出目录",
                                         placeholder="留空=ComfyUI/gradio_workspace/outputs")
                out_name_box = gr.Textbox(label="输出文件名（自动加编号）", value="removed")
            btn_detect = gr.Button("自动检测路径")

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                video_in = gr.Video(label="1. 上传视频", sources=["upload"])
                frame_slider = gr.Slider(0, 0, value=0, step=1, label="2. 自由选择帧")
                video_info = gr.Markdown("")
                mode = gr.Radio(["正面点（要移除）", "负面点（保留）"],
                                value="正面点（要移除）", label="点选模式")
                with gr.Row():
                    btn_undo = gr.Button("撤销上一个点")
                    btn_clear_pts = gr.Button("清空点")
                with gr.Row():
                    btn_add_anchor = gr.Button("📌 记录此帧锚点（防镜头移动偏移）")
                    btn_clear_anchors = gr.Button("清空锚点")
                anchor_status = gr.Markdown("锚点：无（当前帧点选即为一个锚点）")
                expand = gr.Number(value=6, precision=0, label="3. 遮罩扩张数值（px）")
                with gr.Row():
                    btn_mask = gr.Button("4. 生成遮罩", variant="primary")
                    btn_enqueue = gr.Button("5. 加入队列", variant="primary")
                with gr.Row():
                    btn_clear_queue = gr.Button("清空待处理队列")
                    btn_clear_log = gr.Button("清空日志与结果")
                mask_status = gr.Markdown("请上传视频并开始选点")

            with gr.Column(scale=2, min_width=440):
                frame_view = gr.Image(label="在该帧上点选（绿=移除，红=保留）", type="numpy",
                                      interactive=True, image_mode="RGB", height=460)
                mask_preview = gr.Video(label="遮罩预览（原版视频画面 + 红色半透明=要移除区域）")

        with gr.Row():
            with gr.Column(scale=1):
                queue_df = gr.Dataframe(headers=["#", "任务", "状态"],
                                        label="任务队列（后台自动处理）", interactive=False, wrap=True)
            with gr.Column(scale=1):
                result_df = gr.Dataframe(headers=["#", "任务", "状态", "输出路径"],
                                         label="处理结果", interactive=False, wrap=True)
        task_log = gr.Textbox(label="运行日志", lines=12, max_lines=12,
                              interactive=False, show_copy_button=True)

        state_video = gr.State()
        state_clean_frame = gr.State()
        state_pos = gr.State([])
        state_neg = gr.State([])
        state_orig_wh = gr.State([0, 0])
        state_real_frames = gr.State(0)
        state_anchors = gr.State({})

        path_inputs = [comfy_root_box, ffmpeg_box, python_box, api_box, out_dir_box, out_name_box]
        demo.load(on_load_all, inputs=path_inputs, outputs=path_inputs)
        gr.Timer(2.0).tick(ui_refresh, outputs=[task_log, queue_df, result_df, status_md])

        video_in.change(
            on_video_upload,
            inputs=[video_in, comfy_root_box, ffmpeg_box, api_box, out_dir_box, out_name_box],
            outputs=[frame_view, state_video, video_info, frame_slider,
                     state_clean_frame, state_orig_wh, state_real_frames, mask_status, state_anchors])
        frame_slider.change(
            on_frame_select, inputs=[state_video, frame_slider],
            outputs=[frame_view, state_pos, state_neg, state_clean_frame])
        frame_view.select(
            on_point_click, inputs=[state_clean_frame, mode, state_pos, state_neg],
            outputs=[frame_view, state_pos, state_neg])
        btn_clear_pts.click(on_clear_points, inputs=[state_clean_frame],
                            outputs=[frame_view, state_pos, state_neg])
        btn_undo.click(on_undo_point, inputs=[state_clean_frame, mode, state_pos, state_neg],
                       outputs=[frame_view, state_pos, state_neg])
        btn_add_anchor.click(
            on_add_anchor,
            inputs=[frame_slider, state_pos, state_neg, state_anchors],
            outputs=[state_anchors, anchor_status])
        btn_clear_anchors.click(on_clear_anchors, outputs=[state_anchors, anchor_status])

        btn_mask.click(
            on_generate_mask,
            inputs=[video_in, frame_slider, state_pos, state_neg, expand,
                    comfy_root_box, ffmpeg_box, api_box, out_dir_box, out_name_box,
                    state_video, state_anchors],
            outputs=[mask_status, mask_preview, anchor_status],
            concurrency_limit=1)

        btn_enqueue.click(
            on_enqueue,
            inputs=[video_in, state_video, frame_slider, state_pos, state_neg, expand,
                    out_dir_box, out_name_box, state_orig_wh, state_real_frames,
                    comfy_root_box, ffmpeg_box, api_box, state_anchors],
            outputs=[mask_status, queue_df, task_log, status_md],
            concurrency_limit=1)

        btn_clear_queue.click(on_clear_queue, outputs=[task_log, queue_df, status_md])
        btn_clear_log.click(on_clear_log, outputs=[task_log, result_df])
        btn_detect.click(on_detect_paths, outputs=[comfy_root_box, ffmpeg_box, python_box, api_box])

        for comp in [comfy_root_box, ffmpeg_box, python_box, api_box,
                     out_dir_box, out_name_box, expand]:
            comp.change(
                on_auto_save,
                inputs=[comfy_root_box, ffmpeg_box, python_box, api_box,
                        out_dir_box, out_name_box, expand],
                outputs=[])

    return demo


if __name__ == "__main__":
    _cr, _ff, _py, _api = auto_detect_paths()
    _cfg = load_settings()
    apply_paths(_cr, _ff, _api, _cfg.get("out_dir", ""), _cfg.get("out_name", "removed"))
    allowed = [p for p in dict.fromkeys([COMFY_ROOT, WORK_DIR, _cfg.get("out_dir", "")])
               if p and os.path.isdir(p)]
    demo = build_ui()
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860,
                inbrowser=True, show_error=True, allowed_paths=allowed)
