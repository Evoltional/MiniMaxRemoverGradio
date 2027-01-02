# -*- coding: utf-8 -*-
"""
MiniMax-Remover 视频物体消除后端。

链路（基于 minimax_remover_bmo_Workflow.json 改造）：
  1. 上传视频 -> 预览任意帧 -> 点选正面点(要移除) / 负面点(保留)
  2. SAM2 在当前帧注入点，向前后双向传播，得到逐帧二值遮罩 + 遮罩视频
  3. 清理遮罩噪点后，羽化边界值(grow/blur)扩增遮罩，防止边缘遗漏
  4. 按时间分块，默认全片统一一个稳定的矩形裁剪框（避免镜头移动时模型空间窗口跳变；
     可选每块独立框以降低显存/耗时）
  5. 仅把裁剪后的视频 + 裁剪后的遮罩提交给 ComfyUI 的 MinimaxRemoverBMO（显存安全）
  6. 重叠块结果按斜坡权重混合（帧数对齐 Wan VAE 4x 时间压缩：每块取 4k+1 帧），
     再用原视频估计的镜头位移对重绘内容做时序稳定（跟随镜头运动、抑制逐块不一致），
     最后按羽化 alpha 贴回原帧，合成完整视频并保存到项目 outputs 目录
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import torch
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")
COMFY_ROOT = r"E:\Ordrnary\ComfyUI-aki-v3\ComfyUI"
MODELS_DIR = os.path.join(COMFY_ROOT, "models")
SAM2_CKPT = os.path.join(MODELS_DIR, "sam2", "sam2_hiera_base_plus.pt")
WORKFLOW_PATH = os.path.join(PROJECT_DIR, "workflows", "minimax_remover_crop_api.json")

UPLOADS_DIR = os.path.join(PROJECT_DIR, "uploads")
MASKS_DIR = os.path.join(PROJECT_DIR, "masks")
OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")
PREVIEWS_DIR = os.path.join(PROJECT_DIR, "previews")
for _d in (UPLOADS_DIR, MASKS_DIR, OUTPUTS_DIR, PREVIEWS_DIR):
    os.makedirs(_d, exist_ok=True)

MODEL_PATHS = {
    "vae_path": os.path.join(MODELS_DIR, "minimax_vae"),
    "transformer_path": os.path.join(MODELS_DIR, "minimax_transformer"),
    "scheduler_path": os.path.join(MODELS_DIR, "minimax_scheduler"),
}


def get_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    has_audio: bool = False

    def label(self) -> str:
        return f"{self.width}×{self.height} · {self.frame_count} 帧 · {self.fps:.2f} fps · {self.duration:.2f} s"


def probe_video(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n <= 0:
        # 兜底：逐帧计数
        cap = cv2.VideoCapture(path)
        n = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            n += 1
        cap.release()
    # 探测音轨
    has_audio = False
    try:
        out = subprocess.run(
            [get_ffmpeg(), "-i", path], capture_output=True, text=True, timeout=20
        ).stderr
        has_audio = "Audio:" in out
    except Exception:
        pass
    return VideoInfo(path, w, h, fps, n, n / fps if fps > 0 else 0.0, has_audio)


def read_frames(path: str, max_frames: int = 0) -> np.ndarray:
    """读取全部帧为 RGB uint8 [N, H, W, 3]。"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"无法读取视频: {path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if max_frames > 0 and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise RuntimeError("视频中没有可读帧")
    return np.stack(frames, axis=0)


def get_frame(path: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"无法读取第 {index} 帧")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def prepare_working_video(
    src_path: str, max_long_side: int = 0, max_frames: int = 0
) -> VideoInfo:
    """按需限制最长边/帧数，生成统一的工作视频（保留音轨）。"""
    info = probe_video(src_path)
    need_scale = max_long_side > 0 and max(info.width, info.height) > max_long_side
    need_cap = max_frames > 0 and info.frame_count > max_frames
    if not need_scale and not need_cap:
        return info

    dst = os.path.join(UPLOADS_DIR, f"work_{uuid.uuid4().hex[:10]}.mp4")
    vf = ""
    if need_scale:
        vf = (
            f"scale=trunc(iw*min(1,{max_long_side}/max(iw,ih))/2)*2:"
            f"trunc(ih*min(1,{max_long_side}/max(iw,ih))/2)*2"
        )
    cmd = [get_ffmpeg(), "-y", "-i", src_path]
    if vf:
        cmd += ["-vf", vf]
    if need_cap:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p"]
    if info.has_audio:
        cmd += ["-c:a", "aac", "-b:a", "160k"]
    else:
        cmd += ["-an"]
    cmd.append(dst)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError("工作视频预处理失败: " + r.stderr[-1200:])
    return probe_video(dst)


def write_rgb_video(
    path: str, frames: np.ndarray, fps: float, audio_src: str = "", crf: int = 18,
    silent_audio: bool = False,
) -> None:
    """RGB uint8 帧数组 -> mp4（可选混入原视频音轨 / 附加静音音轨）。"""
    n, h, w, c = frames.shape
    assert c == 3
    cmd = [
        get_ffmpeg(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
    ]
    if audio_src and probe_video(audio_src).has_audio:
        # 不加 -shortest：原音轨长度与画面可能有毫秒级误差，-shortest 会截掉最后一帧；
        # 这里以画面帧数为准（视频流完整 n 帧），音轨按自身长度结束
        cmd += ["-i", audio_src, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "160k"]
    elif silent_audio:
        # 附带一条静音音轨：避免 ComfyUI-VideoHelperSuite 读取无音轨视频时
        # ffmpeg 提取音频失败（Output file does not contain any stream）
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "96k", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "fast", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    p.communicate(frames.astype(np.uint8).tobytes())
    if p.returncode != 0:
        raise RuntimeError("视频编码失败: " + p.stderr.decode("utf-8", "ignore")[-1200:])


def write_mask_video(path: str, masks: np.ndarray, fps: float, silent_audio: bool = False) -> None:
    """[N,H,W] uint8 灰度遮罩 -> 无损近似 mp4（yuv444p）。"""
    n, h, w = masks.shape
    rgb = np.repeat(masks[..., None], 3, axis=-1)
    cmd = [
        get_ffmpeg(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
    ]
    if silent_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "96k", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv444p", "-crf", "8", "-preset", "fast", path,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    p.communicate(rgb.astype(np.uint8).tobytes())
    if p.returncode != 0:
        raise RuntimeError("遮罩视频编码失败: " + p.stderr.decode("utf-8", "ignore")[-1200:])


def draw_points(frame: np.ndarray, pos: List[List[float]], neg: List[List[float]]) -> np.ndarray:
    """在预览帧上绘制正面点(绿) / 负面点(红)。"""
    out = frame.copy()
    h, w = out.shape[:2]
    r = max(5, int(min(h, w) * 0.010))
    for i, (x, y) in enumerate(pos, 1):
        cv2.circle(out, (int(x), int(y)), r + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), r, (40, 230, 80), -1, cv2.LINE_AA)
        cv2.putText(out, str(i), (int(x) + r, int(y) - r), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for i, (x, y) in enumerate(neg, 1):
        cv2.circle(out, (int(x), int(y)), r + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), r, (240, 60, 60), -1, cv2.LINE_AA)
        cv2.putText(out, f"-{i}", (int(x) + r, int(y) - r), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# SAM2 追踪
# ---------------------------------------------------------------------------
def _cc_fallback(mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """sam2._C.get_connected_componnets 的纯 cv2 替代实现。

    sam2 的 fill_holes_in_mask_scores() 会在每帧追踪后调用
    sam2.utils.misc.get_connected_components()，而该函数依赖未编译的 CUDA 扩展
    sam2._C：缺扩展时抛 ImportError，被 fill_holes 内部吞掉并打印
    "cannot import name '_C' from 'sam2' ... Skipping the post-processing step"，
    结果遮罩里的小孔洞填充全部被跳过。
    语义与原生算子一致：输入 (N,1,H,W) 0/1，输出同形状的 labels 与逐像素
    所属连通域面积 counts（背景为 0，连通性 8 邻域）。
    """
    arr = mask.detach().to("cpu", torch.uint8).numpy()
    h, w = arr.shape[-2], arr.shape[-1]
    flat = arr.reshape(-1, h, w)
    labels = np.zeros_like(flat, dtype=np.int32)
    counts = np.zeros_like(flat, dtype=np.int32)
    for i in range(flat.shape[0]):
        num, lab, stats, _ = cv2.connectedComponentsWithStats(flat[i], connectivity=8, ltype=cv2.CV_32S)
        if num <= 1:
            continue
        lut = stats[:, cv2.CC_STAT_AREA].astype(np.int32)
        lut[0] = 0
        labels[i] = lab
        counts[i] = lut[lab]
    labels_t = torch.from_numpy(labels).reshape(mask.shape).to(mask.device)
    counts_t = torch.from_numpy(counts).reshape(mask.shape).to(mask.device)
    return labels_t, counts_t


def _install_sam2_cc_fallback() -> None:
    """sam2._C 不可用时，把 misc.get_connected_components 换成纯 Python 实现。"""
    try:
        from sam2 import _C  # noqa: F401
        return  # 原生 CUDA 扩展可用，无需替换
    except ImportError:
        pass
    import sam2.utils.misc as _sam2_misc
    if getattr(_sam2_misc.get_connected_components, "_cc_fallback", False):
        return
    _cc_fallback._cc_fallback = True
    # sam2_video_predictor / sam2_image_predictor 里的 fill_holes_in_mask_scores
    # 在运行时按模块全局名解析 get_connected_components，替换此处即可生效。
    _sam2_misc.get_connected_components = _cc_fallback


class SAM2Tracker:
    def __init__(self, ckpt_path: str = SAM2_CKPT):
        self.ckpt_path = ckpt_path
        self.predictor = None

    @staticmethod
    def _import_sam2_builder():
        """优先用当前 Python 环境的 sam2；若未安装，则只读复用 ComfyUI Python 中的 sam2 及纯 Python 依赖。"""
        import importlib.abc
        import importlib.machinery
        try:
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError:
            comfy_sp = os.path.normpath(os.path.join(COMFY_ROOT, "..", "python", "Lib", "site-packages"))
            if not os.path.isdir(comfy_sp):
                raise
            allow = {"sam2", "hydra", "omegaconf", "antlr4", "iopath", "portalocker"}

            class _ComfySam2Finder(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if path is not None or fullname.split(".")[0] not in allow:
                        return None
                    return importlib.machinery.PathFinder.find_spec(fullname, [comfy_sp])

            sys.meta_path.append(_ComfySam2Finder())
            from sam2.build_sam import build_sam2_video_predictor
        _install_sam2_cc_fallback()
        return build_sam2_video_predictor

    def _ensure_loaded(self):
        if self.predictor is None:
            if not os.path.exists(self.ckpt_path):
                raise FileNotFoundError(f"SAM2 权重不存在: {self.ckpt_path}")
            build_sam2_video_predictor = self._import_sam2_builder()
            self.predictor = build_sam2_video_predictor(
                "configs/sam2/sam2_hiera_b+.yaml",
                ckpt_path=self.ckpt_path,
                device="cuda",
            )
            self.predictor.eval()

    def offload(self):
        """追踪结束后把 SAM2 移回 CPU，给 ComfyUI 留出完整 12GB 显存。"""
        if self.predictor is not None:
            try:
                self.predictor.to("cpu")
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def track(
        self,
        video_path: str,
        points_by_frame: Dict[int, Dict[str, List[List[float]]]],
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        返回 (masks uint8 [N,H,W] 0/255, 视频总帧数)。
        points_by_frame: {frame_index: {"positive": [[x,y],...], "negative": [[x,y],...]}}
        """
        self._ensure_loaded()
        info = probe_video(video_path)
        n_frames, h, w = info.frame_count, info.height, info.width
        annotated = {
            f: pts for f, pts in points_by_frame.items()
            if (pts.get("positive") or pts.get("negative"))
        }
        if not annotated:
            raise ValueError("请至少在一个帧上点选一个正面点")

        self.predictor.to("cuda")
        # 解成 JPEG 帧目录再交给 SAM2，避免依赖 decord（纯 PIL/torch 即可，跨 Python 环境通用）
        frame_dir = os.path.join(PREVIEWS_DIR, f"_sam2_frames_{uuid.uuid4().hex[:8]}")
        os.makedirs(frame_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            cv2.imwrite(os.path.join(frame_dir, f"{idx:05d}.jpg"), bgr,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            idx += 1
        cap.release()
        if idx == 0:
            shutil.rmtree(frame_dir, ignore_errors=True)
            raise RuntimeError("视频无可读帧")

        inference_state = self.predictor.init_state(
            video_path=frame_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
            async_loading_frames=False,
        )
        self.predictor.reset_state(inference_state)
        try:
            for f in sorted(annotated.keys()):
                if f >= n_frames:
                    continue
                pts = annotated[f].get("positive", []) + annotated[f].get("negative", [])
                labels = [1] * len(annotated[f].get("positive", [])) + [0] * len(annotated[f].get("negative", []))
                if not pts:
                    continue
                points = np.asarray(pts, dtype=np.float32)
                labels_arr = np.asarray(labels, dtype=np.int32)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    self.predictor.add_new_points_or_box(
                        inference_state,
                        frame_idx=int(f),
                        obj_id=1,
                        points=points,
                        labels=labels_arr,
                    )

            min_f = min(annotated.keys())
            masks = np.zeros((n_frames, h, w), dtype=np.uint8)
            filled = set()

            # 从最早的点所在帧向前后双向传播；多帧点会自动作为 conditioning frames
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                cnt = 0
                for frame_idx, _, mask_logits in self.predictor.propagate_in_video(inference_state):
                    m = (mask_logits[0, 0] > 0.0).float().cpu().numpy()
                    masks[frame_idx] = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                    filled.add(frame_idx)
                    cnt += 1
                    if progress:
                        progress(cnt, n_frames)

                # 覆盖最早标注帧之前的帧
                if min_f > 0:
                    for frame_idx, _, mask_logits in self.predictor.propagate_in_video(
                        inference_state, start_frame_idx=min_f, reverse=True
                    ):
                        if frame_idx in filled:
                            continue
                        m = (mask_logits[0, 0] > 0.0).float().cpu().numpy()
                        masks[frame_idx] = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                        filled.add(frame_idx)
                        cnt += 1
                        if progress:
                            progress(cnt, n_frames)
            return (masks * 255).astype(np.uint8), n_frames
        finally:
            try:
                self.predictor.reset_state(inference_state)
            except Exception:
                pass
            del inference_state
            shutil.rmtree(frame_dir, ignore_errors=True)
            self.offload()


TRACKER = SAM2Tracker()


# ---------------------------------------------------------------------------
# 遮罩清理、羽化扩张 & 分块裁剪
# ---------------------------------------------------------------------------
def clean_masks(masks_u8: np.ndarray, grow: int = 2) -> np.ndarray:
    """清理 SAM2 遮罩里的孤立小噪点/细毛刺，保留存活连通块的原始轮廓。

    做法类似形态学开重建：
      - 用椭圆核腐蚀，只留下「有厚度」的连通块核心；
      - 再在原始遮罩的连通域标签里，保留核心踏到的标签对应的整块（不回缩形状）。
    画面边界按前景处理（cv2 erode 默认边界），贴边主体不会被从边缘腐蚀掉。
    """
    n, h, w = masks_u8.shape
    if grow <= 0:
        return masks_u8.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow * 2 + 1, grow * 2 + 1))
    out = np.zeros_like(masks_u8)
    for i in range(n):
        b = (masks_u8[i] > 127).astype(np.uint8)
        if not b.any():
            continue
        core = cv2.erode(b, k)
        if not core.any():
            continue
        num, lab = cv2.connectedComponents(b, connectivity=8)
        keep = np.zeros(num, dtype=np.uint8)
        keep[np.unique(lab[core > 0])] = 1
        keep[0] = 0
        out[i] = keep[lab] * 255
    return out


def expand_mask(
    masks_u8: np.ndarray, grow_px: int, blur_px: Optional[float] = None, clean: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    grow_px:  morphological dilation 半径（像素），扩增遮罩边缘，防止遗漏
    blur_px:  Gaussian blur sigma，用于贴回时的柔和 alpha 过渡；
              为 None 时按扩张半径自动推导（界面只保留一个「扩张」参数）
    clean:    先做一次去噪（clean_masks），再膨胀/羽化
    返回 (binary_u8 [N,H,W] 0/255, alpha_float32 [N,H,W] 0..1)
    """
    n, h, w = masks_u8.shape
    base = clean_masks(masks_u8) if clean else masks_u8
    if blur_px is None:
        blur_px = auto_blur_sigma(int(grow_px))
    k = max(1, int(grow_px) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    binary = np.zeros_like(base)
    alpha = np.zeros((n, h, w), dtype=np.float32)
    for i in range(n):
        d = cv2.dilate(base[i], kernel) if grow_px > 0 else base[i].copy()
        binary[i] = d
        alpha[i] = cv2.GaussianBlur(d.astype(np.float32) / 255.0, (0, 0), blur_px) if blur_px > 0 else d.astype(np.float32) / 255.0
    return binary, alpha


def auto_blur_sigma(grow_px: int) -> float:
    """由遮罩扩张半径推导羽化 sigma：扩张越大，贴回过渡带越宽；不扩张则保持硬边。"""
    if grow_px <= 0:
        return 0.0
    return float(max(1.0, min(12.0, grow_px * 0.4)))


def auto_crop_padding(mask_side: int) -> int:
    """按遮罩外接框尺寸自适应外扩留白（32~96px），保证重绘有足够上下文。"""
    return int(max(32, min(96, round(0.12 * max(1, mask_side)))))


MIN_CROP_SIDE = 64


def plan_crop_box(
    region_mask: np.ndarray, padding: Optional[int] = None, align: int = 16
) -> Tuple[Optional[Tuple[int, int, int, int]], str, bool]:
    """为一段帧（一个时间分块）的遮罩规划一个固定裁剪框 (x0,y0,x1,y1)。

    region_mask: [k,H,W] 遮罩（该段所有帧共用一个框，保证 3D 视频模型输入稳定）
    - 框 = 该段遮罩并集外接框 + 自适应留白，宽高各自取整到 align 倍数；
    - 被画面边缘限制时夹紧到画面内；若画面尺寸不是 align 倍数且遮罩顶到边，
      则该方向直接取整幅画面（由节点内部对齐处理），保证遮罩永不被裁掉。
    返回 (box 或 None, 说明, 是否完整覆盖遮罩)；该段没有遮罩时 box 为 None。
    """
    mb = region_mask > 127 if region_mask.dtype != bool else region_mask
    ys, xs = np.where(mb.any(axis=0))
    if len(xs) == 0:
        return None, "该段无遮罩", True
    h, w = mb.shape[1:]
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
    if padding is None:
        padding = auto_crop_padding(max(bw, bh))
    pad = max(0, int(padding))

    def _fit(lo: int, hi: int, limit: int) -> Tuple[int, int]:
        need = hi - lo + 1
        if limit <= MIN_CROP_SIDE or limit <= align:
            return 0, limit
        cap = max(align, (limit // align) * align)
        span = ((need + 2 * pad + align - 1) // align) * align
        span = min(max(MIN_CROP_SIDE, span), cap)
        if span < need:
            return 0, limit
        start = int(round((lo + hi + 1) / 2.0 - span / 2.0))
        start = max(0, min(start, limit - span))
        return start, start + span

    x0, x1 = _fit(bx0, bx1, w)
    y0, y1 = _fit(by0, by1, h)
    covered = bx0 >= x0 and bx1 < x1 and by0 >= y0 and by1 < y1
    if covered:
        note = f"{x1-x0}×{y1-y0} @ ({x0},{y0})，遮罩外接框 {bw}×{bh}，留白 {pad}px"
    else:
        note = f"{x1-x0}×{y1-y0} @ ({x0},{y0})，遮罩 {bw}×{bh} 贴边未完全覆盖"
    return (x0, y0, x1, y1), note, covered


def summarize_mask_extent(alpha: np.ndarray) -> str:
    """给界面显示用的遮罩范围摘要（实际裁剪框在重绘时按块规划）。"""
    ys, xs = np.where(alpha.max(axis=0) > 0.05)
    if len(xs) == 0:
        return ""
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    return f"遮罩轨迹外接框 {bw}×{bh} px；重绘时按时间分块自适应裁剪（块内固定框）"


def snap_chunk_len(chunk_frames: int) -> int:
    """把每块帧数吸附到 4k+1。

    Wan VAE 时间压缩 4 倍：T 帧输入 -> (T-1)//4+1 个 latent -> 解码 4L-3 帧。
    只有 T ≡ 1 (mod 4) 时输出帧数才与输入相等；否则 MinimaxRemoverBMO 节点
    会把缺失的尾部帧用「重复最后一帧」补齐，导致每块末尾冻结、与下一块错位。
    """
    L = int(chunk_frames)
    L = 4 * int(round((L - 1) / 4.0)) + 1
    return max(5, L)


def plan_chunk_ranges(n: int, chunk_frames: int = 17, overlap: int = 4):
    """规划时间分块 [(s,e),...]：块长取 4k+1，重叠 O ≤ 块长一半（保证每帧最多被 2 块覆盖）。"""
    L = snap_chunk_len(chunk_frames)
    O = max(0, min(int(overlap), L // 2))
    stride = L - O
    ranges = []
    s = 0
    while s < n:
        e = min(n, s + L)
        ranges.append((s, e))
        if e >= n:
            break
        s += stride
    return ranges, L, O


def plan_chunk_weights(ranges, n: int, overlap: int):
    """为每帧计算各贡献块的归一化斜坡权重。

    块内中间帧权重 1；头部 O 帧线性升、尾部 O 帧线性降；重叠帧上两块权重和为 1，
    任意多块重叠也做归一化，因此结果是对齐帧位的平滑交叉淡化而非均权重影。
    返回 weights[t] = {chunk_idx: weight}。
    """
    O = max(0, int(overlap))
    cover = [[] for _ in range(n)]
    for ci, (s, e) in enumerate(ranges):
        Lc = e - s
        for j in range(Lc):
            if O > 0:
                u = min(1.0, (j + 1) / (O + 1), (Lc - j) / (O + 1))
            else:
                u = 1.0
            cover[s + j].append((ci, u))
    weights = []
    for t in range(n):
        tot = sum(u for _, u in cover[t]) or 1.0
        weights.append({ci: u / tot for ci, u in cover[t]})
    return weights


def estimate_camera_shifts(
    frames: np.ndarray,
    mask_bool: np.ndarray,
    cut_diff: float = 25.0,
    max_shift: float = 60.0,
    min_resp: float = 0.20,
):
    """用「遮罩以外的画面」逐帧估计镜头平移 (dx,dy)，并标记镜头切点。

    - phaseCorrelate + Hann 窗 × (1 - 目标遮罩权重)：避免被移除目标的自身运动污染镜头估计；
    - 中值滤波（±2 帧）去抖动；
    - 帧差过大、位移过大或相关性过低视为镜头切换，valid[t]=False，此刻不做跨帧稳定。
    返回 (shifts [N,2] float32, resp [N] float32, valid [N] bool)，shifts[t] 表示 t-1 -> t 的平移。
    """
    n, h, w = frames.shape[:3]
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    shifts = np.zeros((n, 2), dtype=np.float32)
    resp_arr = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    for t in range(n - 1):
        union = (mask_bool[t] | mask_bool[t + 1]).astype(np.float32)
        union = cv2.GaussianBlur(union, (0, 0), 5)
        win = hann * (1.0 - union)
        g1 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(frames[t + 1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(g1, g2, win)
        outside = union < 0.01
        diff = float(np.abs(frames[t + 1].astype(np.int16) - frames[t].astype(np.int16))[outside].mean()) if outside.any() else 0.0
        shifts[t + 1] = (dx, dy)
        resp_arr[t + 1] = resp
        valid[t + 1] = (resp >= min_resp) and (abs(dx) < max_shift) and (abs(dy) < max_shift) and (diff < cut_diff)
    # 仅对有效帧做 5 帧中值滤波，抑制单帧估计抖动
    if n >= 3:
        for axis in (0, 1):
            v = shifts[:, axis]
            pad = np.pad(v, (2, 2), mode="edge")
            med = np.median(np.stack([pad[i:i + n] for i in range(5)], axis=0), axis=0)
            shifts[:, axis] = np.where(valid, med, 0.0)
    return shifts, resp_arr, valid


def stabilize_temporal(
    inpaint_frames: np.ndarray,
    frames: np.ndarray,
    alpha: np.ndarray,
    shifts: np.ndarray,
    resp: np.ndarray,
    valid: np.ndarray,
    strength: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """把上一帧已贴回的画面按镜头位移 warp 到当前帧，与当前重绘结果做时序混合。

    原因：逐块扩散模型只看到短窗口，镜头大幅平移时重绘内容容易「钉在屏幕坐标」不跟随
    背景运动，或者块之间重新生成导致纹理/明暗跳变。用原视频估计的镜头平移把上一帧
    的重绘背景带过来，可让重绘区域与周围原画面的光流一致，并抑制静态画面的闪烁。
    镜头切换（valid=False）时跳过混合、直接使用当前帧模型结果，避免跨镜头拖影。
    返回 (composited [N,H,W,3] uint8, stabilized_inpaint [N,H,W,3] uint8)。
    """
    n, h, w = frames.shape[:3]
    strength = float(max(0.0, min(1.0, strength)))
    composited = np.empty_like(frames)
    stabilized = np.empty_like(inpaint_frames)
    prev = None
    for t in range(n):
        base = inpaint_frames[t].astype(np.float32)
        if t > 0 and prev is not None and valid[t] and strength > 0:
            dx, dy = float(shifts[t, 0]), float(shifts[t, 1])
            lam = strength * min(1.0, max(0.4, float(resp[t]) / 0.5))
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                warped = cv2.warpAffine(
                    prev, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                )
            else:
                # 镜头静止时也用上一帧做时序混合，抑制逐块扩散在静止画面上的闪烁
                warped = prev
            gate = np.clip(alpha[t] * 2.0, 0.0, 1.0)[..., None]
            w_blend = lam * gate
            base = base * (1.0 - w_blend) + warped * w_blend
        st = np.clip(base, 0, 255).astype(np.uint8)
        stabilized[t] = st
        a = alpha[t][..., None]
        comp = np.clip(st.astype(np.float32) * a + frames[t].astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
        composited[t] = comp
        prev = comp.astype(np.float32)
    return composited, stabilized


# ---------------------------------------------------------------------------
# ComfyUI API 客户端
# ---------------------------------------------------------------------------
class ComfyUIClient:
    def __init__(self, base_url: str = COMFY_URL):
        self.base_url = base_url.rstrip("/")

    def _url(self, path: str) -> str:
        return self.base_url + path

    def check(self) -> bool:
        try:
            r = requests.get(self._url("/system_stats"), timeout=5)
            return r.ok
        except Exception:
            return False

    def upload(self, file_path: str) -> str:
        with open(file_path, "rb") as f:
            r = requests.post(
                self._url("/upload/image"),
                files={"image": (os.path.basename(file_path), f, "video/mp4")},
                data={"overwrite": "true"},
                timeout=300,
            )
        if not r.ok:
            raise RuntimeError(f"上传至 ComfyUI 失败: {r.status_code} {r.text[:500]}")
        return r.json()["name"]

    def submit(self, prompt: dict, client_id: str = "") -> str:
        r = requests.post(
            self._url("/prompt"),
            json={"prompt": prompt, "client_id": client_id or uuid.uuid4().hex},
            timeout=120,
        )
        if r.status_code != 200:
            detail = r.text[:2500]
            try:
                err = r.json().get("error", {})
                detail = err.get("message", detail) + "\n" + json.dumps(err.get("details", ""), ensure_ascii=False)[:1500]
            except Exception:
                pass
            raise RuntimeError(f"ComfyUI 提交失败({r.status_code}): {detail}")
        return r.json()["prompt_id"]

    def wait_result(self, prompt_id: str, timeout: int = 3600, tick: float = 2.0) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = requests.get(self._url(f"/history/{prompt_id}"), timeout=30)
            if r.ok:
                h = r.json().get(prompt_id)
                if h:
                    st = h.get("status", {})
                    if st.get("status_str") == "error":
                        msgs = [m.get("message", "") for m in st.get("messages", []) if isinstance(m, dict)]
                        raise RuntimeError("ComfyUI 执行出错: " + " | ".join(str(m) for m in msgs)[:2500])
                    return h.get("outputs", {})
            time.sleep(tick)
        raise TimeoutError(f"ComfyUI 任务超时 ({timeout}s)")

    def download_output(self, filename: str, subfolder: str, out_dir: str) -> str:
        params = {"filename": filename, "subfolder": subfolder, "type": "output"}
        r = requests.get(self._url("/view"), params=params, timeout=300)
        if not r.ok:
            raise RuntimeError(f"下载输出失败: {filename} ({r.status_code})")
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, f"{uuid.uuid4().hex[:8]}_{os.path.basename(filename)}")
        with open(dst, "wb") as f:
            f.write(r.content)
        return dst


def build_prompt(video_name: str, mask_name: str, steps: int, iterations: int, seed: int) -> dict:
    wf = json.load(open(WORKFLOW_PATH, encoding="utf-8"))
    wf["1"]["inputs"]["video"] = video_name
    wf["2"]["inputs"]["video"] = mask_name
    wf["4"]["inputs"].update({
        "num_inference_steps": int(steps),
        "iterations": int(iterations),
        "seed": int(seed),
        "auto_download": False,
        **MODEL_PATHS,
    })
    uid = uuid.uuid4().hex[:8]
    wf["5"]["inputs"]["filename_prefix"] = f"MinimaxCrop/{uid}"
    return wf


def _inpaint_chunk(
    client: ComfyUIClient,
    crop_frames: np.ndarray,
    crop_masks: np.ndarray,
    fps: float,
    steps: int,
    iterations: int,
    seed: int,
    tag: str,
) -> np.ndarray:
    """提交单个时间分块到 ComfyUI 裁剪工作流，返回同尺寸重绘帧（矩形裁剪也支持）。

    若本块帧数 n 不满足 4k+1（尾块/短视频），先重复末帧补齐到最近的 4k+1 再送模型：
    Wan VAE 的时间压缩是 4 倍，T 帧输入 -> (T-1)//4+1 个 latent -> 4L-3 帧输出，
    只有 T≡1(mod 4) 时输出帧数才等于输入，否则节点会重复末帧补齐造成冻结卡顿。
    补出来的尾部帧只用于凑 latent 对齐，函数只返回前 n 帧结果。
    """
    n_in, ch, cw, _ = crop_frames.shape
    pad = (1 - n_in) % 4
    if pad:
        crop_frames = np.concatenate(
            [crop_frames, np.repeat(crop_frames[-1:], pad, axis=0)], axis=0
        )
        crop_masks = np.concatenate(
            [crop_masks, np.repeat(crop_masks[-1:], pad, axis=0)], axis=0
        )
    n_pad = n_in + pad
    crop_vid = os.path.join(PREVIEWS_DIR, f"_chunk_video_{tag}.mp4")
    crop_mask_vid = os.path.join(PREVIEWS_DIR, f"_chunk_mask_{tag}.mp4")
    write_rgb_video(crop_vid, crop_frames, fps, crf=16, silent_audio=True)
    write_mask_video(crop_mask_vid, crop_masks, fps, silent_audio=True)

    vname = client.upload(crop_vid)
    mname = client.upload(crop_mask_vid)
    prompt = build_prompt(vname, mname, steps, iterations, seed)
    pid = client.submit(prompt)
    outputs = client.wait_result(pid)

    saved = []
    for node_out in outputs.values():
        for img in node_out.get("images", []):
            if img.get("filename"):
                saved.append((img["filename"], img.get("subfolder", "")))
    if not saved:
        raise RuntimeError("ComfyUI 未返回重绘帧")
    saved.sort(key=lambda s: s[0])
    if len(saved) != n_pad:
        raise RuntimeError(
            f"重绘帧数不匹配: 期望 {n_pad}（输入 {n_in}" + (f"，补齐 {pad}" if pad else "") + f"），实际 {len(saved)}"
        )

    result = np.zeros((n_pad, ch, cw, 3), dtype=np.uint8)
    for i, (fn, sub) in enumerate(saved):
        local = client.download_output(fn, sub, PREVIEWS_DIR)
        arr = np.array(Image.open(local).convert("RGB"))
        if arr.shape[:2] != (ch, cw):
            arr = cv2.resize(arr, (cw, ch), interpolation=cv2.INTER_LINEAR)
        result[i] = arr
        try:
            os.remove(local)
        except OSError:
            pass
    return result[:n_in]


def run_inpaint(
    work_path: str,
    binary_mask: np.ndarray,
    alpha: np.ndarray,
    crop_box: Optional[Tuple[int, int, int, int]] = None,  # 已废弃：裁剪框统一规划，仅为兼容旧调用保留
    steps: int = 12,
    iterations: int = 3,
    seed: int = 42,
    chunk_frames: int = 17,
    overlap: int = 4,
    log: Optional[Callable[[str], None]] = None,
    per_chunk_crop: bool = False,
    temporal_strength: float = 0.8,
) -> Dict[str, object]:
    """分块裁剪 -> MinimaxRemoverBMO 重绘 -> 斜坡混合 -> 镜头运动时序稳定 -> 羽化贴回。

    关键点：
      - 时间分块帧数取 4k+1（默认 17），与 Wan VAE 4x 时间压缩对齐，模型输出帧与输入一一对应；
      - 默认全片统一一个稳定的矩形裁剪框（per_chunk_crop=True 可改为逐块独立框，但镜头移动时
        空间窗口跳变会降低时序一致性）；
      - 块间重叠区按归一化斜坡权重交叉淡化（中间帧权重 1，两端渐入渐出）；
      - 用遮罩以外的原画面估计每帧镜头平移，将上一帧已贴回结果 warp 到当前帧与重绘结果混合，
        让重绘内容随镜头一起运动、不钉在屏幕坐标，并在镜头切换处自动关闭；
      - 最终只在遮罩羽化 alpha 内替换原帧，框外保持原画面。
    """
    log = log or (lambda s: None)
    t0 = time.time()
    info = probe_video(work_path)
    frames = read_frames(work_path)
    n, h, w, _ = frames.shape
    mask_bool = binary_mask > 127
    alpha = np.asarray(alpha, dtype=np.float32)

    ranges, L, O = plan_chunk_ranges(n, chunk_frames, overlap)
    log(f"时间分块：{len(ranges)} 块，每块帧数 {L}（4k+1，对齐 Wan VAE 4x 时间压缩），重叠 {O} 帧"
        f"（steps={steps}, iterations={iterations}, seed={seed}）")
    if L != int(chunk_frames) or O != int(overlap):
        log(f"  · 参数已规整：chunk_frames {chunk_frames}→{L}（需 4k+1），overlap {overlap}→{O}（≤ 块长一半）")

    # 裁剪框规划：默认全片统一（镜头移动时模型空间窗口不跳变）；可选逐块自适应
    global_box = None
    if not per_chunk_crop:
        global_box, gnote, gcov = plan_crop_box(mask_bool)
        if global_box is None:
            raise ValueError("遮罩为空，无法重绘")
        log(f"裁剪框：全片统一 {gnote}" + ("" if gcov else " ⚠️ 遮罩超出画面，边缘可能未覆盖"))
    plans = []
    for s, e in ranges:
        if global_box is not None:
            plans.append((s, e, global_box, gnote, gcov))
        else:
            box, note, covered = plan_crop_box(mask_bool[s:e])
            plans.append((s, e, box, note, covered))
    if per_chunk_crop:
        box_notes = [p[3] for p in plans if p[2] is not None]
        log(f"逐块裁剪框：{len(box_notes)}/{len(plans)} 块有遮罩；" + " | ".join(box_notes[:4]) + (" ..." if len(box_notes) > 4 else ""))
        for ci, (s, e, box, note, covered) in enumerate(plans, 1):
            if box is not None and not covered:
                log(f"  · 分块 {ci}/{len(plans)} (帧 {s}-{e-1}) ⚠️ {note}")

    weights = plan_chunk_weights(ranges, n, O)

    client = None
    if any(p[2] is not None for p in plans):
        client = ComfyUIClient()
        if not client.check():
            raise RuntimeError("无法连接 ComfyUI (127.0.0.1:8188)，请先启动 ComfyUI")

    tag = uuid.uuid4().hex[:8]
    # accum[t] 以原帧为底，只累加各块在自身裁剪框内的差值 * 该块在 t 帧的权重；
    # 所有覆盖 t 的块权重之和为 1，因此等价于对重叠块结果做斜坡混合，且框外恒为原值。
    accum: Dict[int, np.ndarray] = {}
    remaining = [len(weights[t]) for t in range(n)]
    result = np.empty_like(frames)

    def _finalize(t: int) -> None:
        result[t] = np.clip(accum.pop(t), 0, 255).astype(np.uint8)

    for ci, (s, e, box, note, _covered) in enumerate(plans):
        k = e - s
        chunk_res = None
        if box is None:
            log(f"  · 分块 {ci+1}/{len(plans)} (帧 {s}-{e-1})：本块无遮罩，跳过重绘")
        else:
            x0, y0, x1, y1 = box
            ct0 = time.time()
            crop_frames = frames[s:e, y0:y1, x0:x1].copy()
            crop_masks = (mask_bool[s:e, y0:y1, x0:x1].astype(np.uint8) * 255)
            pad_note = ""
            if (k - 1) % 4 != 0:
                pad_note = f"，尾块补齐 {((1 - k) % 4)} 帧对齐 4k+1"
            log(f"  · 分块 {ci+1}/{len(plans)} (帧 {s}-{e-1}，{k} 帧{pad_note}) 裁剪框 {x1-x0}×{y1-y0} @ ({x0},{y0}) 提交…")
            chunk_res = _inpaint_chunk(
                client, crop_frames, crop_masks, info.fps,
                steps, iterations, seed, tag,
            )
            log(f"    完成，耗时 {time.time()-ct0:.1f}s")
        for j in range(k):
            t = s + j
            if t not in accum:
                accum[t] = frames[t].astype(np.float32)
            if chunk_res is not None:
                x0, y0, x1, y1 = box
                wt = weights[t].get(ci, 0.0)
                if wt > 0:
                    orig = frames[t, y0:y1, x0:x1].astype(np.float32)
                    accum[t][y0:y1, x0:x1] += wt * (chunk_res[j].astype(np.float32) - orig)
            remaining[t] -= 1
            if remaining[t] == 0:
                _finalize(t)

    # 镜头运动时序稳定 + 遮罩羽化 alpha 贴回
    shifts, resp, valid = estimate_camera_shifts(frames, mask_bool)
    composited, stabilized = stabilize_temporal(
        result, frames, alpha, shifts, resp, valid, strength=temporal_strength
    )
    n_cut = int((~valid).sum())
    log(f"镜头跟随时序稳定：强度 {temporal_strength:.2f}，检测到 {n_cut} 处镜头切换/低置信帧（跳过跨帧混合）；已按遮罩 alpha 羽化贴回")

    preview_path = os.path.join(PREVIEWS_DIR, f"crop_result_{tag}.mp4")
    write_rgb_video(preview_path, stabilized, info.fps, crf=16)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    final_path = os.path.join(OUTPUTS_DIR, f"removed_{stamp}_{tag}.mp4")
    write_rgb_video(final_path, composited, info.fps, audio_src=work_path, crf=18)
    log(f"最终视频已保存: {final_path}（总耗时 {time.time()-t0:.1f}s）")
    return {
        "video": final_path,
        "crop_preview": preview_path,
        "crop_box": None,
        "chunk_ranges": ranges,
        "frame_count": n,
        "elapsed": time.time() - t0,
    }


def overlay_preview(work_path: str, masks_u8: np.ndarray, alpha: float = 0.45) -> str:
    """生成红色遮罩叠加预览视频。"""
    frames = read_frames(work_path)
    info = probe_video(work_path)
    out = frames.astype(np.float32)
    m = (masks_u8 > 127).astype(np.float32)[..., None]
    tint = np.array([255, 40, 40], dtype=np.float32).reshape(1, 1, 1, 3)
    out = out * (1 - m * alpha) + tint * (m * alpha)
    tag = uuid.uuid4().hex[:8]
    path = os.path.join(PREVIEWS_DIR, f"mask_overlay_{tag}.mp4")
    write_rgb_video(path, np.clip(out, 0, 255).astype(np.uint8), info.fps, crf=20)
    return path
