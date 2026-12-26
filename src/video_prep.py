# -*- coding: utf-8 -*-
"""
video_prep.py
=============
视频预处理 / 成品还原 / 遮罩统计，全部基于 ffmpeg + ffprobe + cv2。

为什么必须预处理：
  `minimax repaint.json` 用 ComfyMathExpression 把视频时长换算成 24fps 下的
  `max(5, round(a*24)) + (5 - (... % 17)) % 17` 帧（17k+5 网格），并以 24fps 输出；
  H3 的音频 VAE 也要求音轨覆盖同样的时长。因此提交给 ComfyUI 的视频统一为：
    - 24fps（或 max_frames 限制下的等效帧率）
    - 帧数向上对齐到 17k+5，末尾用克隆帧补齐，音轨同步补静音
    - 最长边 <= max_side 且宽高为 32 的倍数
    - 一定带音轨（无音轨则补静音，避免 VAEEncodeAudio 报错）
  点选帧号、SAM2 遮罩、H3 重绘都基于同一份预处理视频，尺寸/帧数严格一致。
  成品再由 MVEx_SubjectUncrop 贴回全帧后，裁掉补齐帧并恢复原帧率/可选放大回原分辨率。
"""
import json
import os
import shutil
import subprocess

import cv2
import numpy as np

from src.workflow_adapter import align_frames, choose_resolution

H3_FPS = 24.0


def derive_ffprobe(ffmpeg):
    """从 ffmpeg 路径推导 ffprobe 路径。"""
    ffmpeg = (ffmpeg or "").strip() or "ffmpeg"
    if os.path.basename(ffmpeg).lower().startswith("ffmpeg"):
        cand = os.path.join(os.path.dirname(ffmpeg),
                            "ffprobe" + os.path.splitext(ffmpeg)[1])
        if os.path.isfile(cand):
            return cand
    return shutil.which("ffprobe") or "ffprobe"


def _run(cmd, timeout=3600):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg/ffprobe 执行失败 (code {p.returncode}): "
                           + (p.stderr or p.stdout or "")[-1200:])
    return p.stdout


def read_video_meta(video_path, ffprobe="ffprobe"):
    """返回 dict: frames, fps, width, height, has_audio, duration。"""
    out = _run([ffprobe, "-v", "error", "-count_frames", "-show_streams",
                "-show_format", "-of", "json", video_path])
    data = json.loads(out or "{}")
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v is None:
        raise RuntimeError(f"未找到视频流: {video_path}")

    def _fps(r):
        try:
            num, den = r.split("/")
            f = float(num) / float(den)
            return f if f > 0 else 24.0
        except Exception:
            try:
                return float(r) or 24.0
            except Exception:
                return 24.0

    fps = _fps(v.get("avg_frame_rate") or v.get("r_frame_rate") or "24/1")
    frames = (int(v.get("nb_read_frames") or 0)
              or int(v.get("nb_frames") or 0))
    if frames <= 0:
        cap = cv2.VideoCapture(video_path)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if frames <= 0:
            frames = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                frames += 1
            cap.release()
    dur = float(data.get("format", {}).get("duration") or (frames / fps if fps else 0))
    return {
        "frames": int(frames),
        "fps": float(fps),
        "width": int(v.get("width") or 0),
        "height": int(v.get("height") or 0),
        "has_audio": a is not None,
        "duration": dur,
    }


def extract_frame(video_path, frame_idx):
    """读取指定帧，返回 RGB numpy 数组 HxWx3；失败返回 None。"""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def prepare_video(src, dst, ffmpeg="ffmpeg", ffprobe="ffprobe",
                  max_side=768, max_frames=0, target_fps=H3_FPS):
    """把原视频归一为 H3 可安全处理的预处理视频。

    返回 dict:
      orig: 原视频 meta
      prep: 预处理视频 meta
      width, height, num_frames, pad_frames, target_fps
    """
    orig = read_video_meta(src, ffprobe)
    if orig["frames"] < 1 or orig["width"] < 1 or orig["height"] < 1:
        raise RuntimeError(f"无法读取有效视频帧: {src}")
    w, h = choose_resolution(orig["width"], orig["height"], max_side, 32)
    fps = float(target_fps or H3_FPS)
    if max_frames and orig["frames"] > int(max_frames):
        # 均匀降帧，使输出帧数接近 max_frames
        fps = fps * float(max_frames) / float(orig["frames"])
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    stage = dst + ".stage.mp4"

    vf = []
    if abs(orig["fps"] - fps) > 1e-3:
        vf.append(f"fps={fps:.6f}")
    if (w, h) != (orig["width"], orig["height"]):
        vf.append(f"scale={w}:{h}:flags=lanczos")
    vf.append("format=yuv420p")

    cmd = [ffmpeg, "-y", "-i", src]
    if not orig["has_audio"]:
        # anullsrc 是无限流，必须 -shortest，否则编码永不结束
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
    cmd += ["-vf", ",".join(vf), "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", stage]
    _run(cmd)

    stage_meta = read_video_meta(stage, ffprobe)
    n = stage_meta["frames"]
    aligned = align_frames(n, base=5, step=17)
    pad = aligned - n
    if pad > 0:
        dur = aligned / H3_FPS
        cmd2 = [ffmpeg, "-y", "-i", stage,
                "-vf", f"tpad=stop_mode=clone:stop={pad}",
                "-af", "apad",
                "-t", f"{dur:.6f}",
                "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", dst]
        _run(cmd2)
        try:
            os.remove(stage)
        except OSError:
            pass
    else:
        shutil.move(stage, dst)

    prep = read_video_meta(dst, ffprobe)
    return {
        "orig": orig,
        "prep": prep,
        "width": prep["width"],
        "height": prep["height"],
        "num_frames": prep["frames"],
        "pad_frames": pad,
        "target_fps": H3_FPS,
    }


def finalize_video(comfy_output, orig_video, dst, ffmpeg="ffmpeg", ffprobe="ffprobe",
                   orig_frames=None, orig_fps=None, orig_w=None, orig_h=None,
                   upscale_to_orig=False, keep_orig_audio=False):
    """把 ComfyUI 输出（已贴回全帧、24fps、17k+5 帧）还原为成品：
      - 裁掉预处理补齐的尾帧
      - 恢复原视频帧率与时长
      - 可选放大回原分辨率（lanczos）
      - 可选保留原视频音轨（默认使用 H3 解码出的音轨）
    """
    out_meta = read_video_meta(comfy_output, ffprobe)
    src_meta = read_video_meta(orig_video, ffprobe) if orig_video and os.path.isfile(orig_video) else {}
    frames = int(orig_frames or src_meta.get("frames") or out_meta["frames"])
    fps = float(orig_fps or src_meta.get("fps") or out_meta["fps"] or 24.0)
    tw = int(orig_w or src_meta.get("width") or 0)
    th = int(orig_h or src_meta.get("height") or 0)
    frames = max(1, min(frames, out_meta["frames"]))

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    vf = []
    if upscale_to_orig and tw > 0 and th > 0 and (tw, th) != (out_meta["width"], out_meta["height"]):
        vf.append(f"scale={tw}:{th}:flags=lanczos")
    # 用 setpts 重放时间戳，将 24fps 拉回原帧率；passthrough 保证不重复/丢帧
    if abs(fps - H3_FPS) > 1e-3:
        vf.append(f"setpts=PTS*({H3_FPS / fps:.6f})")
    cmd = [ffmpeg, "-y", "-i", comfy_output]
    if keep_orig_audio and orig_video and os.path.isfile(orig_video) and src_meta.get("has_audio"):
        cmd += ["-i", orig_video, "-map", "0:v:0", "-map", "1:a:0"]
    cmd += ["-frames:v", str(frames)]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-fps_mode", "passthrough",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p"]
    if keep_orig_audio and orig_video and os.path.isfile(orig_video) and src_meta.get("has_audio"):
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", dst]
    _run(cmd)
    return read_video_meta(dst, ffprobe)


def mask_stats(mask_path, max_frames=400):
    """统计遮罩视频的白色覆盖率与并集包围盒，用于日志展示裁剪/省显存收益。"""
    cap = cv2.VideoCapture(mask_path)
    total = 0
    white = 0
    x0, y0, x1, y1 = 10 ** 9, 10 ** 9, -1, -1
    n = 0
    while n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        gray = frame[..., 0] if frame.ndim == 3 else frame
        m = gray > 127
        h, w = m.shape
        total += h * w
        white += int(m.sum())
        ys, xs = np.nonzero(m)
        if len(xs):
            x0, y0 = min(x0, int(xs.min())), min(y0, int(ys.min()))
            x1, y1 = max(x1, int(xs.max())), max(y1, int(ys.max()))
        n += 1
    cap.release()
    if total <= 0 or x1 < 0:
        return {"frames": n, "coverage": 0.0, "bbox": None, "area_ratio": 0.0}
    bbox = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    return {
        "frames": n,
        "coverage": white / float(total),
        "bbox": bbox,
        "area_ratio": (bbox[2] * bbox[3]) / float(w * h),
    }
