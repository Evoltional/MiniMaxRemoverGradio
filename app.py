# -*- coding: utf-8 -*-
"""
MiniMax-Remover 视频物体消除 · 图形界面

用法：
  "E:/Ordrnary/ComfyUI-aki-v3/python/python.exe" app.py
  打开 http://127.0.0.1:7860（需先启动 ComfyUI）
"""
from __future__ import annotations

import inspect
import os
import sys
import time
import traceback
import uuid
import warnings

import gradio as gr
import numpy as np

import core

MAX_PREVIEW_SIDE = 1280


def _install_windows_proactor_guard() -> None:
    """吞掉 Windows Proactor 事件循环在客户端强制断开时的 ConnectionResetError。

    浏览器刷新/关闭页面（或请求被取消）时，对端发 RST，asyncio 在
    _ProactorBasePipeTransport._call_connection_lost() 里执行
    sock.shutdown(SHUT_RDWR) 会抛 WinError 10054；该异常发生在 finally 中，
    未被捕获，最终由事件循环的异常处理器打印 "Exception in callback ..." 堆栈。
    这里给原方法套一层：发生 OSError 时补完原方法剩余的清收尾逻辑即可。
    """
    if sys.platform != "win32":
        return
    try:
        import asyncio.proactor_events as _pe
    except ImportError:
        return
    cls = _pe._ProactorBasePipeTransport
    orig = cls._call_connection_lost
    if getattr(orig, "_reset_guard", False):
        return

    def _call_connection_lost(self, exc):
        try:
            orig(self, exc)
        except OSError:
            # connection_lost(exc) 在 finally 前已经通知过协议层；
            # 这里只补齐原方法里 shutdown 之后没来得及执行的收尾动作。
            sock = getattr(self, "_sock", None)
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            self._sock = None
            server = getattr(self, "_server", None)
            if server is not None:
                server._detach(self)
                self._server = None
            self._called_connection_lost = True

    _call_connection_lost._reset_guard = True
    cls._call_connection_lost = _call_connection_lost


def empty_state() -> dict:
    return {
        "src_video": "",
        "work_video": "",
        "info": None,
        "frame_index": 0,
        "points": {},          # {frame_idx: {"positive": [[x,y]], "negative": [[x,y]]}}
        "history": [],         # [(frame_idx, "positive"/"negative")]
        "mask_u8": None,       # 原始 SAM2 遮罩 [N,H,W] uint8
        "binary": None,        # 羽化扩张后的二值遮罩
        "alpha": None,         # 羽化 alpha [N,H,W] float32
        "mask_video": "",
        "overlay_video": "",
        "crop_note": "",
        "last_output": "",
    }


def fmt_log(msg: str) -> str:
    return f"[{time.strftime('%H:%M:%S')}] {msg}"


def safe_video(path) -> str | None:
    """规范化 gr.Video 输出：空值/不存在的路径统一返回 None。

    注意：不能把空字符串 "" 返回给 gr.Video。Gradio 5.x 的 Video.postprocess("")
    会生成 FileData(path="")，随后在写入缓存时执行 os.path.abspath("")，
    结果变成当前工作目录（启动脚本 cd 到的项目目录），hash_file 打开目录时
    在 Windows 上抛出 PermissionError: [Errno 13]。返回 None 才会真正清空预览。
    """
    if path is None:
        return None
    p = str(path).strip()
    if not p or not os.path.isfile(p):
        return None
    return p


def status_text(state: dict) -> str:
    if not state["work_video"]:
        return "尚未上传视频"
    info = state["info"]
    n_pos = sum(len(v["positive"]) for v in state["points"].values())
    n_neg = sum(len(v["negative"]) for v in state["points"].values())
    m = "已生成" if state["mask_u8"] is not None else "未生成"
    return (
        f"处理视频：{info.label()}\n"
        f"当前帧：{state['frame_index']} / {max(0, info.frame_count - 1)} · "
        f"正面点 {n_pos} 个 / 负面点 {n_neg} 个 · 遮罩：{m}"
        + (f"\n{state['crop_note']}" if state["crop_note"] else "")
    )


def render_frame(state: dict, frame_index: int):
    """绘制当前帧与点标记。"""
    if not state["work_video"]:
        return None, "请先上传视频"
    info = state["info"]
    fi = int(max(0, min(frame_index, info.frame_count - 1)))
    state["frame_index"] = fi
    frame = core.get_frame(state["work_video"], fi)
    pts = state["points"].get(fi, {"positive": [], "negative": []})
    vis = core.draw_points(frame, pts["positive"], pts["negative"])
    return vis, status_text(state)


def handle_upload(file_path, max_long_side, max_frames, state):
    if not file_path:
        return state, None, "", gr.update(maximum=1, value=0), "请先上传视频", None, None, ""
    try:
        src_info = core.probe_video(file_path)
        work = core.prepare_working_video(file_path, int(max_long_side), int(max_frames))
        state = empty_state()
        state["src_video"] = file_path
        state["work_video"] = work.path
        state["info"] = work
        state["frame_index"] = 0
        vis, st = render_frame(state, 0)
        note = ""
        if (work.width, work.height) != (src_info.width, src_info.height) or work.frame_count != src_info.frame_count:
            note = f"（原片 {src_info.width}×{src_info.height} / {src_info.frame_count} 帧，已按上限预处理）"
        return (
            state, vis, st + note,
            gr.update(maximum=max(1, work.frame_count - 1), value=0),
            "", None, None, fmt_log(f"已载入视频：{work.label()} {note}"),
        )
    except Exception as e:
        return state, None, "视频读取失败：" + str(e), gr.update(maximum=1, value=0), "", None, None, fmt_log("❌ " + str(e))


def handle_select(evt: gr.SelectData, state: dict, frame_index: int, mode: str):
    """在帧上点击加点，坐标按显示缩放比映射回工作视频分辨率。"""
    if not state["work_video"]:
        return state, None, "请先上传视频"
    info = state["info"]
    fi = int(max(0, min(frame_index, info.frame_count - 1)))
    state["frame_index"] = fi
    x, y = evt.index[0], evt.index[1]
    # gr.Image 返回的坐标即 numpy 图像像素坐标；若前端做了显示缩放则按比例换算
    display = core.get_frame(state["work_video"], fi)
    dh, dw = display.shape[:2]
    x = float(x) * info.width / dw
    y = float(y) * info.height / dh
    x = max(0.0, min(info.width - 1.0, x))
    y = max(0.0, min(info.height - 1.0, y))
    kind = "positive" if "正面" in mode else "negative"
    entry = state["points"].setdefault(fi, {"positive": [], "negative": []})
    entry[kind].append([round(x, 1), round(y, 1)])
    state["history"].append((fi, kind))
    vis, st = render_frame(state, fi)
    return state, vis, st


def handle_undo(state: dict, frame_index: int):
    if not state["history"]:
        return state, *render_frame(state, frame_index)
    fi, kind = state["history"].pop()
    if fi in state["points"] and state["points"][fi][kind]:
        state["points"][fi][kind].pop()
    return state, *render_frame(state, frame_index)


def handle_clear_current(state: dict, frame_index: int):
    fi = int(frame_index)
    state["points"].pop(fi, None)
    state["history"] = [(f, k) for (f, k) in state["history"] if f != fi]
    return state, *render_frame(state, fi)


def handle_clear_all(state: dict, frame_index: int):
    state["points"] = {}
    state["history"] = []
    state["mask_u8"] = None
    state["binary"] = None
    state["alpha"] = None
    state["mask_video"] = ""
    state["overlay_video"] = ""
    state["crop_note"] = ""
    return state, *render_frame(state, frame_index), None, None, "已清空所有点与遮罩"


def recompute_expansion(state: dict, grow_px: int) -> str:
    if state["mask_u8"] is None:
        return status_text(state)
    binary, alpha = core.expand_mask(state["mask_u8"], int(grow_px))
    state["binary"], state["alpha"] = binary, alpha
    state["crop_note"] = core.summarize_mask_extent(alpha)
    return status_text(state)


def handle_generate_mask(state: dict, grow_px: int, progress=gr.Progress()):
    if not state["work_video"]:
        raise gr.Error("请先上传视频")
    if not any(v["positive"] for v in state["points"].values()):
        raise gr.Error("请至少点选一个正面点（要移除的物体）")
    progress(0, desc="加载 SAM2 并追踪…")
    t0 = time.time()
    try:
        masks, n = core.TRACKER.track(
            state["work_video"],
            state["points"],
            progress=lambda c, total: progress(min(0.95, c / max(1, total)), desc=f"SAM2 追踪 {c}/{total} 帧"),
        )
    except Exception as e:
        traceback.print_exc()
        raise gr.Error("遮罩生成失败：" + str(e))

    state["mask_u8"] = masks
    binary, alpha = core.expand_mask(masks, int(grow_px))
    state["binary"], state["alpha"] = binary, alpha
    tag = uuid.uuid4().hex[:8]
    mask_vid = os.path.join(core.MASKS_DIR, f"mask_{tag}.mp4")
    np.savez_compressed(os.path.join(core.MASKS_DIR, f"mask_{tag}.npz"), mask=masks)
    core.write_mask_video(mask_vid, binary, state["info"].fps)
    overlay_vid = core.overlay_preview(state["work_video"], binary)
    state["mask_video"] = mask_vid
    state["overlay_video"] = overlay_vid
    note = core.summarize_mask_extent(alpha)
    state["crop_note"] = note
    progress(1, desc="完成")
    log = fmt_log(f"✅ SAM2 双向追踪完成：{n} 帧，耗时 {time.time()-t0:.1f}s；遮罩视频：{mask_vid}")
    if note:
        log += "\n" + fmt_log(note)
    return state, safe_video(mask_vid), safe_video(overlay_vid), status_text(state), log


def handle_inpaint(
    state: dict,
    steps: int,
    iterations: int,
    seed: int,
    grow_px: int,
    chunk_frames: int,
    overlap: int,
    temporal_strength: float,
):
    if not state["work_video"]:
        raise gr.Error("请先上传视频")
    if state["binary"] is None:
        raise gr.Error("请先点击「生成遮罩」")

    binary, alpha = core.expand_mask(state["mask_u8"], int(grow_px))
    state["binary"], state["alpha"] = binary, alpha
    state["crop_note"] = core.summarize_mask_extent(alpha)
    logs = [fmt_log("准备重绘：统一稳定裁剪框 + 时间分块 + 镜头跟随时序稳定")]

    def log(msg):
        logs.append(fmt_log(msg))

    try:
        res = core.run_inpaint(
            state["work_video"], binary, alpha,
            steps=int(steps), iterations=int(iterations), seed=int(seed),
            chunk_frames=int(chunk_frames), overlap=int(overlap),
            temporal_strength=float(temporal_strength), log=log,
        )
    except Exception as e:
        traceback.print_exc()
        raise gr.Error("重绘失败：" + str(e) + "\n\n" + "\n".join(logs[-6:]))
    state["last_output"] = res["video"]
    return state, safe_video(res["video"]), safe_video(res["crop_preview"]), "\n".join(logs), status_text(state)


def check_comfy():
    ok = core.ComfyUIClient().check()
    if ok:
        return "🟢 ComfyUI 已连接 (127.0.0.1:8188) · SAM2 权重就绪" if os.path.exists(core.SAM2_CKPT) else "🟡 ComfyUI 已连接，但缺少 SAM2 权重"
    return "🔴 无法连接 ComfyUI，请先启动 ComfyUI (127.0.0.1:8188)"


CSS = """
.wrap { max-width: 1600px; margin: auto; }
.step-md { font-size: 1.05em; font-weight: 600; padding: 6px 12px; background: #ffffff !important; border-radius: 8px; border: 1px solid #e9d5ff; }
.step-md, .step-md * { color: #7c3aed !important; }
.step-md h1, .step-md h2, .step-md h3, .step-md p { margin: 0 !important; }
.status-bar { padding: 8px 12px; border-radius: 8px; background: #ffffff; font-weight: 600; }
.logbox textarea { font-family: Consolas, monospace; font-size: 12px; }
"""


# Gradio 5.x 通过 Blocks 构造函数传 css/theme；Gradio 6.x 移到了 launch()
_STYLE_ON_LAUNCH = all(k in inspect.signature(gr.Blocks.launch).parameters for k in ("css", "theme"))


def build_ui():
    blocks_kwargs = {"title": "MiniMax-Remover 视频物体消除"}
    if not _STYLE_ON_LAUNCH:
        blocks_kwargs.update({"css": CSS, "theme": gr.themes.Soft()})
    # Gradio 5.50 起对 Blocks(css/theme=) 报 DeprecationWarning，但该版本的
    # Blocks.launch() 还不接收这两个参数（6.0 才迁移），因此这里只屏蔽这两条提示。
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The '(theme|css)' parameter in the Blocks constructor.*",
            category=DeprecationWarning,
        )
        block = gr.Blocks(**blocks_kwargs)
    with block as demo:
        gr.Markdown(
            "# 🎬 MiniMax-Remover 视频物体消除\n"
            "上传视频 → 任意帧点选 **绿色=要移除** / **红色=要保留** → 设置扩张像素 → **生成遮罩**（SAM2 双向追踪）→ "
            "**开始重绘**（自动按遮罩大小确定方形裁剪区域，处理后羽化贴回并合成）→ 输出保存到项目 `outputs` 目录。"
        )
        status = gr.Markdown(check_comfy(), elem_classes=["status-bar"])
        demo.load(check_comfy, outputs=[status])

        state = gr.State(empty_state())
        with gr.Row(elem_classes=["wrap"]):
            # 左列：控制
            with gr.Column(scale=4):
                gr.Markdown("### 1. 上传视频", elem_classes=["step-md"])
                video_upload = gr.Video(label="上传视频片段", sources=["upload"], interactive=True)
                with gr.Accordion("预处理上限（长视频/大分辨率可开启）", open=False):
                    max_long_side = gr.Slider(0, 1920, value=0, step=64, label="处理最长边（0=原分辨率）")
                    max_frames = gr.Slider(0, 300, value=0, step=1, label="最大帧数（0=不限）")
                video_info = gr.Textbox(label="视频信息", lines=2, interactive=False)

                gr.Markdown("### 2. 选择帧并点选正/负点", elem_classes=["step-md"])
                frame_slider = gr.Slider(0, 1, value=0, step=1, label="帧序号")
                with gr.Row():
                    prev_btn = gr.Button("◀ 上一帧", size="sm")
                    next_btn = gr.Button("下一帧 ▶", size="sm")
                mode = gr.Radio(["正面点（要移除）", "负面点（保留）"], value="正面点（要移除）", label="点选模式")
                with gr.Row():
                    undo_btn = gr.Button("撤销上一个点", size="sm")
                    clear_cur_btn = gr.Button("清空当前帧点", size="sm")
                    clear_all_btn = gr.Button("清空全部", size="sm")
                point_info = gr.Textbox(label="点选状态", lines=3, interactive=False)

                gr.Markdown("### 3. 扩张遮罩（扩增遮罩防边缘遗漏）", elem_classes=["step-md"])
                grow_px = gr.Slider(0, 80, value=12, step=1, label="遮罩扩张 (px)")
                gen_mask_btn = gr.Button("🔍 生成遮罩（SAM2 前向+后向追踪）", variant="primary", size="lg")

                gr.Markdown("### 4. 裁剪区域重绘（全片统一稳定裁剪框 + 镜头跟随稳定）", elem_classes=["step-md"])
                steps = gr.Slider(6, 30, value=12, step=1, label="推理步数 steps（官方默认 12）")
                iterations = gr.Slider(0, 10, value=3, step=1, label="BMO 内部膨胀 iterations")
                seed = gr.Number(value=42, precision=0, label="随机种子")
                with gr.Accordion("显存保护：时间分块（长视频必开）", open=True):
                    chunk_frames = gr.Slider(5, 25, value=17, step=4, label="每块帧数（须为 4k+1：5/9/13/17/21/25，默认 17）")
                    overlap = gr.Slider(0, 8, value=4, step=1, label="相邻块重叠帧数（默认 4，斜坡权重交叉淡化）")
                    temporal_strength = gr.Slider(0, 1, value=0.8, step=0.05, label="镜头跟随时序稳定强度（0=关闭，越大越稳定；镜头切换自动跳过）")
                inpaint_btn = gr.Button("🚀 开始重绘（裁剪 → 消除 → 贴回合成）", variant="primary", size="lg")

            # 右列：预览与输出
            with gr.Column(scale=6):
                frame_img = gr.Image(label="帧预览（点击添加点；绿=要移除，红=要保留）", type="numpy", interactive=True)
                with gr.Row():
                    mask_overlay = gr.Video(label="遮罩叠加预览（红色=要移除）", interactive=False)
                    mask_video = gr.Video(label="遮罩视频（白色=要移除）", interactive=False)
                result_video = gr.Video(label="✅ 消除结果（已贴回合成，保存在项目 outputs 目录）", interactive=False)
                crop_preview = gr.Video(label="裁剪区域重绘结果（调试对比）", interactive=False)
                with gr.Row():
                    open_dir_btn = gr.Button("📂 打开输出文件夹", size="sm")
                    out_path = gr.Textbox(label="输出路径", value=core.OUTPUTS_DIR, interactive=False)
                open_dir_btn.click(lambda: os.startfile(core.OUTPUTS_DIR))
                logbox = gr.Textbox(label="运行日志", lines=8, interactive=False, elem_classes=["logbox"])

        # 事件绑定
        video_upload.change(
            handle_upload,
            inputs=[video_upload, max_long_side, max_frames, state],
            outputs=[state, frame_img, video_info, frame_slider, point_info, mask_overlay, mask_video, logbox],
        )
        frame_slider.change(render_frame, inputs=[state, frame_slider], outputs=[frame_img, point_info])
        prev_btn.click(
            lambda s, f: gr.update(value=max(0, int(f) - 1)),
            inputs=[state, frame_slider], outputs=[frame_slider],
        )
        next_btn.click(
            lambda s, f: gr.update(value=min(int(s["info"].frame_count) - 1, int(f) + 1)) if s["info"] else 0,
            inputs=[state, frame_slider], outputs=[frame_slider],
        )
        frame_img.select(
            handle_select,
            inputs=[state, frame_slider, mode],
            outputs=[state, frame_img, point_info],
        )
        undo_btn.click(handle_undo, inputs=[state, frame_slider], outputs=[state, frame_img, point_info])
        clear_cur_btn.click(handle_clear_current, inputs=[state, frame_slider], outputs=[state, frame_img, point_info])
        clear_all_btn.click(
            handle_clear_all, inputs=[state, frame_slider],
            outputs=[state, frame_img, point_info, mask_overlay, mask_video, logbox],
        )
        grow_px.change(recompute_expansion, inputs=[state, grow_px], outputs=[point_info])

        gen_mask_btn.click(
            handle_generate_mask,
            inputs=[state, grow_px],
            outputs=[state, mask_video, mask_overlay, point_info, logbox],
        )
        inpaint_btn.click(
            handle_inpaint,
            inputs=[state, steps, iterations, seed, grow_px, chunk_frames, overlap, temporal_strength],
            outputs=[state, result_video, crop_preview, logbox, point_info],
        )
    return demo


if __name__ == "__main__":
    _install_windows_proactor_guard()
    app = build_ui()
    launch_kwargs = dict(server_name="127.0.0.1", server_port=7860, inbrowser=True, show_error=True)
    if _STYLE_ON_LAUNCH:
        launch_kwargs.update({"css": CSS, "theme": gr.themes.Soft()})
    app.launch(**launch_kwargs)
