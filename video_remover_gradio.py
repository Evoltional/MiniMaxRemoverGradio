# -*- coding: utf-8 -*-
"""
video_remover_gradio.py
=======================
MiniMax H3 局部重绘 / 物体移除 Gradio 控制台（两段式：先遮罩预览，再自行选择重绘）。

流程：
  上传视频 -> 选一帧 -> 点选 绿色(重绘/移除) + 红色(保留)
  -> 点「开始处理遮罩」：仅运行 SAM2 双向跟踪，生成遮罩视频并预览
  -> 从「已生成遮罩」中自行选择需要的遮罩，填写提示词
  -> 点「加入重绘队列」：仅裁剪遮罩区域采样并羽化贴回原帧，后台串行执行

运行：
  "E:\\Ordrnary\\ComfyUI-aki-v3\\python\\python.exe" src\\video_remover_gradio.py
  打开 http://127.0.0.1:7860
"""
import json
import os
import shutil
import sys
import uuid
from functools import partial

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

GRADIO_MAJOR = int((getattr(gr, "__version__", "5") or "5").split(".")[0])
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import src.video_prep as vp
import src.video_remover_api as vra
from src.queue_manager import (
    STATUS_COMPLETED, STATUS_QUEUED, STATUS_RUNNING, QueueManager,
)

CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "settings.json")
WORK_DIR = os.path.join(PROJECT_ROOT, "workspace")
COMFY_ROOT = ""
OUTPUT_DIR = ""
FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
COMFY_API = "http://127.0.0.1:8188"
OUT_DIR = ""
OUT_NAME = "result"
client = None
_qm = None

# 内部固定预处理参数（不在界面暴露）：不缩小分辨率，仅吸附到 32 的倍数
# 1280x720 -> 1280x704；显存由 MVEx_SubjectCrop 的 0.35MP 裁剪上限控制
FIX_MAX_SIDE = 0
FIX_MAX_FRAMES = 0

POS_COLOR = (46, 160, 67)
NEG_COLOR = (220, 54, 54)

DEFAULT_PROMPT = (
    "Seamlessly remove the masked area, matching the surrounding texture, "
    "lighting, color and style; keep everything outside the mask unchanged."
)


# ----------------------------------------------------------------------------
# 路径 / 设置
# ----------------------------------------------------------------------------
def auto_detect_paths():
    comfy_root = r"E:\Ordrnary\ComfyUI-aki-v3\ComfyUI"
    if not os.path.isdir(comfy_root):
        comfy_root = ""
        cur = PROJECT_ROOT
        for _ in range(6):
            if os.path.isdir(os.path.join(cur, "comfy")) or os.path.isfile(os.path.join(cur, "main.py")):
                comfy_root = cur
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    ffmpeg = r"D:\ApplicationWithVideo\Tool\VideoEdit\FFmpeg\bin\ffmpeg.EXE"
    if not os.path.isfile(ffmpeg):
        ffmpeg = shutil.which("ffmpeg") or ""
    return comfy_root, ffmpeg, sys.executable or "", "http://127.0.0.1:8188"


def load_settings():
    try:
        if os.path.isfile(CONFIG_PATH):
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
        return True
    except Exception:
        return False


def apply_paths(comfy_root, ffmpeg, api, out_dir, out_name):
    global COMFY_ROOT, OUTPUT_DIR, WORK_DIR, FFMPEG, FFPROBE, COMFY_API, client, OUT_DIR, OUT_NAME
    COMFY_ROOT = (comfy_root or "").strip() or r"E:\Ordrnary\ComfyUI-aki-v3\ComfyUI"
    OUTPUT_DIR = os.path.join(COMFY_ROOT, "output")
    WORK_DIR = os.path.join(PROJECT_ROOT, "workspace")
    for sub in ("prep", "masks", "downloads"):
        os.makedirs(os.path.join(WORK_DIR, sub), exist_ok=True)
    FFMPEG = (ffmpeg or "").strip() or "ffmpeg"
    FFPROBE = vp.derive_ffprobe(FFMPEG)
    COMFY_API = (api or "").strip() or "http://127.0.0.1:8188"
    client = vra.ComfyUIClient(COMFY_API)
    OUT_DIR = (out_dir or "").strip() or os.path.join(WORK_DIR, "outputs")
    os.makedirs(OUT_DIR, exist_ok=True)
    OUT_NAME = (out_name or "").strip() or "result"


def get_qm():
    global _qm
    if _qm is None:
        _qm = QueueManager(WORK_DIR)
    return _qm


_d_root, _d_ff, _d_py, _d_api = auto_detect_paths()
_ini = load_settings()
apply_paths(_ini.get("comfy_root", _d_root), _ini.get("ffmpeg", _d_ff),
            _ini.get("api", _d_api), _ini.get("out_dir", ""), _ini.get("out_name", "result"))


# ----------------------------------------------------------------------------
# 帧绘制 / 点选
# ----------------------------------------------------------------------------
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
# 回调
# ----------------------------------------------------------------------------
def check_comfyui():
    try:
        vra.ComfyUIClient(COMFY_API).system_stats()
        return f"ComfyUI 已连接 ({COMFY_API})"
    except Exception:
        return f"无法连接 ComfyUI，请先启动 ComfyUI ({COMFY_API})"


def on_load_paths():
    cr, ff, py, api = auto_detect_paths()
    return cr, ff, py, api, OUT_DIR, OUT_NAME


def on_load_all():
    cfg = load_settings()
    cr, ff, py, api = auto_detect_paths()
    comfy_root = cfg.get("comfy_root") or cr
    ffmpeg = cfg.get("ffmpeg") or ff
    python = cfg.get("python") or py
    api_url = cfg.get("api") or api
    out_dir = cfg.get("out_dir") or ""
    out_name = cfg.get("out_name") or "result"
    apply_paths(comfy_root, ffmpeg, api_url, out_dir, out_name)
    get_qm()
    return (comfy_root, ffmpeg, python, api_url, out_dir, out_name,
            cfg.get("prompt_text", DEFAULT_PROMPT))


def on_auto_save(comfy_root, ffmpeg, python, api, out_dir, out_name, prompt_text):
    save_settings({
        "comfy_root": comfy_root, "ffmpeg": ffmpeg, "python": python, "api": api,
        "out_dir": out_dir, "out_name": out_name, "prompt_text": prompt_text,
    })
    return "参数已自动保存到 settings.json"


def on_video_upload(video_path, comfy_root, ffmpeg, api, out_dir, out_name):
    """上传后归档原片并做内部预处理；选帧与 SAM2 点选都基于同一份预处理视频。"""
    apply_paths(comfy_root, ffmpeg, api, out_dir, out_name)
    get_qm()
    if not video_path:
        return None, None, "请先上传视频", gr.update(maximum=0, value=0), None, None, None, None
    try:
        uid = uuid.uuid4().hex[:10]
        ext = os.path.splitext(video_path)[1] or ".mp4"
        orig_saved = os.path.join(WORK_DIR, "prep", f"orig_{uid}{ext}")
        shutil.copy2(video_path, orig_saved)
        prep_path = os.path.join(WORK_DIR, "prep", f"prep_{uid}.mp4")
        info = vp.prepare_video(orig_saved, prep_path, FFMPEG, FFPROBE,
                                max_side=FIX_MAX_SIDE, max_frames=FIX_MAX_FRAMES)
        frame0 = vp.extract_frame(prep_path, 0)
        o = info["orig"]
        txt = (f"原片 {o['width']}×{o['height']} · {o['frames']} 帧 · "
               f"{o['fps']:.2f}fps · {'有' if o['has_audio'] else '无'}音轨")
        return (frame0, prep_path, txt,
                gr.update(maximum=max(0, info["prep"]["frames"] - 1), value=0),
                frame0, info, o, orig_saved)
    except Exception as e:
        return None, None, f"预处理失败: {e}", gr.update(maximum=0, value=0), None, None, None, None


def on_frame_select(prep_path, frame_idx):
    if not prep_path:
        return None, [], [], None
    frame = vp.extract_frame(prep_path, frame_idx)
    return frame, [], [], frame


def on_point_click(evt: gr.SelectData, clean_frame, mode, pos_points, neg_points):
    if clean_frame is None:
        return clean_frame, pos_points, neg_points
    x, y = evt.index
    if mode == "正面点（要移除/重绘）":
        pos_points = pos_points + [[int(x), int(y)]]
    else:
        neg_points = neg_points + [[int(x), int(y)]]
    return draw_points(clean_frame, pos_points, neg_points), pos_points, neg_points


def on_clear_points(clean_frame):
    return (clean_frame, [], []) if clean_frame is not None else (None, [], [])


def on_undo_point(clean_frame, mode, pos_points, neg_points):
    if clean_frame is None:
        return clean_frame, pos_points, neg_points
    if mode == "正面点（要移除/重绘）" and pos_points:
        pos_points = pos_points[:-1]
    elif neg_points:
        neg_points = neg_points[:-1]
    return draw_points(clean_frame, pos_points, neg_points), pos_points, neg_points


def _task_rows():
    rows = []
    for t in get_qm().list_tasks():
        rows.append([
            t["id"], t["type_label"], t["status_label"], t["phase"],
            t["progress"], t["elapsed"], os.path.basename(t.get("output_path") or ""),
        ])
    return rows


def _selected_log(selected_id):
    qm = get_qm()
    return qm.get_log_text(selected_id.strip()) if selected_id and selected_id.strip() else qm.get_log_text()


def _base_params(prep_path, orig_path, prep_info, orig_info,
                 comfy_root, ffmpeg, out_dir, out_name, api):
    apply_paths(comfy_root, ffmpeg, api, out_dir, out_name)
    p = prep_info["prep"]
    o = orig_info or prep_info["orig"]
    return {
        "video_path": orig_path,
        "stable_path": prep_path,
        "width": int(p["width"]),
        "height": int(p["height"]),
        "num_frames": int(p["frames"]),
        "fps": 24.0,
        "orig_frames": int(o["frames"]),
        "orig_fps": float(o["fps"]),
        "orig_w": int(o["width"]),
        "orig_h": int(o["height"]),
        "pad_frames": int(prep_info.get("pad_frames", 0)),
        "comfy_root": COMFY_ROOT,
        "ffmpeg": FFMPEG,
        "ffprobe": FFPROBE,
        "api": COMFY_API,
        "out_dir": OUT_DIR,
        "out_name": OUT_NAME,
    }


def on_start_mask(prep_path, orig_path, frame_idx, pos_points, neg_points, mask_grow,
                  prep_info, orig_info, comfy_root, ffmpeg, out_dir, out_name, api):
    """仅处理遮罩：SAM2 双向跟踪，生成遮罩视频供预览与选择。"""
    if not prep_path or not os.path.isfile(prep_path):
        return "请先上传视频", _task_rows(), _selected_log("")
    if not pos_points:
        return "请先点选至少一个正面点（要移除/重绘）", _task_rows(), _selected_log("")
    if not prep_info:
        return "缺少视频信息，请重新上传", _task_rows(), _selected_log("")
    params = _base_params(prep_path, orig_path, prep_info, orig_info,
                          comfy_root, ffmpeg, out_dir, out_name, api)
    params.update({
        "frame_index": int(frame_idx),
        "pos_points": pos_points,
        "neg_points": neg_points,
        "mask_grow": max(0, int(mask_grow or 0)),
    })
    tid = get_qm().submit_mask(params)
    return f"遮罩任务 {tid} 已加入队列，完成后可在下方预览并自行选择", _task_rows(), get_qm().get_log_text(tid)


def on_add_repaint(prep_path, orig_path, mask_choice, prompt_text,
                   prep_info, orig_info, comfy_root, ffmpeg, out_dir, out_name, api):
    """使用已选择的遮罩加入重绘队列，不重复生成遮罩。"""
    if not prep_path or not os.path.isfile(prep_path):
        return "请先上传视频", _task_rows(), _selected_log("")
    if not mask_choice or not os.path.isfile(mask_choice):
        return "请先点「开始处理遮罩」并从下拉框中选择一个遮罩", _task_rows(), _selected_log("")
    if not prep_info:
        return "缺少视频信息，请重新上传", _task_rows(), _selected_log("")
    params = _base_params(prep_path, orig_path, prep_info, orig_info,
                          comfy_root, ffmpeg, out_dir, out_name, api)
    params.update({
        "mask_abspath": mask_choice,
        "prompt_text": prompt_text or "",
    })
    tid = get_qm().submit_repaint(params)
    return f"重绘任务 {tid} 已加入队列（仅处理所选遮罩区域）", _task_rows(), get_qm().get_log_text(tid)


_last_mask_sig = None
_last_output_seen = None


def _refresh_queue(selected_id, mask_choice):
    """定时刷新队列、日志、遮罩下拉框与预览、成品预览。"""
    global _last_mask_sig, _last_output_seen
    qm = get_qm()
    rows = _task_rows()
    log = _selected_log(selected_id)
    tasks = qm.list_tasks()
    running = [t for t in tasks if t["status"] == STATUS_RUNNING]
    queued = [t for t in tasks if t["status"] == STATUS_QUEUED]
    done = [t for t in tasks if t["status"] == STATUS_COMPLETED]
    step = (f"处理中（{running[0]['type_label']}）：{running[0]['phase']} ({running[0]['progress']}%)"
            if running else f"队列空闲（排队 {len(queued)} / 已完成 {len(done)}）")
    progress = running[0]["progress"] if running else (100 if done else 0)

    # 遮罩历史（用于「自行选择」）
    history = qm.mask_history()
    sig = tuple((m["id"], m["mask_abspath"]) for m in history)
    choices = [(m["label"], m["mask_abspath"]) for m in history]
    if sig != _last_mask_sig:
        _last_mask_sig = sig
        keep = mask_choice if mask_choice in [c[1] for c in choices] else (choices[0][1] if choices else None)
        choice_update = gr.update(choices=choices, value=keep)
        active_mask = keep
    else:
        choice_update = gr.update()
        active_mask = mask_choice or (choices[0][1] if choices else None)

    if active_mask and os.path.isfile(active_mask):
        mask_upd = gr.update(value=active_mask)
    else:
        mask_upd = gr.update()

    # 成品预览：只取重绘任务的输出
    out_val = gr.update()
    repaint_done = [t for t in done if t.get("task_type") == "repaint" and t.get("output_path")]
    if repaint_done:
        new_out = repaint_done[0]["output_path"]
        if new_out != _last_output_seen and os.path.isfile(new_out):
            _last_output_seen = new_out
            out_val = gr.update(value=new_out)

    mask_status = (f"已生成 {len(history)} 个遮罩，可在下方「已生成遮罩」中自行选择"
                   if history else "尚未生成遮罩：点选正负面点后点「开始处理遮罩」")
    return rows, log, step, progress, out_val, mask_upd, choice_update, mask_status


def on_select_mask(mask_path):
    return gr.update(value=mask_path) if mask_path and os.path.isfile(mask_path) else gr.update(value=None)


def on_queue_action(action, selected_id, mask_choice):
    qm = get_qm()
    tid = (selected_id or "").strip()
    msg = ""
    if action == "cancel":
        msg, _ = qm.cancel(tid) if tid else ("请先选择任务 ID", False)
    elif action == "retry":
        msg, _ = qm.retry(tid) if tid else ("请先选择任务 ID", False)
    elif action == "remove":
        msg, _ = qm.remove(tid) if tid else ("请先选择任务 ID", False)
    elif action == "clear":
        msg = f"已清空 {qm.clear_finished()} 条已结束记录"
    rows, log, step, progress, out_val, mask_upd, choice_update, mask_status = _refresh_queue("", mask_choice)
    return msg, rows, log, step, progress, out_val, mask_upd, choice_update, mask_status


def on_select_task(evt: gr.SelectData):
    try:
        return str(_task_rows()[evt.index[0]][0])
    except Exception:
        return ""


# ----------------------------------------------------------------------------
# 界面
# ----------------------------------------------------------------------------
def build_ui():
    blocks_kw = {"title": "MiniMax H3 局部重绘控制台"}
    if GRADIO_MAJOR < 6:
        blocks_kw["theme"] = gr.themes.Soft()
    with gr.Blocks(**blocks_kw) as demo:
        gr.Markdown(
            "# MiniMax H3 局部重绘 / 物体移除\n"
            "上传视频 → 选帧点选 **绿色=移除/重绘**、**红色=保留** → "
            "**开始处理遮罩**（仅生成遮罩并预览）→ 从已生成遮罩中**自行选择**，填写提示词 → "
            "加入重绘队列（仅裁剪遮罩区域采样并贴回原帧）。"
        )
        status = gr.Markdown()

        with gr.Accordion("⚙️ 路径与输出设置", open=False):
            gr.Markdown("修改任意参数会自动保存到 settings.json；输出文件名会自动追加 01/02/03… 防止覆盖。")
            with gr.Row():
                comfy_root_box = gr.Textbox(label="ComfyUI 根目录")
                ffmpeg_box = gr.Textbox(label="ffmpeg 路径")
            with gr.Row():
                python_box = gr.Textbox(label="Python 解释器")
                api_box = gr.Textbox(label="ComfyUI 地址")
            with gr.Row():
                out_dir_box = gr.Textbox(label="最终视频输出目录")
                out_name_box = gr.Textbox(label="输出文件名")
            with gr.Row():
                btn_detect = gr.Button("自动检测并填入路径")
            path_status = gr.Markdown("")

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                video_in = gr.Video(label="1. 上传视频", sources=["upload"])
                frame_slider = gr.Slider(0, 1, value=0, step=1, label="2. 选择帧")
                video_info = gr.Markdown("")
                mode = gr.Radio(["正面点（要移除/重绘）", "负面点（保留）"],
                                value="正面点（要移除/重绘）", label="点选模式")
                with gr.Row():
                    btn_clear = gr.Button("清空点")
                    btn_undo = gr.Button("撤销上一个点")
                with gr.Row():
                    mask_grow = gr.Number(
                        label="遮罩扩散（像素，向外扩张覆盖边缘）",
                        value=16, precision=0, minimum=0, maximum=128, step=4, scale=1)
                    btn_mask = gr.Button("开始处理遮罩（仅遮罩 + 预览）",
                                         variant="primary", size="lg", scale=2)
                mask_status = gr.Markdown("尚未生成遮罩：点选正负面点后点「开始处理遮罩」")

            with gr.Column(scale=2, min_width=440):
                frame_view = gr.Image(label="3. 在该帧上点选（绿色=移除 / 红色=保留）",
                                      type="numpy", interactive=True,
                                      image_mode="RGB", height=460)
                mask_preview = gr.Video(label="遮罩预览（白色=重绘区域）", interactive=False)

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                mask_choice = gr.Dropdown(label="4. 已生成遮罩（自行选择）",
                                          choices=[], value=None, interactive=True)
                prompt_text = gr.Textbox(
                    label="5. 遮罩区域重绘提示词（输入英文描述效果通常更稳定）",
                    lines=4, value=DEFAULT_PROMPT)
                btn_add = gr.Button("➕ 加入重绘队列", variant="primary", size="lg")
                queue_msg = gr.Markdown("")
            with gr.Column(scale=2, min_width=360):
                latest_output = gr.Video(label="最新成品", interactive=False)

        with gr.Row():
            with gr.Column(scale=3, min_width=500):
                df_kw = {"headers": ["ID", "类型", "状态", "阶段", "进度%", "耗时s", "输出文件"],
                         "label": "任务队列（点击行选中任务）", "interactive": False}
                if GRADIO_MAJOR < 6:
                    df_kw["wrap"] = True
                queue_df = gr.Dataframe(**df_kw)
                with gr.Row():
                    selected_id = gr.Textbox(label="选中任务 ID", placeholder="点击上方表格行自动填入")
                    btn_cancel = gr.Button("取消")
                    btn_retry = gr.Button("重试")
                    btn_remove = gr.Button("删除")
                    btn_clear_finished = gr.Button("清空已结束")
                step_md = gr.Markdown("队列空闲")
                task_progress = gr.Slider(0, 100, value=0, step=1,
                                          label="当前任务进度 (%)", interactive=False)
                log_kw = {"label": "任务日志", "lines": 12, "max_lines": 12, "interactive": False}
                if GRADIO_MAJOR < 6:
                    log_kw["show_copy_button"] = True
                else:
                    log_kw["buttons"] = ["copy"]
                task_log = gr.Textbox(**log_kw)

        state_video = gr.State()
        state_clean_frame = gr.State()
        state_pos = gr.State([])
        state_neg = gr.State([])
        state_prep_info = gr.State()
        state_orig_info = gr.State()
        state_orig_path = gr.State()

        demo.load(check_comfyui, outputs=status)
        demo.load(on_load_all, outputs=[
            comfy_root_box, ffmpeg_box, python_box, api_box, out_dir_box, out_name_box,
            prompt_text])
        demo.load(_refresh_queue, inputs=[selected_id, mask_choice], outputs=[
            queue_df, task_log, step_md, task_progress, latest_output,
            mask_preview, mask_choice, mask_status])

        video_in.change(
            on_video_upload,
            inputs=[video_in, comfy_root_box, ffmpeg_box, api_box, out_dir_box, out_name_box],
            outputs=[frame_view, state_video, video_info, frame_slider,
                     state_clean_frame, state_prep_info, state_orig_info, state_orig_path])

        frame_slider.change(
            on_frame_select, inputs=[state_video, frame_slider],
            outputs=[frame_view, state_pos, state_neg, state_clean_frame])

        frame_view.select(
            on_point_click, inputs=[state_clean_frame, mode, state_pos, state_neg],
            outputs=[frame_view, state_pos, state_neg])
        btn_clear.click(on_clear_points, inputs=[state_clean_frame],
                        outputs=[frame_view, state_pos, state_neg])
        btn_undo.click(on_undo_point, inputs=[state_clean_frame, mode, state_pos, state_neg],
                       outputs=[frame_view, state_pos, state_neg])

        btn_mask.click(
            on_start_mask,
            inputs=[state_video, state_orig_path, frame_slider, state_pos, state_neg,
                    mask_grow, state_prep_info, state_orig_info,
                    comfy_root_box, ffmpeg_box, out_dir_box, out_name_box, api_box],
            outputs=[mask_status, queue_df, task_log])

        mask_choice.change(on_select_mask, inputs=[mask_choice], outputs=[mask_preview])

        btn_add.click(
            on_add_repaint,
            inputs=[state_video, state_orig_path, mask_choice, prompt_text,
                    state_prep_info, state_orig_info,
                    comfy_root_box, ffmpeg_box, out_dir_box, out_name_box, api_box],
            outputs=[queue_msg, queue_df, task_log])

        queue_df.select(on_select_task, outputs=[selected_id])

        for action, btn in (("cancel", btn_cancel), ("retry", btn_retry),
                            ("remove", btn_remove), ("clear", btn_clear_finished)):
            btn.click(
                partial(on_queue_action, action),
                inputs=[selected_id, mask_choice],
                outputs=[queue_msg, queue_df, task_log, step_md, task_progress,
                         latest_output, mask_preview, mask_choice, mask_status])

        btn_detect.click(
            on_load_paths,
            outputs=[comfy_root_box, ffmpeg_box, python_box, api_box, out_dir_box, out_name_box])

        _auto_save_inputs = [comfy_root_box, ffmpeg_box, python_box, api_box,
                             out_dir_box, out_name_box, prompt_text]
        for _comp in _auto_save_inputs:
            _comp.change(on_auto_save, inputs=_auto_save_inputs, outputs=[path_status])

        gr.Timer(2).tick(
            _refresh_queue, inputs=[selected_id, mask_choice],
            outputs=[queue_df, task_log, step_md, task_progress, latest_output,
                     mask_preview, mask_choice, mask_status])
        gr.Timer(10).tick(check_comfyui, outputs=status)

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue()
    launch_kw = {
        "server_name": "127.0.0.1",
        "server_port": 7860,
        "inbrowser": True,
        "show_error": True,
        "allowed_paths": [COMFY_ROOT, WORK_DIR, OUT_DIR, PROJECT_ROOT],
    }
    if GRADIO_MAJOR >= 6:
        launch_kw["theme"] = gr.themes.Soft()
    demo.launch(**launch_kw)
