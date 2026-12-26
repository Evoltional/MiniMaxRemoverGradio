# -*- coding: utf-8 -*-
"""
queue_manager.py
================
独立于 Gradio 事件生命周期的后台串行任务队列（RTX 3060 12GB 必须串行）。

两类任务：
  - mask：上传预处理视频 -> SAM2 点选双向跟踪 -> 生成遮罩视频（仅遮罩，可预览/复选）
  - repaint：上传已选中的遮罩视频 -> minimax repaint.json 改造版
             MVEx_SubjectCrop 仅裁剪遮罩区域采样 -> MVEx_SubjectUncrop 羽化贴回原帧
             -> 裁掉补齐帧、恢复原帧率 -> 输出目录

渲染/显存参数固定为省显存默认值，不在 UI 暴露；队列支持取消/中断、删除、重试、
清空已完成、状态持久化（重启自动续跑）、日志轮询。
"""
import json
import os
import re
import threading
import time
import uuid

from . import video_prep as vp
from . import video_remover_api as vra
from . import workflow_adapter as wa

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"

STATUS_LABEL = {
    STATUS_QUEUED: "排队中",
    STATUS_RUNNING: "处理中",
    STATUS_COMPLETED: "完成",
    STATUS_FAILED: "失败",
    STATUS_CANCELLED: "已取消",
}

TYPE_LABEL = {"mask": "遮罩", "repaint": "重绘"}

PERSIST_FILE = "queue_state.json"

# 固定渲染/显存参数（原工作流基准 + 省显存裁剪组合）
FIXED_RENDER_PARAMS = {
    "steps": 8,
    "seed": -1,
    "mask_grow": 0,
    "crop_scale": 1.35,
    "crop_prefer": "tightness",
    "crop_padding": "firm",
    "uncrop_feather": 16,
    # 负值 = 裁剪框百万像素上限：H3 只在 <=0.35MP 的裁剪区域采样（与原先 768x448 约 0.34MP 相当），
    # MVEx_SubjectUncrop 会把结果放大贴回全分辨率原帧，因此 12GB 显存可跑 1280x720 全尺寸成品。
    "upscale_megapixels": -0.35,
    "attention": "comfy kitchen attention",
}
FIXED_SAM2_MODEL = "sam2_hiera_base_plus.safetensors"


def _now():
    return time.strftime("%H:%M:%S")


def next_output_path(base_dir, base_name):
    """返回 base_dir 下下一个未占用路径：base_name + 01/02/... .mp4。"""
    os.makedirs(base_dir, exist_ok=True)
    base_name = (base_name or "result").strip() or "result"
    pat = re.compile(re.escape(base_name) + r"(\d{2,})\.mp4$")
    maxn = 0
    try:
        for f in os.listdir(base_dir):
            m = pat.match(f)
            if m:
                maxn = max(maxn, int(m.group(1)))
    except OSError:
        pass
    return os.path.join(base_dir, f"{base_name}{maxn + 1:02d}.mp4")


class Task:
    def __init__(self, **kwargs):
        self.id = kwargs.get("id") or uuid.uuid4().hex[:10]
        self.task_type = kwargs.get("task_type", "repaint")
        self.status = kwargs.get("status", STATUS_QUEUED)
        self.phase = kwargs.get("phase", "等待执行")
        self.progress = int(kwargs.get("progress", 0))
        self.created_at = kwargs.get("created_at", time.time())
        self.started_at = kwargs.get("started_at")
        self.finished_at = kwargs.get("finished_at")
        self.error = kwargs.get("error", "")
        self.output_path = kwargs.get("output_path", "")
        self.prompt_ids = list(kwargs.get("prompt_ids", []))
        self.logs = list(kwargs.get("logs", []))
        self.cancel_requested = bool(kwargs.get("cancel_requested", False))
        for k in (
            "video_path", "stable_path", "frame_index", "pos_points", "neg_points",
            "mask_grow", "prompt_text", "width", "height", "num_frames", "fps",
            "orig_frames", "orig_fps", "orig_w", "orig_h", "pad_frames",
            "mask_abspath", "comfy_root", "ffmpeg", "ffprobe", "api",
            "out_dir", "out_name",
        ):
            setattr(self, k, kwargs.get(k))

    def log(self, msg):
        line = f"[{_now()}] {msg}"
        self.logs.append(line)
        if len(self.logs) > 150:
            self.logs = self.logs[-150:]

    def to_dict(self):
        d = {k: v for k, v in self.__dict__.items() if k != "cancel_requested"}
        d["status_label"] = STATUS_LABEL.get(self.status, self.status)
        d["type_label"] = TYPE_LABEL.get(self.task_type, self.task_type)
        d["elapsed"] = (
            int((self.finished_at or time.time()) - self.started_at)
            if self.started_at else 0
        )
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


class QueueManager:
    def __init__(self, work_dir, on_update=None):
        self.work_dir = work_dir
        self.masks_dir = os.path.join(work_dir, "masks")
        self.downloads_dir = os.path.join(work_dir, "downloads")
        self.prep_dir = os.path.join(work_dir, "prep")
        for d in (self.masks_dir, self.downloads_dir, self.prep_dir):
            os.makedirs(d, exist_ok=True)
        self.persist_path = os.path.join(work_dir, PERSIST_FILE)
        self.on_update = on_update
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.tasks = {}
        self._clients = {}
        self.latest_mask = ""
        self._load_persist()
        self._worker = threading.Thread(target=self._run_loop, name="repaint-queue", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------
    def _load_persist(self):
        if not os.path.isfile(self.persist_path):
            return
        try:
            with open(self.persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for d in data.get("tasks", []):
                t = Task.from_dict(d)
                if t.status == STATUS_RUNNING:
                    t.status = STATUS_FAILED
                    t.error = "服务重启导致任务中断，可点击「重试」"
                    t.phase = "已中断"
                    t.finished_at = time.time()
                    t.log("服务重启，运行中任务已标记为中断")
                self.tasks[t.id] = t
            latest = data.get("latest_mask") or ""
            if latest and os.path.isfile(latest):
                self.latest_mask = latest
            else:
                masks = sorted(self.mask_history(), key=lambda x: x["created_at"], reverse=True)
                self.latest_mask = masks[0]["mask_abspath"] if masks else ""
        except Exception as e:
            print(f"[QueueManager] 读取队列状态失败: {e}")

    def _save_persist(self):
        try:
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump({
                    "tasks": [t.to_dict() for t in self.tasks.values()],
                    "latest_mask": self.latest_mask,
                }, f, ensure_ascii=False, indent=1)
        except Exception as e:
            print(f"[QueueManager] 保存队列状态失败: {e}")

    def _notify(self):
        self._save_persist()
        if self.on_update:
            try:
                self.on_update()
            except Exception:
                pass

    def _client(self, api):
        api = (api or "http://127.0.0.1:8188").rstrip("/")
        c = self._clients.get(api)
        if c is None:
            c = vra.ComfyUIClient(api)
            self._clients[api] = c
        return c

    # ------------------------------------------------------------------
    # 队列操作（线程安全）
    # ------------------------------------------------------------------
    def submit_mask(self, params):
        return self.submit(dict(params, task_type="mask"))

    def submit_repaint(self, params):
        return self.submit(dict(params, task_type="repaint"))

    def submit(self, params):
        with self._lock:
            t = Task(**params)
            t.log("任务已加入队列")
            self.tasks[t.id] = t
            self._notify()
        self._wake.set()
        return t.id

    def list_tasks(self):
        with self._lock:
            return [self.tasks[k].to_dict() for k in sorted(
                self.tasks.keys(), key=lambda k: self.tasks[k].created_at, reverse=True)]

    def mask_history(self):
        """返回已完成的遮罩任务，供用户自行选择重绘使用。"""
        with self._lock:
            return [
                {
                    "id": t.id,
                    "mask_abspath": t.mask_abspath,
                    "frame_index": t.frame_index,
                    "pos_points": t.pos_points,
                    "created_at": t.created_at,
                    "label": (f"{t.id} · 第{t.frame_index}帧 · {len(t.pos_points or [])}个正面点"
                              f" · 扩散{int(t.mask_grow or 0)}px"),
                }
                for t in sorted(self.tasks.values(), key=lambda x: x.created_at, reverse=True)
                if t.task_type == "mask" and t.status == STATUS_COMPLETED
                and t.mask_abspath and os.path.isfile(t.mask_abspath)
            ]

    def get_task(self, task_id):
        with self._lock:
            t = self.tasks.get(task_id)
            return t.to_dict() if t else None

    def get_log_text(self, task_id=None):
        with self._lock:
            if task_id and task_id in self.tasks:
                return "\n".join(self.tasks[task_id].logs)
            items = sorted(self.tasks.values(), key=lambda t: t.created_at, reverse=True)
            return "\n".join(items[0].logs) if items else ""

    def cancel(self, task_id):
        with self._lock:
            t = self.tasks.get(task_id)
            if not t:
                return False, "任务不存在"
            if t.status in (STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELLED):
                return False, "任务已结束，无法取消"
            t.cancel_requested = True
            t.log("收到取消请求")
            if t.status == STATUS_QUEUED:
                t.status = STATUS_CANCELLED
                t.phase = "已取消"
                t.finished_at = time.time()
                self._notify()
                return True, "已取消排队任务"
            try:
                c = self._client(t.api)
                for pid in t.prompt_ids[-2:]:
                    try:
                        c.delete_from_queue(pid)
                    except Exception:
                        pass
                c.interrupt()
            except Exception as e:
                t.log(f"发送中断指令失败: {e}")
            return True, "已发送中断指令，正在停止任务"

    def retry(self, task_id):
        with self._lock:
            t = self.tasks.get(task_id)
            if not t:
                return False, "任务不存在"
            if t.status not in (STATUS_FAILED, STATUS_CANCELLED):
                return False, "仅失败/已取消的任务可重试"
            t.status = STATUS_QUEUED
            t.phase = "等待重试"
            t.progress = 0
            t.error = ""
            t.output_path = ""
            t.prompt_ids = []
            t.cancel_requested = False
            t.started_at = None
            t.finished_at = None
            t.log("任务重新加入队列")
            self._notify()
        self._wake.set()
        return True, "已重新入队"

    def remove(self, task_id):
        with self._lock:
            t = self.tasks.get(task_id)
            if not t:
                return False, "任务不存在"
            if t.status == STATUS_RUNNING:
                return False, "请先取消运行中的任务"
            del self.tasks[task_id]
            self._notify()
            return True, "已删除任务记录"

    def clear_finished(self):
        with self._lock:
            n = 0
            for tid in list(self.tasks.keys()):
                if self.tasks[tid].status in (STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELLED):
                    del self.tasks[tid]
                    n += 1
            self._notify()
            return n

    def stop(self):
        self._stop.set()
        self._wake.set()

    # ------------------------------------------------------------------
    # 后台 worker
    # ------------------------------------------------------------------
    def _run_loop(self):
        while not self._stop.is_set():
            with self._lock:
                t = next((v for v in self.tasks.values() if v.status == STATUS_QUEUED), None)
                if t:
                    t.status = STATUS_RUNNING
                    t.started_at = time.time()
                    t.phase = "初始化"
                    t.progress = 2
                    self._notify()
            if t is None:
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            try:
                self._execute(t)
            except _Cancelled:
                with self._lock:
                    t.status = STATUS_CANCELLED
                    t.phase = "已取消"
                    t.finished_at = time.time()
                    t.log("任务已取消")
                    self._notify()
            except Exception as e:
                with self._lock:
                    t.status = STATUS_FAILED
                    t.phase = "失败"
                    t.error = str(e)
                    t.finished_at = time.time()
                    t.log(f"任务失败: {e}")
                    self._notify()

    def _check_cancel(self, t):
        if t.cancel_requested or self._stop.is_set():
            raise _Cancelled()

    def _set_phase(self, t, phase, progress, msg=None):
        with self._lock:
            t.phase = phase
            t.progress = int(progress)
            if msg:
                t.log(msg)
            self._notify()
        self._check_cancel(t)

    def _wait_prompt(self, c, prompt_id, t, phase, timeout):
        """轮询 /history/<prompt_id>；每 ~25s 写一次心跳日志。"""
        deadline = time.time() + timeout
        last_hb = time.time()
        while True:
            self._check_cancel(t)
            if time.time() > deadline:
                raise TimeoutError(f"{phase} 超时（{timeout}s）")
            try:
                hist = c.get_history(prompt_id)
            except Exception as e:
                hist = None
                if time.time() - last_hb > 25:
                    t.log(f"查询状态异常（将重试）: {e}")
            if hist is not None:
                err = c.detect_error(hist)
                if err:
                    raise RuntimeError(err)
                return hist
            if time.time() - last_hb > 25:
                t.log(f"{phase} 执行中…（ComfyUI 后台运行）")
                last_hb = time.time()
            time.sleep(2)

    def _generate_mask(self, c, t, comfy_name):
        """阶段一：SAM2 点选双向跟踪，只生成遮罩视频并下载。"""
        if not t.pos_points:
            raise ValueError("点选模式至少需要 1 个正面点")
        grow = max(0, int(t.mask_grow or 0))
        self._set_phase(t, "生成遮罩", 12,
                        f"步骤 1/2：SAM2 双向跟踪生成遮罩（边缘扩散 {grow}px）…")
        mprompt, _ = wa.build_mask_prompt(
            comfy_name, t.pos_points, t.neg_points,
            t.frame_index, 24.0, f"mask_{t.id}", FIXED_SAM2_MODEL, t.num_frames,
            mask_grow=grow)
        ok, errs = wa.validate_prompt(mprompt)
        if not ok:
            raise RuntimeError("遮罩 prompt 校验失败: " + "; ".join(errs))
        mpid = c.queue_prompt(mprompt)
        with self._lock:
            t.prompt_ids.append(mpid)
        self._set_phase(t, "生成遮罩", 20, f"遮罩任务已提交 ({mpid[:8]})")
        mhist = self._wait_prompt(c, mpid, t, "SAM2 遮罩生成", 1800)
        mvid = c.get_output_videos(mhist)
        if not mvid:
            raise RuntimeError("SAM2 遮罩生成无输出")
        mask_path = c.download_output(
            mvid[0], self.masks_dir, dest_name=f"mask_{t.id}.mp4")
        try:
            stats = vp.mask_stats(mask_path)
            t.log(f"遮罩统计: 白色占比 {stats['coverage'] * 100:.1f}%"
                  + (f"，并集包围盒 {stats['bbox']}（占画面 {stats['area_ratio'] * 100:.1f}%）"
                     if stats["bbox"] else "，遮罩为空"))
        except Exception as e:
            t.log(f"遮罩统计跳过（不影响使用）: {e}")
        self.latest_mask = mask_path
        return mask_path

    def _execute(self, t):
        c = self._client(t.api)
        try:
            c.system_stats()
        except Exception as e:
            raise RuntimeError(f"无法连接 ComfyUI ({t.api})，请先启动 ComfyUI: {e}")
        if not t.stable_path or not os.path.isfile(t.stable_path):
            raise FileNotFoundError(f"预处理视频不存在: {t.stable_path}")

        self._set_phase(t, "上传视频", 5, "上传预处理视频到 ComfyUI…")
        comfy_name = c.upload_video(t.stable_path, prefix="repaint")
        t.log(f"ComfyUI 视频名: {comfy_name}")

        if t.task_type == "mask":
            mask_path = self._generate_mask(c, t, comfy_name)
            with self._lock:
                t.mask_abspath = mask_path
                t.output_path = mask_path
                t.status = STATUS_COMPLETED
                t.phase = "遮罩完成"
                t.progress = 100
                t.finished_at = time.time()
                t.log("遮罩已生成，可预览并自行选择是否重绘")
                self._notify()
            return

        # -------- repaint：使用已选中的遮罩，不再重复 SAM2 --------
        if not t.mask_abspath or not os.path.isfile(t.mask_abspath):
            raise FileNotFoundError("请先生成并选择一个有效遮罩")
        self._set_phase(t, "上传遮罩", 10, "上传已选遮罩视频到 ComfyUI…")
        mask_comfy_name = c.upload_video(t.mask_abspath, prefix="maskup")

        p = dict(wa.load_base_params())
        p.update(FIXED_RENDER_PARAMS)
        prefix = f"repaint_{t.id}"
        self._set_phase(t, "局部重绘", 20,
                        "MiniMax H3 仅裁剪遮罩区域重绘，并羽化贴回原帧…")
        rprompt, _ = wa.build_repaint_prompt(
            comfy_name, mask_comfy_name, t.prompt_text or "",
            t.width, t.height, t.num_frames, 24.0, FIXED_RENDER_PARAMS["seed"], prefix,
            params=p, steps=FIXED_RENDER_PARAMS["steps"], mask_grow=FIXED_RENDER_PARAMS["mask_grow"])
        ok, errs = wa.validate_prompt(rprompt)
        if not ok:
            raise RuntimeError("重绘 prompt 校验失败: " + "; ".join(errs))
        rpid = c.queue_prompt(rprompt)
        with self._lock:
            t.prompt_ids.append(rpid)
        t.log(f"重绘任务已提交 ({rpid[:8]})，共 {len(rprompt)} 个节点")
        rhist = self._wait_prompt(c, rpid, t, "MiniMax H3 局部重绘", 7200)
        rvids = c.get_output_videos(rhist)
        if not rvids:
            raise RuntimeError("MiniMax H3 重绘无输出视频")
        tmp_path = c.download_output(rvids[0], self.downloads_dir,
                                     dest_name=f"result_{t.id}.mp4")
        self._set_phase(t, "还原成品", 92, "裁掉补齐帧、恢复原帧率…")
        final_path = next_output_path(t.out_dir, t.out_name)
        vp.finalize_video(
            tmp_path, t.video_path, final_path,
            ffmpeg=t.ffmpeg, ffprobe=t.ffprobe,
            orig_frames=t.orig_frames, orig_fps=t.orig_fps,
            orig_w=t.orig_w, orig_h=t.orig_h,
            upscale_to_orig=True, keep_orig_audio=False)
        with self._lock:
            t.output_path = final_path
            t.status = STATUS_COMPLETED
            t.phase = "完成"
            t.progress = 100
            t.finished_at = time.time()
            t.log(f"任务完成（耗时 {int(t.finished_at - t.started_at)}s）：{final_path}")
            self._notify()


class _Cancelled(Exception):
    pass
