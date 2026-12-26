# -*- coding: utf-8 -*-
"""
video_remover_api.py
====================
ComfyUI HTTP API 客户端（重构版）。

只负责与 ComfyUI 通信，不依赖 gradio / requests，使用标准库 urllib：
  - upload_video():     上传视频（原片 / 预处理视频 / mask 视频）到 input 目录
  - queue_prompt():     异步提交 API prompt，返回 prompt_id
  - get_history():      按 prompt_id 查询执行结果/错误
  - get_queue():        查询运行中/排队中的任务
  - delete_from_queue(): 从队列删除尚未执行的任务
  - interrupt():        中断当前正在执行的任务
  - get_output_videos(): 从 history 输出提取视频文件信息
  - download_output():  下载输出视频到本地
"""
import json
import os
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request

COMFY_API = "http://127.0.0.1:8188"


def _format_comfy_error(body):
    """把 ComfyUI /prompt 返回的 400 错误体整理成可读文本。"""
    try:
        data = json.loads(body)
        parts = []
        for nid, info in data.get("node_errors", {}).items():
            cls = info.get("class_type", "?")
            msgs = []
            for e in info.get("errors", []):
                msgs.append(f"{e.get('message', '')}: {e.get('details', '')}")
            parts.append(f"[{nid}:{cls}] " + " | ".join(msgs))
        if parts:
            return " ; ".join(parts)
        err = data.get("error", {})
        if isinstance(err, dict) and err.get("message"):
            return f"{err['message']}: {err.get('details', '')}"
        return body[:800]
    except Exception:
        return body[:800]


class ComfyUIClient:
    def __init__(self, base_url=COMFY_API, timeout=60):
        self.base = (base_url or COMFY_API).rstrip("/")
        self.timeout = timeout
        # 本机 ComfyUI 不走任何系统代理：Windows 代理可能配置了无法解析的主机名，
        # 会让 urllib 在 upload/prompt 阶段抛 <urlopen error [Errno 11001] getaddrinfo failed>
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # ------------------------------------------------------------------
    # 基础 HTTP
    # ------------------------------------------------------------------
    def _request(self, endpoint, data=None, method="GET", headers=None, timeout=None):
        # endpoint 允许是相对路径（/prompt）或完整 URL；避免完整 URL 被二次拼接 base
        if endpoint.startswith(("http://", "https://")):
            url = endpoint
        else:
            url = f"{self.base}{endpoint}"
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers or {},
            method=method,
        )
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "ignore")
            except Exception:
                pass
            raise RuntimeError(f"ComfyUI HTTP {e.code}: {_format_comfy_error(body)}") from e

    def _post_json(self, endpoint, obj, timeout=None):
        data = json.dumps(obj).encode("utf-8")
        body = self._request(
            endpoint, data=data, method="POST",
            headers={"Content-Type": "application/json"}, timeout=timeout)
        return json.loads(body) if body.strip() else {}

    def _get_json(self, endpoint, timeout=None):
        return json.loads(self._request(endpoint, method="GET", timeout=timeout))

    def system_stats(self):
        return self._get_json("/system_stats", timeout=5)

    # ------------------------------------------------------------------
    # 上传（唯一文件名，避免并发/多次任务相互覆盖）
    # ------------------------------------------------------------------
    def upload_video(self, video_path, prefix="up"):
        """上传视频/图片到 ComfyUI 的 input 目录，返回 ComfyUI 内部文件名。"""
        if not os.path.isfile(video_path):
            raise FileNotFoundError(video_path)
        ext = os.path.splitext(video_path)[1] or ".mp4"
        safe_name = f"{prefix}_{uuid.uuid4().hex[:12]}{ext}"
        boundary = "----wb_repaint_boundary_" + uuid.uuid4().hex[:8]
        with open(video_path, "rb") as f:
            file_bytes = f.read()
        body = (
            b"--" + boundary.encode() + b"\r\n"
            + b'Content-Disposition: form-data; name="image"; filename="'
            + safe_name.encode("utf-8") + b'"\r\n'
            + b"Content-Type: application/octet-stream\r\n\r\n"
            + file_bytes + b"\r\n"
            + b"--" + boundary.encode() + b"--\r\n"
        )
        endpoint = "/upload/image?" + urllib.parse.urlencode(
            {"subfolder": "", "type": "input", "overwrite": "false"})
        resp = self._request(
            endpoint, data=body, method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            timeout=600)
        data = json.loads(resp.decode("utf-8"))
        name = data.get("name") or safe_name
        subfolder = data.get("subfolder") or ""
        return os.path.join(subfolder, name).replace("\\", "/") if subfolder else name

    # ------------------------------------------------------------------
    # 队列 / 执行控制
    # ------------------------------------------------------------------
    def queue_prompt(self, prompt, client_id=None):
        payload = {"prompt": prompt, "client_id": client_id or str(uuid.uuid4())}
        data = self._post_json("/prompt", payload)
        return data["prompt_id"]

    def get_history(self, prompt_id):
        """GET /history/<prompt_id>；未执行/未完成时返回 None。"""
        try:
            data = self._get_json(f"/history/{urllib.parse.quote(prompt_id)}", timeout=15)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        return data.get(prompt_id)

    def get_queue(self):
        """返回 {"queue_running": [...], "queue_pending": [...]}。"""
        try:
            return self._get_json("/queue", timeout=15)
        except Exception:
            return {"queue_running": [], "queue_pending": []}

    def delete_from_queue(self, prompt_id):
        """删除尚未开始执行的任务。"""
        return self._post_json("/queue", {"delete": [prompt_id]})

    def interrupt(self):
        """中断当前正在执行的 prompt。"""
        return self._post_json("/interrupt", {})

    def wait_for_result(self, prompt_id, timeout=3600, interval=2, poll=None):
        """轮询直到该 prompt_id 完成，返回 history 条目。poll(): 可选每轮回调。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if poll:
                poll()
            hist = self.get_history(prompt_id)
            if hist is not None:
                return hist
            time.sleep(interval)
        raise TimeoutError(f"prompt {prompt_id} 在 {timeout}s 内未完成")

    # ------------------------------------------------------------------
    # 结果提取 / 下载
    # ------------------------------------------------------------------
    @staticmethod
    def detect_error(history):
        """从 history 中识别执行错误；无错误返回 None。"""
        if not isinstance(history, dict):
            return None
        st = history.get("status", {})
        if isinstance(st, dict) and st.get("status_str") == "error":
            parts = []
            for m in st.get("messages", []):
                if isinstance(m, list) and len(m) > 1 and isinstance(m[1], dict):
                    info = m[1]
                    if info.get("exception_message"):
                        node = f"[{info.get('node_id')}:{info.get('node_type')}] "
                        parts.append(node + str(info["exception_message"]).strip())
                    elif info.get("message"):
                        parts.append(str(info["message"]))
            parts = [p for p in parts if p]
            return "ComfyUI 执行错误: " + " | ".join(parts) if parts else "ComfyUI 执行错误"
        return None

    @staticmethod
    def get_output_videos(outputs):
        """从 history 输出中提取生成的视频(gif/视频)文件信息。"""
        videos = []
        out = outputs.get("outputs", {}) if isinstance(outputs, dict) else {}
        for node_id, node_out in out.items():
            if not isinstance(node_out, dict):
                continue
            for key in ("gifs", "videos"):
                for item in node_out.get(key, []):
                    videos.append({
                        "node": node_id,
                        "filename": item.get("filename"),
                        "subfolder": item.get("subfolder", ""),
                        "type": item.get("type", "output"),
                    })
        return videos

    def download_output(self, video_info, save_dir, dest_name=None):
        """下载输出视频到本地 save_dir，返回本地路径。"""
        os.makedirs(save_dir, exist_ok=True)
        params = urllib.parse.urlencode({
            "filename": video_info["filename"],
            "subfolder": video_info.get("subfolder", ""),
            "type": video_info.get("type", "output"),
        })
        content = self._request(f"/view?{params}", method="GET", timeout=600)
        out_path = os.path.join(save_dir, dest_name or video_info["filename"])
        with open(out_path, "wb") as f:
            f.write(content)
        return out_path


# ----------------------------------------------------------------------------
# 兼容旧调用：graph_to_prompt（仅用于简单 UI graph，不支持 SetNode/GetNode 展开）
# ----------------------------------------------------------------------------
def graph_to_prompt(wf):
    """把简单 UI graph 转为 API prompt；复杂工作流请使用 workflow_adapter.build_repaint_prompt。"""
    link_map = {l[0]: [str(l[1]), l[2]] for l in wf.get("links", [])}
    prompt = {}
    for n in wf.get("nodes", []):
        nid = str(n["id"])
        ntype = n.get("type") or n.get("class_type") or f"Node_{nid}"
        inputs = {}
        wv = n.get("widgets_values")
        wv_idx = 0
        for inp in n.get("inputs", []):
            name = inp.get("name")
            link = inp.get("link")
            if link is not None and link in link_map:
                inputs[name] = link_map[link]
            elif "widget" in inp and wv is not None:
                if isinstance(wv, dict) and name in wv:
                    inputs[name] = wv[name]
                elif isinstance(wv, list) and wv_idx < len(wv):
                    inputs[name] = wv[wv_idx]
                if isinstance(wv, list):
                    wv_idx += 1
        prompt[nid] = {"class_type": ntype, "inputs": inputs}
    return prompt
