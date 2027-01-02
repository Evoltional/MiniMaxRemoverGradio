# -*- coding: utf-8 -*-
"""ComfyUI HTTP 客户端（仅保留本项目需要的 upload / prompt / history / view）。"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


def _format_comfy_error(body):
    try:
        data = json.loads(body)
        parts = []
        for info in data.get("node_errors", {}).values():
            msgs = [f"{e.get('message', '')}: {e.get('details', '')}"
                    for e in info.get("errors", [])]
            if msgs:
                parts.append(f"[{info.get('class_type', '?')}] " + " | ".join(msgs))
        if parts:
            return " ; ".join(parts)
        err = data.get("error", {})
        if err.get("message"):
            return f"{err['message']}: {err.get('details', '')}"
    except Exception:
        pass
    return body[:500]


class ComfyUIClient:
    def __init__(self, base_url="http://127.0.0.1:8188"):
        self.base = (base_url or "http://127.0.0.1:8188").rstrip("/")

    def _url(self, endpoint):
        """ComfyUI 新版要求 /api 前缀，旧无前缀路由已弃用。"""
        return f"{self.base}{endpoint}" if endpoint.startswith("/api/") else f"{self.base}/api{endpoint}"

    def _get_json(self, endpoint, timeout=30):
        req = urllib.request.Request(self._url(endpoint), method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, endpoint, obj, timeout=60):
        data = json.dumps(obj).encode("utf-8")
        req = urllib.request.Request(
            self._url(endpoint), data=data,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "ignore")
            except Exception:
                pass
            raise RuntimeError(f"ComfyUI HTTP {e.code}: {_format_comfy_error(body)}") from e

    def check_connection(self):
        self._get_json("/system_stats", timeout=5)
        return True

    def upload_video(self, video_path):
        """上传视频到 ComfyUI input 目录，返回内部文件名。"""
        boundary = "----wb_video_remover_boundary"
        basename = re.sub(r"[^\w.\-]", "_", os.path.basename(video_path))
        with open(video_path, "rb") as f:
            file_bytes = f.read()
        body = (
            b"--" + boundary.encode() + b"\r\n"
            + b'Content-Disposition: form-data; name="image"; filename="'
            + basename.encode() + b'"\r\n'
            + b"Content-Type: video/mp4\r\n\r\n"
            + file_bytes + b"\r\n"
            + b"--" + boundary.encode() + b"--\r\n"
        )
        url = (self._url("/upload/image") + "?"
               + urllib.parse.urlencode({"subfolder": "input", "type": "input"}))
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST")
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("name") or basename

    def queue_prompt(self, prompt):
        data = self._post_json("/prompt", {"prompt": prompt, "client_id": str(uuid.uuid4())})
        return data["prompt_id"]

    def wait_for_result(self, prompt_id, timeout=3600, interval=2):
        """轮询 /history/{prompt_id} 直到完成，返回该 prompt 的 history 条目。"""
        deadline = time.time() + timeout
        endpoint = f"/history/{urllib.parse.quote(prompt_id)}"
        while time.time() < deadline:
            try:
                hist = self._get_json(endpoint, timeout=30)
                if prompt_id in hist:
                    return hist[prompt_id]
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
            time.sleep(interval)
        raise TimeoutError(f"prompt {prompt_id} 在 {timeout}s 内未完成")

    @staticmethod
    def get_output_videos(outputs):
        videos = []
        for node_id, node_out in (outputs or {}).get("outputs", {}).items():
            for key in ("gifs", "videos"):
                for item in node_out.get(key, []):
                    videos.append({
                        "node": node_id,
                        "filename": item.get("filename"),
                        "subfolder": item.get("subfolder", ""),
                        "type": item.get("type", "output"),
                    })
        return videos

    def download_output(self, video_info, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        params = urllib.parse.urlencode({
            "filename": video_info["filename"],
            "subfolder": video_info.get("subfolder", ""),
            "type": video_info.get("type", "output"),
        })
        req = urllib.request.Request(f"{self._url('/view')}?{params}", method="GET")
        with urllib.request.urlopen(req, timeout=600) as resp:
            content = resp.read()
        out_path = os.path.join(save_dir, os.path.basename(video_info["filename"]))
        with open(out_path, "wb") as f:
            f.write(content)
        return out_path
