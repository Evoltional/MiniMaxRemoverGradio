# -*- coding: utf-8 -*-
"""
video_remover_api.py
====================
驱动 MiniMax-bmo 视频消除工作流的轻量后端。

- graph_to_prompt(): 把 ComfyUI 的 UI graph(.json) 转换成 API prompt 格式。
- ComfyUIClient:     用 requests 调 ComfyUI HTTP API (upload / prompt / history)。
- 自动把 MinimaxRemoverBMO 节点的模型路径修正为 <COMFY_ROOT>/models/minimax_*。

本文件不依赖 gradio / requests, 用标准库 urllib 实现 HTTP 调用, 可单独测试/复用。
"""
import json
import os
import time
import uuid
import urllib.request
import urllib.error
import urllib.parse

# ----------------------------------------------------------------------------
# 路径配置 (按你的 aki-v3 环境填写)
# 注意：本文件位于 ComfyUI/MiniMaxRemoverGradio/ 子目录下，
# 因此 COMFY_ROOT 需向上两级定位到 ComfyUI 根目录。
# ----------------------------------------------------------------------------
COMFY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW_PATH = os.path.join(
    COMFY_ROOT, "user", "default", "workflows", "minimax_remover_bmo_Workflow.json"
)
# 模型实际目录 (你已复制过来的 minimax_*)
MODELS_DIR = os.path.join(COMFY_ROOT, "models")
MINIMAX_VAE = os.path.join(MODELS_DIR, "minimax_vae")
MINIMAX_TRANSFORMER = os.path.join(MODELS_DIR, "minimax_transformer")
MINIMAX_SCHEDULER = os.path.join(MODELS_DIR, "minimax_scheduler")

COMFY_API = "http://127.0.0.1:8188"


# ----------------------------------------------------------------------------
# graph -> API prompt 转换
# ----------------------------------------------------------------------------
def _fix_model_paths(wf):
    """把 MinimaxRemoverBMO 节点的三个模型路径覆盖成当前环境目录。"""
    for n in wf.get("nodes", []):
        if n.get("type") == "MinimaxRemoverBMO":
            wv = n.get("widgets_values")
            if isinstance(wv, list) and len(wv) >= 7:
                # 顺序: steps, cfg, seed, seed_mode, vae_path, transformer_path, scheduler_path
                wv[4] = MINIMAX_VAE
                wv[5] = MINIMAX_TRANSFORMER
                wv[6] = MINIMAX_SCHEDULER
    return wf


def graph_to_prompt(wf):
    """
    把 UI graph 工作流转换成 ComfyUI /prompt 接口需要的 prompt 字典。

    规则:
      - 节点 inputs 中带 link 的 -> ["from_node_id", from_slot]
      - 节点 inputs 中带 widget 且无 link 的 -> widgets_values 中对应位置的值
      - links 格式: [link_id, from_node, from_slot, to_node, to_slot, type]

    注: MinimaxRemoverBMO 的 widgets_values 含一个前端-only 的 seed 模式控件
        ('randomize'), 导致 inputs 的 widget 字段与 widgets_values 下标不对齐。
        因此对它单独按 widgets_values 真实下标(4/5/6)修正三个模型路径。
    """
    # 建立 link_id -> (from_node, from_slot) 映射
    link_map = {}
    for l in wf.get("links", []):
        link_id = l[0]
        from_node = l[1]
        from_slot = l[2]
        link_map[link_id] = [str(from_node), from_slot]

    prompt = {}
    for n in wf.get("nodes", []):
        nid = str(n["id"])
        ntype = n.get("type") or n.get("class_type") or f"Node_{nid}"
        inputs = {}
        widget_values = n.get("widgets_values")
        # widget 值按顺序对应 inputs 里带 widget 的字段
        wv_idx = 0
        for inp in n.get("inputs", []):
            name = inp.get("name")
            link = inp.get("link")
            has_widget = "widget" in inp
            if link is not None and link in link_map:
                inputs[name] = link_map[link]
            elif has_widget and widget_values is not None:
                # widget_values 可能是 list 或 dict
                if isinstance(widget_values, list):
                    if wv_idx < len(widget_values):
                        inputs[name] = widget_values[wv_idx]
                    wv_idx += 1
                elif isinstance(widget_values, dict) and name in widget_values:
                    inputs[name] = widget_values[name]
        # MinimaxRemoverBMO 特殊修正: vae/transformer/scheduler 路径
        if ntype == "MinimaxRemoverBMO" and isinstance(widget_values, list) and len(widget_values) >= 7:
            inputs["vae_path"] = widget_values[4]
            inputs["transformer_path"] = widget_values[5]
            inputs["scheduler_path"] = widget_values[6]
        prompt[nid] = {"class_type": ntype, "inputs": inputs}
    return prompt


# ----------------------------------------------------------------------------
# ComfyUI HTTP 客户端
# ----------------------------------------------------------------------------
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
            parts.append(f"[{cls}] " + " | ".join(msgs))
        if parts:
            return " ; ".join(parts)
        err = data.get("error", {})
        if err.get("message"):
            return f"{err['message']}: {err.get('details', '')}"
        return body[:500]
    except Exception:
        return body[:500]


class ComfyUIClient:
    def __init__(self, base_url=COMFY_API):
        self.base = base_url.rstrip("/")

    def _post_json(self, endpoint, obj):
        data = json.dumps(obj).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "ignore")
            except Exception:
                pass
            raise RuntimeError(f"ComfyUI HTTP {e.code}: {_format_comfy_error(body)}") from e

    def _get_json(self, endpoint):
        req = urllib.request.Request(f"{self.base}{endpoint}", method="GET")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def upload_video(self, video_path):
        """上传视频到 ComfyUI input 目录, 返回 ComfyUI 内部文件名(含子目录)。"""
        boundary = "----wb_video_remover_boundary"
        basename = os.path.basename(video_path)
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
        url = (
            f"{self.base}/upload/image?"
            + urllib.parse.urlencode({"subfolder": "input", "type": "input"})
        )
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("name") or basename

    def queue_prompt(self, prompt):
        payload = {"prompt": prompt, "client_id": str(uuid.uuid4())}
        data = self._post_json("/prompt", payload)
        return data["prompt_id"]

    def wait_for_result(self, prompt_id, timeout=1800, interval=3):
        """轮询 /history 直到该 prompt_id 完成, 返回 outputs。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            hist = self._get_json("/history")
            if prompt_id in hist:
                return hist[prompt_id]
            time.sleep(interval)
        raise TimeoutError(f"prompt {prompt_id} 在 {timeout}s 内未完成")

    def get_output_videos(self, outputs):
        """从 history 输出中提取生成的视频(gif/视频)文件信息。"""
        videos = []
        out = outputs.get("outputs", {})
        for node_id, node_out in out.items():
            for item in node_out.get("gifs", []):
                videos.append({
                    "node": node_id,
                    "filename": item.get("filename"),
                    "subfolder": item.get("subfolder", ""),
                    "type": item.get("type", "output"),
                })
            for item in node_out.get("videos", []):
                videos.append({
                    "node": node_id,
                    "filename": item.get("filename"),
                    "subfolder": item.get("subfolder", ""),
                    "type": item.get("type", "output"),
                })
        return videos

    def download_output(self, video_info, save_dir):
        """下载输出视频到本地 save_dir, 返回本地路径。"""
        os.makedirs(save_dir, exist_ok=True)
        params = urllib.parse.urlencode({
            "filename": video_info["filename"],
            "subfolder": video_info["subfolder"],
            "type": video_info["type"],
        })
        url = f"{self.base}/view?{params}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=600) as resp:
            content = resp.read()
        out_path = os.path.join(save_dir, video_info["filename"])
        with open(out_path, "wb") as f:
            f.write(content)
        return out_path


# ----------------------------------------------------------------------------
# 高层封装: 用参数跑一次视频消除
# ----------------------------------------------------------------------------
class VideoRemover:
    def __init__(self, workflow_path=WORKFLOW_PATH, base_url=COMFY_API):
        self.workflow_path = workflow_path
        self.client = ComfyUIClient(base_url)

    def _load_wf(self):
        with open(self.workflow_path, encoding="utf-8") as f:
            wf = json.load(f)
        return _fix_model_paths(wf)

    def set_param(self, wf, node_type, widget_index, value):
        """按节点类型 + widget 序号修改 widgets_values。"""
        for n in wf.get("nodes", []):
            if n.get("type") == node_type:
                wv = n.get("widgets_values")
                if isinstance(wv, list) and widget_index < len(wv):
                    wv[widget_index] = value
                return True
        return False

    def set_video(self, wf, comfy_filename):
        """设置 VHS_LoadVideo 的视频文件名 (已上传到 ComfyUI 的 name)。"""
        for n in wf.get("nodes", []):
            if n.get("type") == "VHS_LoadVideo":
                wv = n.get("widgets_values")
                if isinstance(wv, dict):
                    wv["video"] = comfy_filename
                    if "videopreview" in wv and isinstance(wv["videopreview"], dict):
                        vp = wv["videopreview"]
                        if isinstance(vp.get("params"), dict):
                            vp["params"]["filename"] = comfy_filename
                return True
        return False

    def run(
        self,
        video_path,
        steps=12,
        cfg=6,
        seed=-1,
        seed_mode="randomize",
        expand_mask=27,
        out_width=1600,
        out_height=1024,
        save_dir=None,
        timeout=1800,
    ):
        wf = self._load_wf()
        # 上传视频
        comfy_name = self.client.upload_video(video_path)
        self.set_video(wf, comfy_name)
        # 调节点参数
        self.set_param(wf, "MinimaxRemoverBMO", 0, steps)        # steps
        self.set_param(wf, "MinimaxRemoverBMO", 1, cfg)          # cfg
        self.set_param(wf, "MinimaxRemoverBMO", 2, seed)         # seed
        self.set_param(wf, "MinimaxRemoverBMO", 3, seed_mode)    # seed mode
        self.set_param(wf, "INPAINT_ExpandMask", 0, expand_mask) # 膨胀像素
        self.set_param(wf, "ImageResizeKJ", 0, out_width)        # 输出宽
        self.set_param(wf, "ImageResizeKJ", 1, out_height)       # 输出高
        # 转 API prompt 并提交
        prompt = graph_to_prompt(wf)
        prompt_id = self.client.queue_prompt(prompt)
        outputs = self.client.wait_for_result(prompt_id, timeout=timeout)
        videos = self.client.get_output_videos(outputs)
        if not videos:
            return {"prompt_id": prompt_id, "videos": [], "raw_outputs": outputs}
        if save_dir is None:
            save_dir = os.path.join(COMFY_ROOT, "gradio_outputs")
        local = []
        for v in videos:
            local.append(self.client.download_output(v, save_dir))
        return {"prompt_id": prompt_id, "videos": local, "raw_outputs": outputs}


# ----------------------------------------------------------------------------
# 自测: 仅验证 graph_to_prompt 不报错 (不连 ComfyUI)
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    v = VideoRemover()
    wf = v._load_wf()
    p = graph_to_prompt(wf)
    print(f"[OK] 节点数: {len(p)}")
    # 检查 MinimaxRemoverBMO 路径已修正
    for nid, node in p.items():
        if node["class_type"] == "MinimaxRemoverBMO":
            ins = node["inputs"]
            print("[OK] MinimaxRemoverBMO vae_path:", ins.get("vae_path"))
            print("[OK] MinimaxRemoverBMO transformer_path:", ins.get("transformer_path"))
            print("[OK] MinimaxRemoverBMO steps:", ins.get("num_inference_steps"),
                  "cfg:", ins.get("iterations"))
    print("[SELFTEST_DONE]")
