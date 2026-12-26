# -*- coding: utf-8 -*-
"""
workflow_adapter.py
===================
以 `E:\\Ordrnary\\ComfyUI-aki-v3\\ComfyUI\\user\\default\\workflows\\minimax repaint.json`
为基准，构造 ComfyUI /prompt 可直接执行的 API prompt，并可导出改造后的 UI 工作流 JSON。

相对原工作流的改造（全部围绕「点选遮罩 + 提示词局部重绘 + 仅处理裁剪区 + 贴回原视频」）：
  1. 删除 SAM3 文本检测分支（CheckpointLoaderSimple / CLIPTextEncode / SAM3_VideoTrack /
     SAM3_TrackToMask / TrackPreview / DrawBBoxes / PreviewAnimation 等预览节点），
     替换为「Gradio 点选 → SAM2 双向跟踪生成的遮罩视频」输入：
       VHS_LoadVideo -> ImageToMask -> (可选 GrowMaskWithBlur) -> MVEx_MaskCleanup
  2. 删除写死在 PrimitiveStringMultiline 里的提示词，改为 MiniMaxH3ReferenceToVideo.prompt
     由 Gradio 输入框注入，控制遮罩区域的重绘内容。
  3. 保留原工作流的核心省显存链路：
       MVEx_SubjectCrop -> VAEEncode -> MVEx_MaskToLatentSpace -> SetLatentNoiseMask
       -> LTXVConcatAVLatent -> MiniMax H3 采样 -> VAEDecode -> MVEx_SubjectUncrop
     并把裁剪参数调整为「真省显存」默认：
       upscale_megapixels = 0（不再把小裁剪框强行放大到 0.5MP）
       prefer = "tightness"（裁剪框尽量小，而不是 stillness 的大框）
       crop_scale 可调（默认 1.35，围绕遮罩保留 17.5% 上下文）
  4. 视频在提交前统一归一到 24fps、17k+5 帧、带音轨（见 video_prep.py），
     与原工作流 ComfyMathExpression(duration*24 -> 17k+5) 的假设一致。
  5. 节点 ID 沿用原工作流，方便与 workflows/minimax_repaint_crop.json 对照排查。
"""
import json
import os
import random

DEFAULT_WORKFLOW = (
    r"E:\Ordrnary\ComfyUI-aki-v3\ComfyUI\user\default\workflows\minimax repaint.json"
)

# 从原工作流提取的基准参数（load_base_params 会用实际文件内容覆盖）
DEFAULT_BASE_PARAMS = {
    "unet_name": "10Eros_Max_h3_TURBO_ref2va_beta2.safetensors",
    "video_vae": r"MiniMax H3\minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": r"MiniMax H3\minimax_h3_audio_vae_fp32.safetensors",
    "clip_name": r"MiniMax H3\qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    "tiny_vae": "taeh3.safetensors",
    "ref_image_size": "match",
    "shift_video": 12.0,
    "shift_audio": 3.0,
    "attention": "comfy kitchen attention",
    "steps": 8,
    "scheduler": "simple",
    "denoise": 1.0,
    "sampler_name": "euler",
    "preview_fps": 12,
    "preview_jpeg_quality": 80,
    "preview_max_resolution": 1024,
    # 裁剪参数：原工作流为 1.75 / firm / stillness / 0.5MP，
    # 这里保留读取值，但 UI 默认值（settings.json）使用更省显存的组合
    "crop_scale": 1.75,
    "crop_padding": "firm",
    "crop_prefer": "stillness",
    "crop_aspect_ratio": 0.0,
    "crop_seamless_loop": False,
    "crop_divisible_by": 32,
    "crop_upscale_megapixels": 0.5,
    "crop_resize_method": "auto",
    "mask_threshold": 0.3,
    "mask_method": "shrink_grow",
    "mask_shrink": 12,
    "mask_min_frames": 4,
    "mask_edge_grow": 16,
    "mask_to_latent_compression": "auto",
    "mask_spatial_method": "max",
    "mask_temporal_method": "max",
    "grow_spatial": 36,
    "grow_temporal": 1,
    "grow_temp_mode": "both",
    "uncrop_feather": 16,
    "uncrop_resize_method": "auto",
    "filename_prefix": "minimaxh3",
    "video_combine_format": "video/h264-mp4",
    "video_combine_crf": 19,
    "video_combine_pix_fmt": "yuv420p",
    "video_combine_save_metadata": True,
    "sam2_model": "sam2_hiera_base_plus.safetensors",
}

# 每个节点的输出槽数，用于 validate_prompt 校验连线合法性
NODE_OUTPUT_SLOTS = {
    "VHS_LoadVideo": 4,
    "VHS_LoadVideoPath": 4,
    "ImageResizeKJv2": 4,
    "ImageToMask": 1,
    "GrowMaskWithBlur": 1,
    "MVEx_MaskCleanup": 1,
    "MVEx_SubjectCrop": 4,
    "MVEx_MaskToLatentSpace": 1,
    "MVEx_SubjectUncrop": 1,
    "VAEEncode": 1,
    "VAEEncodeAudio": 1,
    "VAEDecode": 1,
    "VAEDecodeAudio": 1,
    "SolidMask": 1,
    "SetLatentNoiseMask": 1,
    "LTXVConcatAVLatent": 1,
    "VAELoader": 1,
    "CLIPLoader": 1,
    "UNETLoader": 1,
    "CheckpointLoaderSimple": 3,
    "CLIPTextEncode": 1,
    "SAM3_VideoTrack": 1,
    "SAM3_TrackToMask": 1,
    "MiniMaxH3ReferenceToVideo": 2,
    "MiniMaxH3SigmaShift": 1,
    "ModelAttentionBackend": 1,
    "ModelPreviewOverrideKJ": 1,
    "BasicGuider": 1,
    "RandomNoise": 1,
    "KSamplerSelect": 1,
    "BasicScheduler": 1,
    "SamplerCustomAdvanced": 2,
    "VHS_VideoCombine": 1,
    "DownloadAndLoadSAM2Model": 1,
    "Sam2VideoSegmentationAddPoints": 2,
    "Sam2VideoSegmentation": 1,
    "MaskToImage": 1,
    "UpscaleModelLoader": 1,
    "ImageUpscaleWithModel": 1,
    "LayerUtility: ImageScaleByAspectRatio V2": 1,
}


def load_base_params(workflow_path=DEFAULT_WORKFLOW):
    """从 minimax repaint.json 读取节点参数，返回覆盖 DEFAULT_BASE_PARAMS 的字典。"""
    params = dict(DEFAULT_BASE_PARAMS)
    if not workflow_path or not os.path.isfile(workflow_path):
        return params
    with open(workflow_path, "r", encoding="utf-8") as f:
        wf = json.load(f)
    nodes = {str(n.get("id")): n for n in wf.get("nodes", [])}

    def wv(nid, idx, default=None):
        n = nodes.get(str(nid))
        if not n:
            return default
        v = n.get("widgets_values")
        if isinstance(v, dict):
            return v
        if isinstance(v, list) and idx < len(v):
            return v[idx]
        return default

    def setv(key, nid, idx):
        val = wv(nid, idx)
        if val is not None:
            params[key] = val

    setv("unet_name", "30", 0)
    setv("video_vae", "3", 0)
    setv("audio_vae", "4", 0)
    setv("clip_name", "15", 0)
    setv("tiny_vae", "12", 5)
    setv("shift_video", "38", 0)
    setv("shift_audio", "38", 1)
    setv("attention", "37", 0)
    setv("steps", "24", 1)
    setv("scheduler", "24", 0)
    setv("denoise", "24", 2)
    setv("sampler_name", "18", 0)
    setv("preview_max_resolution", "12", 0)
    setv("preview_jpeg_quality", "12", 1)
    setv("preview_fps", "12", 4)
    setv("crop_scale", "60", 1)
    setv("crop_padding", "60", 2)
    setv("crop_prefer", "60", 3)
    setv("crop_aspect_ratio", "60", 4)
    setv("crop_seamless_loop", "60", 5)
    setv("crop_divisible_by", "60", 6)
    setv("crop_upscale_megapixels", "60", 7)
    setv("crop_resize_method", "60", 8)
    setv("mask_threshold", "56", 0)
    setv("mask_method", "56", 1)
    setv("mask_shrink", "56", 2)
    setv("mask_min_frames", "56", 3)
    setv("mask_edge_grow", "56", 4)
    setv("mask_to_latent_compression", "85", 0)
    setv("mask_spatial_method", "85", 1)
    setv("mask_temporal_method", "85", 2)
    setv("grow_spatial", "85", 3)
    setv("grow_temporal", "85", 4)
    setv("grow_temp_mode", "85", 5)
    setv("uncrop_feather", "95", 0)
    setv("uncrop_resize_method", "95", 1)
    # VHS_VideoCombine 的 widgets_values 是 dict
    vc = wv("42", 0)
    if isinstance(vc, dict):
        for k, pk in (("filename_prefix", "filename_prefix"),
                      ("format", "video_combine_format"),
                      ("crf", "video_combine_crf"),
                      ("pix_fmt", "video_combine_pix_fmt"),
                      ("save_metadata", "video_combine_save_metadata")):
            if k in vc:
                params[pk] = vc[k]
    return params


def align_frames(n, base=5, step=17):
    """把帧数向上对齐到 MiniMax H3 要求的 17k+5（至少 5 帧），与源工作流
    ComfyMathExpression: max(5, round(a*24)) + (5 - (... % 17)) % 17 一致。"""
    n = max(1, int(n))
    if n <= base:
        return base
    return base + step * ((n - base + step - 1) // step)


def choose_resolution(w, h, max_side=768, multiple=32):
    """按原视频宽高比等比缩放，最长边不超过 max_side，并吸附到 multiple 的倍数。

    max_side <= 0 表示不缩小，仅把宽高吸附到 multiple 的倍数（例如 1280x720 -> 1280x704）。
    """
    w, h = max(1, int(w)), max(1, int(h))
    max_side = int(max_side)
    scale = min(1.0, max_side / float(max(w, h))) if max_side > 0 else 1.0
    tw, th = w * scale, h * scale
    rw = max(multiple, int(round(tw / multiple)) * multiple)
    rh = max(multiple, int(round(th / multiple)) * multiple)
    while max_side > 0 and max(rw, rh) > max_side and max(rw, rh) > multiple:
        if rw >= rh:
            rw -= multiple
        else:
            rh -= multiple
    return rw, rh


def _vhs_inputs(video, frame_load_cap=0):
    return {
        "video": video,
        "force_rate": 0,
        "custom_width": 0,
        "custom_height": 0,
        "frame_load_cap": int(frame_load_cap),
        "skip_first_frames": 0,
        "select_every_nth": 1,
        "format": "AnimateDiff",
    }


def build_mask_prompt(video_name, pos_points, neg_points, frame_index, fps, prefix,
                      sam2_model=None, num_frames=0, mask_grow=0):
    """阶段 1：用 Gradio 点选的正/负点在 ComfyUI 内执行 SAM2 双向跟踪，生成整段遮罩视频。

    video_name 必须是「已归一到 24fps / 17k+5 帧 / 处理分辨率」的预处理视频，
    因此输出 mask 视频的分辨率/帧数与阶段 2 严格一致。fps 固定 24（H3 训练帧率）。
    """
    pos_json = json.dumps([{"x": float(p[0]), "y": float(p[1])} for p in (pos_points or [])])
    neg_json = json.dumps([{"x": float(p[0]), "y": float(p[1])} for p in (neg_points or [])])
    fps = 24.0
    # SAM2 节点在 coordinates_negative="[]" 时会因 np.concatenate 维度不匹配报错，
    # 无负面点时必须省略该字段，走节点默认的 np.empty((0, 2)) 分支
    add_points_inputs = {
        "sam2_model": ["2", 0],
        "coordinates_positive": pos_json,
        "frame_index": int(frame_index),
        "object_index": 0,
        "image": ["1", 0],
    }
    if neg_points:
        add_points_inputs["coordinates_negative"] = neg_json
    prompt = {
        "1": {"class_type": "VHS_LoadVideo", "inputs": _vhs_inputs(video_name, num_frames)},
        "2": {"class_type": "DownloadAndLoadSAM2Model", "inputs": {
            "model": sam2_model or DEFAULT_BASE_PARAMS["sam2_model"],
            "segmentor": "video", "device": "cuda", "precision": "fp16"}},
        "3": {"class_type": "Sam2VideoSegmentationAddPoints", "inputs": add_points_inputs},
        "4": {"class_type": "Sam2VideoSegmentation", "inputs": {
            "sam2_model": ["3", 0], "inference_state": ["3", 1], "keep_model_loaded": False}},
    }
    mask_source = ["4", 0]
    if int(mask_grow or 0) > 0:
        # 把 SAM2 跟踪出的遮罩向外扩张 mask_grow 像素，覆盖物体软边缘
        prompt["7"] = {"class_type": "GrowMaskWithBlur", "inputs": {
            "expand": int(mask_grow), "incremental_expandrate": 0.0,
            "tapered_corners": True, "flip_input": False, "blur_radius": 0.0,
            "lerp_alpha": 1.0, "decay_factor": 1.0, "fill_holes": False,
            "mask": ["4", 0]}}
        mask_source = ["7", 0]
    prompt["5"] = {"class_type": "MaskToImage", "inputs": {"mask": mask_source}}
    prompt["6"] = {"class_type": "VHS_VideoCombine", "inputs": {
        "images": ["5", 0], "frame_rate": fps, "loop_count": 0,
        "filename_prefix": prefix, "format": "video/h264-mp4",
        "pix_fmt": "yuv420p", "crf": 19, "save_metadata": False,
        "trim_to_audio": False, "pingpong": False, "save_output": True}}
    return prompt, "6"


def build_core_prompt(video_name, width, height, num_frames, fps, seed, prefix,
                      params, mask_source):
    """构造 MiniMax H3 局部重绘公共骨架（节点 ID 沿用 minimax repaint.json）。

    mask_source: 指向 MASK 的连线 [node_id, slot]，来自点选遮罩视频。
    """
    p = params
    W, H, N = int(width), int(height), int(num_frames)
    if seed is None or int(seed) < 0:
        seed = random.randint(0, 2 ** 63 - 1)

    prompt = {
        # 输入视频（已预处理到 W×H、N 帧 17k+5、24fps、带音轨）
        "43": {"class_type": "VHS_LoadVideo", "inputs": _vhs_inputs(video_name, N)},
        "46": {"class_type": "ImageResizeKJv2", "inputs": {
            "image": ["43", 0], "width": W, "height": H,
            "upscale_method": "nearest-exact", "keep_proportion": "crop",
            "pad_color": "0, 0, 0", "crop_position": "center",
            "divisible_by": 32, "device": "cpu"}},
        # 遮罩清理（原工作流参数）
        "56": {"class_type": "MVEx_MaskCleanup", "inputs": {
            "masks": mask_source,
            "threshold": p["mask_threshold"],
            "method": p["mask_method"],
            "method.shrink": p["mask_shrink"],
            "method.min_frames": p["mask_min_frames"],
            "edge_grow": p["mask_edge_grow"]}},
        # 主体裁剪 / 局部 latent 构造（仅对遮罩区域采样，显著降低显存）
        "60": {"class_type": "MVEx_SubjectCrop", "inputs": {
            "original_images": ["46", 0], "masks": ["56", 0],
            "mode": "tracked",
            "mode.crop_scale": float(p["crop_scale"]),
            "mode.padding": p["crop_padding"],
            "mode.prefer": p["crop_prefer"],
            "mode.aspect_ratio": float(p["crop_aspect_ratio"]),
            "mode.seamless_loop": bool(p["crop_seamless_loop"]),
            "divisible_by": int(p["crop_divisible_by"]),
            "upscale_megapixels": float(p["crop_upscale_megapixels"]),
            "resize_method": p["crop_resize_method"]}},
        "84": {"class_type": "VAEEncode", "inputs": {
            "pixels": ["60", 0], "vae": ["3", 0]}},
        "85": {"class_type": "MVEx_MaskToLatentSpace", "inputs": {
            "masks": ["60", 1],
            "compression": p["mask_to_latent_compression"],
            "spatial_method": p["mask_spatial_method"],
            "temporal_method": p["mask_temporal_method"],
            "grow_spatial": p["grow_spatial"],
            "grow_temporal": p["grow_temporal"],
            "grow_temp_mode": p["grow_temp_mode"],
            "vae": ["3", 0]}},
        "88": {"class_type": "SetLatentNoiseMask", "inputs": {
            "samples": ["84", 0], "mask": ["85", 0]}},
        "86": {"class_type": "VAEEncodeAudio", "inputs": {
            "audio": ["43", 2], "vae": ["4", 0]}},
        "89": {"class_type": "SolidMask", "inputs": {
            "value": 0.0, "width": 32, "height": 32}},
        "87": {"class_type": "SetLatentNoiseMask", "inputs": {
            "samples": ["86", 0], "mask": ["89", 0]}},
        "91": {"class_type": "LTXVConcatAVLatent", "inputs": {
            "video_latent": ["88", 0], "audio_latent": ["87", 0]}},
        # 模型加载
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": p["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": p["audio_vae"]}},
        "15": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": p["clip_name"], "type": "minimax", "device": "default"}},
        "30": {"class_type": "UNETLoader", "inputs": {
            "unet_name": p["unet_name"], "weight_dtype": "default"}},
        # 采样链路（原工作流参数）
        "38": {"class_type": "MiniMaxH3SigmaShift", "inputs": {
            "model": ["30", 0],
            "shift_video": float(p["shift_video"]),
            "shift_audio": float(p["shift_audio"])}},
        "37": {"class_type": "ModelAttentionBackend", "inputs": {
            "model": ["38", 0], "attention": p["attention"]}},
        "12": {"class_type": "ModelPreviewOverrideKJ", "inputs": {
            "model": ["37", 0],
            "max_resolution": p["preview_max_resolution"],
            "jpeg_quality": p["preview_jpeg_quality"],
            "suppress_default_preview": True,
            "preview_frames": N,
            "preview_fps": p["preview_fps"],
            "tiny_vae": p["tiny_vae"]}},
        "29": {"class_type": "BasicGuider", "inputs": {
            "model": ["12", 0], "conditioning": ["11", 0]}},
        "31": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "18": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": p["sampler_name"]}},
        "24": {"class_type": "BasicScheduler", "inputs": {
            "model": ["30", 0], "scheduler": p["scheduler"],
            "steps": int(p["steps"]), "denoise": float(p["denoise"])}},
        "21": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["31", 0], "guider": ["29", 0], "sampler": ["18", 0],
            "sigmas": ["24", 0], "latent_image": ["91", 0]}},
        # 解码 + 局部贴回原视频（羽化融合，保留遮罩外像素）
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["21", 1], "vae": ["3", 0]}},
        "8": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["21", 1], "vae": ["4", 0]}},
        "95": {"class_type": "MVEx_SubjectUncrop", "inputs": {
            "cropped_images": ["7", 0], "original_images": ["46", 0],
            "feather": p["uncrop_feather"], "resize_method": p["uncrop_resize_method"],
            "bboxes": ["60", 2],
            "cropped_masks": ["60", 1]}},
        "42": {"class_type": "VHS_VideoCombine", "inputs": {
            "images": ["95", 0],
            "frame_rate": float(fps or 24),
            "loop_count": 0,
            "filename_prefix": prefix,
            "format": p["video_combine_format"],
            "pingpong": False,
            "save_output": True,
            "audio": ["8", 0],
            "pix_fmt": p["video_combine_pix_fmt"],
            "crf": p["video_combine_crf"],
            "save_metadata": p["video_combine_save_metadata"],
            "trim_to_audio": False}},
    }
    return prompt


def build_repaint_prompt(video_name, mask_name, prompt_text, width, height,
                         num_frames, fps, seed, prefix,
                         params=None, steps=None, mask_grow=0,
                         upscale_model=None, orig_longest=None):
    """阶段 2：构造完整的 MiniMax H3 局部重绘 API prompt。

    video_name / mask_name 均为上传到 ComfyUI input 目录的文件名（避免绝对路径限制）。
    prompt_text 注入 MiniMaxH3ReferenceToVideo.prompt，控制遮罩区域重绘内容。
    """
    p = dict(DEFAULT_BASE_PARAMS)
    if params:
        p.update(params)
    if steps is not None:
        p["steps"] = int(steps)

    W, H, N = int(width), int(height), int(num_frames)
    extra = {
        # Gradio 点选 -> SAM2 跟踪生成的 mask 视频（黑白，白色=重绘区域）
        "200": {"class_type": "VHS_LoadVideo", "inputs": _vhs_inputs(mask_name, N)},
        "201": {"class_type": "ImageToMask", "inputs": {"image": ["200", 0], "channel": "red"}},
    }
    mask_source = ["201", 0]
    if int(mask_grow or 0) > 0:
        extra["202"] = {"class_type": "GrowMaskWithBlur", "inputs": {
            "expand": int(mask_grow), "incremental_expandrate": 0.0,
            "tapered_corners": True, "flip_input": False, "blur_radius": 0.0,
            "lerp_alpha": 1.0, "decay_factor": 1.0, "fill_holes": False,
            "mask": ["201", 0]}}
        mask_source = ["202", 0]

    prompt = build_core_prompt(video_name, W, H, N, fps, seed, prefix, p, mask_source)
    prompt.update(extra)
    # 可选 AI 超分（原旧项目链路保留为可选项，默认关闭以节省显存）
    if upscale_model:
        target_side = int(orig_longest or max(W, H))
        prompt["300"] = {"class_type": "UpscaleModelLoader",
                         "inputs": {"model_name": upscale_model}}
        prompt["301"] = {"class_type": "ImageUpscaleWithModel",
                         "inputs": {"upscale_model": ["300", 0], "image": ["95", 0]}}
        prompt["302"] = {"class_type": "LayerUtility: ImageScaleByAspectRatio V2", "inputs": {
            "aspect_ratio": "original", "proportional_width": 1, "proportional_height": 1,
            "fit": "letterbox", "method": "lanczos", "round_to_multiple": "16",
            "scale_to_side": "longest", "scale_to_length": target_side,
            "background_color": "#000000", "image": ["301", 0]}}
        prompt["42"]["inputs"]["images"] = ["302", 0]
    # 重绘提示词（用户输入的文本，控制遮罩区域内容）
    prompt["11"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["15", 0],
        "prompt": prompt_text or "",
        "width": W,
        "height": H,
        "length": N,
        "ref_image_size": p["ref_image_size"],
        "vae": ["3", 0],
        "audio_vae": ["4", 0],
    }}
    return prompt, "42"


def validate_prompt(prompt):
    """静态校验 API prompt：节点类型、引用存在性、输出槽位、循环依赖。
    返回 (ok, errors_list)。
    """
    errors = []
    if not isinstance(prompt, dict) or not prompt:
        return False, ["prompt 为空"]
    for nid, node in prompt.items():
        if not isinstance(node, dict) or not node.get("class_type"):
            errors.append(f"节点 {nid} 缺少 class_type")
        if not isinstance(node.get("inputs"), dict):
            errors.append(f"节点 {nid} 缺少 inputs")

    for nid, node in prompt.items():
        for k, v in node.get("inputs", {}).items():
            if (isinstance(v, list) and len(v) == 2
                    and isinstance(v[0], str) and isinstance(v[1], int)):
                src, slot = v
                if src not in prompt:
                    errors.append(f"节点 {nid}.{k} 引用不存在的节点 {src}")
                else:
                    max_slots = NODE_OUTPUT_SLOTS.get(prompt[src]["class_type"])
                    if max_slots is not None and (slot < 0 or slot >= max_slots):
                        errors.append(
                            f"节点 {nid}.{k} 引用 {src}:{slot} 越界"
                            f"（{prompt[src]['class_type']} 仅 {max_slots} 个输出）")

    color = {}

    def dfs(nid, stack):
        color[nid] = 1
        for v in prompt[nid].get("inputs", {}).values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] in prompt:
                if color.get(v[0]) == 1:
                    errors.append(f"检测到循环依赖: {' -> '.join(stack + [v[0]])}")
                elif color.get(v[0], 0) == 0:
                    dfs(v[0], stack + [v[0]])
        color[nid] = 2

    for nid in prompt:
        if color.get(nid, 0) == 0:
            dfs(nid, [nid])

    return len(errors) == 0, errors


# ----------------------------------------------------------------------------
# 导出改造后的 ComfyUI UI 工作流 JSON（与 API prompt 完全同构）
# ----------------------------------------------------------------------------
NODE_TITLES = {
    "43": "1. 加载预处理视频 (24fps / 17k+5 / 带音轨)",
    "46": "2. 统一处理分辨率",
    "200": "3. 加载点选遮罩视频 (SAM2)",
    "201": "4. 遮罩视频转 MASK",
    "202": "5. 额外膨胀 (可选)",
    "56": "6. 遮罩去噪清理",
    "60": "7. 仅裁剪遮罩区域 (省显存核心)",
    "84": "8. 裁剪画面 VAE 编码",
    "85": "9. 裁剪遮罩转 latent 空间",
    "88": "10. 设置局部噪声遮罩",
    "86": "11. 原音轨 VAE 编码",
    "89": "12. 音轨不重绘掩码",
    "87": "13. 音轨噪声遮罩",
    "91": "14. 拼接 AV Latent",
    "3": "15. 视频 VAE",
    "4": "16. 音频 VAE",
    "15": "17. Qwen3VL / MiniMax CLIP",
    "30": "18. MiniMax H3 TURBO 模型",
    "38": "19. Sigma Shift (12 / 3)",
    "37": "20. 注意力后端",
    "12": "21. 实时预览覆写",
    "11": "22. 重绘提示词 (Gradio 输入)",
    "29": "23. Basic Guider",
    "31": "24. 随机噪声",
    "18": "25. Euler 采样器",
    "24": "26. Simple 调度器",
    "21": "27. 采样 (仅裁剪 latent)",
    "7": "28. 裁剪画面解码",
    "8": "29. 音频解码",
    "95": "30. 裁剪结果羽化贴回原帧",
    "42": "31. 输出视频 (带音频)",
}


def prompt_to_ui_workflow(prompt, title_map=None, groups=None):
    """把 API prompt 转成可直接打开的 ComfyUI UI workflow JSON。"""
    title_map = title_map or NODE_TITLES
    # 按拓扑深度分列，保证连线从左到右可读
    depth = {}

    def get_depth(nid):
        if nid in depth:
            return depth[nid]
        depth[nid] = 0
        d = 0
        for v in prompt[nid].get("inputs", {}).values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] in prompt:
                d = max(d, get_depth(v[0]) + 1)
        depth[nid] = d
        return d

    for nid in prompt:
        get_depth(nid)

    columns = {}
    for nid, d in depth.items():
        columns.setdefault(d, []).append(nid)

    links = []
    link_id = 1
    nodes = []
    for d in sorted(columns):
        for row, nid in enumerate(sorted(columns[d], key=lambda x: int(x) if x.isdigit() else x)):
            node = prompt[nid]
            inputs = []
            for name, val in node.get("inputs", {}).items():
                inp = {"name": name, "type": "*", "link": None, "widget": {"name": name}}
                if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                    inp["type"] = "CONNECT"
                    inp["link"] = link_id
                    links.append([link_id, int(val[0]), val[1], int(nid), row, name])
                    link_id += 1
                else:
                    inp["widget"] = {"name": name}
                inputs.append(inp)
            # dict 形式 widgets_values 与输入名一一对应，避免动态组合控件顺序错位
            widgets_values = {k: val for k, val in node["inputs"].items()
                              if not (isinstance(val, list) and len(val) == 2
                                      and isinstance(val[0], str) and isinstance(val[1], int))}
            outputs = [{"name": f"OUT_{i}", "type": "*", "links": [], "slot_index": i}
                       for i in range(NODE_OUTPUT_SLOTS.get(node["class_type"], 1))]
            nodes.append({
                "id": int(nid),
                "type": node["class_type"],
                "pos": [80 + d * 300, 80 + row * 220],
                "size": [260, 120],
                "flags": {},
                "order": 0,
                "mode": 0,
                "inputs": inputs,
                "outputs": outputs,
                "title": title_map.get(nid, node["class_type"]),
                "widgets_values": widgets_values,
            })
    # 回填 outputs.links
    for l in links:
        src_id, src_slot, dst_id = l[1], l[2], l[3]
        for n in nodes:
            if n["id"] == src_id and src_slot < len(n["outputs"]):
                n["outputs"][src_slot]["links"].append(l[0])
                break
    return {
        "id": "minimax-repaint-crop",
        "revision": 0,
        "last_node_id": max(int(k) for k in prompt),
        "last_link_id": max([l[0] for l in links] or [0]),
        "nodes": nodes,
        "links": links,
        "groups": groups or [],
        "config": {},
        "extra": {"note": "由 MiniMaxRemoverGradio/workflow_adapter.py 基于 minimax repaint.json 改造导出"},
        "version": 0.4,
    }


def export_modified_workflow(out_path=None, base_workflow=DEFAULT_WORKFLOW,
                             params=None, width=768, height=768, num_frames=124,
                             prompt_text="", prefix="minimaxh3"):
    """导出改造后的 UI 工作流 JSON（可通过 out_path 写入 workflows/ 目录）。"""
    p = load_base_params(base_workflow)
    if params:
        p.update(params)
    # 导出模板默认使用省显存裁剪配置
    p.setdefault("crop_scale", 1.35)
    p.setdefault("crop_prefer", "tightness")
    p["crop_upscale_megapixels"] = 0.0
    example_prompt, _ = build_repaint_prompt(
        "prep_video.mp4", "mask_video.mp4", prompt_text,
        width, height, num_frames, 24.0, 734766084651515, prefix,
        params=p, steps=p["steps"], mask_grow=0)
    wf = prompt_to_ui_workflow(example_prompt)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(wf, f, ensure_ascii=False, indent=2)
    return wf
