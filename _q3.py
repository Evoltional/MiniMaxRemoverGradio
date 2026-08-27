import sys, os
sys.path.insert(0, 'E:/Ordrnary/ComfyUI-aki-v3/ComfyUI/MiniMaxRemoverGradio')
import video_remover_gradio as m
sys.stdout.write("START\n"); sys.stdout.flush()

m.client.upload_video = lambda p: "vid.mp4"
m.client.queue_prompt = lambda p: "pid1"
m.client._get_json = lambda ep: {"pid1": {"outputs": {"1": {"videos": [{"filename": "out.mp4", "subfolder": "", "type": "output"}]}}}}
m.client.get_output_videos = lambda o: [{"filename": "out.mp4", "subfolder": "", "type": "output"}]
def _dl(v, d):
    os.makedirs(d, exist_ok=True); p = os.path.join(d, v["filename"]); open(p, "wb").write(b"x"); return p
m.client.download_output = _dl
m._count_frames_ffprobe = lambda p: 10

_orig = m.build_removal_prompt
def _side(*a, **k):
    if len(m.G_QUEUE) == 1:
        m.G_QUEUE.append(make_task(3))
    return _orig(*a, **k)
m.build_removal_prompt = _side

def make_task(n):
    return {"video_path":"x","comfy_name":"vid.mp4","fps":24,"mask_abspath":"m.mp4","mask_filename":f"m{n}.mp4",
            "frame_index":0,"steps":6,"seed":1,"grow":20,"blocks_to_swap":40,"context_frames":81,
            "max_size":832,"orig_w":100,"orig_h":100,"orig_longest":100,"target_frames":6}

m.G_QUEUE.clear(); m.G_RUNNING = False
m.G_QUEUE.extend([make_task(1), make_task(2)])
log = m._Logger()
for _ in m._consume_loop(log, "sageattn", False, True, m.OUT_DIR, m.OUT_NAME, 0, 100):
    pass
sys.stdout.write("FINAL_QUEUE=%d\n" % len(m.G_QUEUE)); sys.stdout.flush()
sys.stdout.write("DONE\n"); sys.stdout.flush()
