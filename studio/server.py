"""MatAnyone 2 Fast Studio (FastAPI + SAM + Triton/Inductor compile + async dual NVENC).

Port of the inference optimisations from https://github.com/filliptm/matanyone-e-fast-studio
(written for MatAnyone-E) to MatAnyone 2. The model code in app/ is used unmodified.

  - torch.compile (Inductor/Triton) of the 9 heavy submodules, FP16 autocast, channels_last NHWC
  - F.interpolate(mode="area") routed to avg_pool2d so the compiled graphs have no breaks
  - one persistent GPU worker thread for all matting jobs (no per-job cuDNN/Inductor re-tuning)
  - threaded frame prefetch (pinned H2D), GPU-side compositing, async dual h264_nvenc encoders
  - on-demand transparent RGBA export (WebM VP9 alpha / ProRes 4444)
  - first-frame masking with SAM (vit_h, the checkpoint the Gradio demo already uses); the image
    embedding is computed once per video, so each click only runs the light mask decoder

Run from the app/ folder:  python ../studio/server.py [--port N]
Personal / non-commercial use (NTU S-Lab License 1.0, same as MatAnyone 2).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import gc
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from hydra.core.global_hydra import GlobalHydra
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image
from pydantic import BaseModel

from matanyone2.inference.inference_core import InferenceCore
from matanyone2.utils.device import get_default_device
from matanyone2.utils.download_util import load_file_from_url
from matanyone2.utils.get_default_model import get_matanyone2_model
from matanyone2.utils.inference_utils import gen_dilate, gen_erosion

STUDIO_DIR = Path(__file__).resolve().parent
LAUNCHER_DIR = STUDIO_DIR.parent
APP_DIR = LAUNCHER_DIR / "app"
WORK_DIR = LAUNCHER_DIR / "outputs" / "studio"
WORK_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = APP_DIR / "pretrained_models"
CKPT_URL = "https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth"
CKPT_PATH = CKPT_DIR / "matanyone2.pth"
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
SAM_PATH = CKPT_DIR / "sam_vit_h_4b8939.pth"
SAMPLE_DIR = APP_DIR / "hugging_face" / "test_sample"
SAMPLE_URL = "https://github.com/pq-yang/MatAnyone2/releases/download/media/test-sample-0-1080p.mp4"
FFMPEG = get_ffmpeg_exe()

COMPILED_MODULES = [
    "pixel_encoder", "mask_decoder", "mask_encoder",
    "pix_feat_proj", "key_proj", "object_transformer", "object_summarizer",
    "pixel_fuser", "temp_sparity",
]

_ORIG_INTERPOLATE = F.interpolate


def _interpolate_area_as_avgpool(
    input, size=None, scale_factor=None, mode="nearest",
    align_corners=None, recompute_scale_factor=None, antialias=False,
):
    # Inductor-friendly replacement for 4D "area" downsampling (same result, no graph break).
    if mode == "area" and input.dim() == 4 and not recompute_scale_factor:
        H, W = input.shape[-2:]
        if size is not None and scale_factor is None:
            h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
        elif scale_factor is not None and size is None:
            sh, sw = (scale_factor, scale_factor) if isinstance(scale_factor, (int, float)) else scale_factor
            h, w = int(H * sh), int(W * sw)
        else:
            h = w = 0
        if 0 < h <= H and 0 < w <= W and (H > h or W > w):
            if H % h == 0 and W % w == 0:
                return F.avg_pool2d(input, kernel_size=(H // h, W // w))
            x = F.adaptive_avg_pool2d(input, (H, w)) if W != w else input
            return F.adaptive_avg_pool2d(x, (h, w)) if H != h else x
    return _ORIG_INTERPOLATE(
        input, size=size, scale_factor=scale_factor, mode=mode,
        align_corners=align_corners, recompute_scale_factor=recompute_scale_factor, antialias=antialias,
    )


def _compile_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


def _nvenc_available() -> bool:
    try:
        r = subprocess.run(
            [FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=s=256x256", "-frames:v", "2",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, timeout=30,
        )
        return r.returncode == 0
    except Exception:
        return False


DEVICE = get_default_device()
IS_CUDA = DEVICE.type == "cuda"
CAN_COMPILE = _compile_available()
HAS_NVENC = _nvenc_available()
_GPU_LOCK = threading.Lock()
_MODELS: dict[str, Any] = {"matanyone": None, "compiled": False, "sam": None, "sam_sid": None}
_SESSIONS: dict[str, dict[str, Any]] = {}
_JOBS: dict[str, dict[str, Any]] = {}
_MATTE_QUEUE: queue.Queue = queue.Queue()
_MATTE_WORKER_STARTED = False
_MATTE_WORKER_LOCK = threading.Lock()


def _matte_worker_loop() -> None:
    # All matting runs on this one thread: cuDNN autotune and Inductor state stay warm between jobs.
    while True:
        jid, req = _MATTE_QUEUE.get()
        try:
            _run_matting_job(jid, req)
        finally:
            _MATTE_QUEUE.task_done()


def _ensure_matte_worker() -> None:
    global _MATTE_WORKER_STARTED
    with _MATTE_WORKER_LOCK:
        if not _MATTE_WORKER_STARTED:
            threading.Thread(target=_matte_worker_loop, name="matanyone-gpu-worker", daemon=True).start()
            _MATTE_WORKER_STARTED = True


app = FastAPI(title="MatAnyone 2 Fast Studio")


def _free_cuda() -> None:
    gc.collect()
    if IS_CUDA:
        torch.cuda.empty_cache()


def get_matanyone(use_compile: bool = True):
    use_compile = use_compile and CAN_COMPILE
    if _MODELS["matanyone"] is not None and _MODELS["compiled"] == use_compile:
        return _MODELS["matanyone"]
    if _MODELS["matanyone"] is not None:
        _MODELS["matanyone"] = None
        torch._dynamo.reset()
        _free_cuda()

    if not CKPT_PATH.is_file():
        load_file_from_url(CKPT_URL, str(CKPT_DIR))
    GlobalHydra.instance().clear()
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    model = get_matanyone2_model(str(CKPT_PATH), DEVICE)
    if IS_CUDA:
        model = model.to(memory_format=torch.channels_last)
    if use_compile:
        F.interpolate = _interpolate_area_as_avgpool
        for name in COMPILED_MODULES:
            setattr(model, name, torch.compile(getattr(model, name), mode="default", dynamic=False))
    else:
        F.interpolate = _ORIG_INTERPOLATE
    _MODELS["matanyone"] = model
    _MODELS["compiled"] = use_compile
    return model


def get_sam():
    if _MODELS["sam"] is None:
        from segment_anything import SamPredictor, sam_model_registry
        if not SAM_PATH.is_file():
            load_file_from_url(SAM_URL, str(CKPT_DIR))
        sam = sam_model_registry["vit_h"](checkpoint=str(SAM_PATH)).to(DEVICE).eval()
        _MODELS["sam"] = SamPredictor(sam)
        _MODELS["sam_sid"] = None
    return _MODELS["sam"]


def _sam_for_session(sid: str):
    """Returns the SAM predictor holding the embedding of this session's first frame."""
    predictor = get_sam()
    if _MODELS["sam_sid"] != sid:
        frame0 = np.array(Image.open(Path(_SESSIONS[sid]["dir"]) / "frame0.png").convert("RGB"))
        predictor.set_image(frame0)
        _MODELS["sam_sid"] = sid
    return predictor


def _has_audio(video_path: Path) -> bool:
    try:
        r = subprocess.run([FFMPEG, "-i", str(video_path)], capture_output=True, text=True)
        return "Audio:" in r.stderr
    except Exception:
        return False


def _register_video(video_path: Path, display_name: str) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    ok, bgr = cap.read()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not ok or bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode first frame from video.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    sdir = WORK_DIR / sid
    sdir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(sdir / "frame0.png")

    meta = {
        "session_id": sid,
        "name": display_name,
        "video_path": str(video_path),
        "dir": str(sdir),
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "frames": total,
        "duration": round(total / max(fps, 1e-3), 2),
        "frame0_url": f"/api/session/{sid}/frame0.png",
        "video_url": f"/api/session/{sid}/source",
        "mask_path": None,
        "last_alpha_path": None,
        "last_size": None,
    }
    _SESSIONS[sid] = meta

    # Embed the first frame now so that clicks only run the SAM decoder.
    with _GPU_LOCK, torch.inference_mode():
        _sam_for_session(sid)

    return {k: v for k, v in meta.items() if k not in ("video_path", "dir", "mask_path", "last_alpha_path", "last_size")}


class PointItem(BaseModel):
    x: float
    y: float
    label: int


class MaskRequest(BaseModel):
    session_id: str
    points: list[PointItem]


class MatteRequest(BaseModel):
    session_id: str
    profile: str = "lossless"  # "lossless" | "turbo" | "ultra720"
    use_compile: bool = True
    max_size: int = 0
    n_warmup: int = 10
    r_erode: int = 10
    r_dilate: int = 10
    use_nvenc: bool = True


class ExportRgbaRequest(BaseModel):
    session_id: str
    rgba_format: str = "webm"  # "webm" or "prores"


@app.get("/", response_class=HTMLResponse)
def index():
    return (STUDIO_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict[str, Any]:
    alloc = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2) if IS_CUDA else 0.0
    total = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1) if IS_CUDA else 0.0
    return {
        "ok": True,
        "gpu": torch.cuda.get_device_name(0) if IS_CUDA else DEVICE.type.upper(),
        "vram_allocated_gb": alloc,
        "vram_total_gb": total,
        "sam_loaded": _MODELS["sam"] is not None,
        "matanyone_loaded": _MODELS["matanyone"] is not None,
        "compiled": _MODELS["compiled"],
        "can_compile": CAN_COMPILE,
        "has_nvenc": HAS_NVENC,
        "has_sample": True,
    }


@app.post("/api/unload")
def unload() -> dict[str, Any]:
    with _GPU_LOCK:
        _MODELS.update(matanyone=None, compiled=False, sam=None, sam_sid=None)
        torch._dynamo.reset()
        _free_cuda()
    return status()


@app.post("/api/upload")
def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    name = Path(file.filename or "clip.mp4").name
    suffix = Path(name).suffix or ".mp4"
    dst = WORK_DIR / "uploads" / f"{uuid.uuid4().hex[:10]}{suffix}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return _register_video(dst, name)


@app.post("/api/sample")
def load_sample() -> dict[str, Any]:
    sample = SAMPLE_DIR / "test-sample-0-1080p.mp4"
    if not sample.is_file():
        load_file_from_url(SAMPLE_URL, str(SAMPLE_DIR))
    return _register_video(sample, sample.name)


def _session(sid: str) -> dict[str, Any]:
    sess = _SESSIONS.get(sid)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess


@app.get("/api/session/{sid}/frame0.png")
def get_frame0(sid: str):
    return FileResponse(Path(_session(sid)["dir"]) / "frame0.png", media_type="image/png")


@app.get("/api/session/{sid}/source")
def get_source_video(sid: str):
    return FileResponse(Path(_session(sid)["video_path"]))


@app.get("/api/session/{sid}/mask_overlay.png")
def get_mask_overlay(sid: str):
    p = Path(_session(sid)["dir"]) / "mask_overlay.png"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Mask not generated yet")
    return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/session/{sid}/out/{filename}")
def get_output_file(sid: str, filename: str):
    target = Path(_session(sid)["dir"]) / Path(filename).name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(target, filename=target.name)


@app.post("/api/mask")
def predict_mask(req: MaskRequest) -> dict[str, Any]:
    sess = _session(req.session_id)
    if not req.points:
        sess["mask_path"] = None
        return {"ok": True, "has_mask": False, "ms": 0.0, "fg_pct": 0.0}

    coords = np.array([[p.x, p.y] for p in req.points], dtype=np.float32)
    labels = np.array([int(p.label) for p in req.points], dtype=np.int32)
    t0 = time.perf_counter()
    with _GPU_LOCK, torch.inference_mode():
        predictor = _sam_for_session(req.session_id)
        # Same two-pass prompting as the Gradio demo: points, then points + the best low-res logit.
        masks, scores, logits = predictor.predict(point_coords=coords, point_labels=labels, multimask_output=True)
        best = int(np.argmax(scores))
        if labels.min() == 0 or len(labels) > 1:
            masks, scores, logits = predictor.predict(point_coords=coords, point_labels=labels,
                                                      mask_input=logits[best][None], multimask_output=True)
            best = int(np.argmax(scores))
        mask_bin = masks[best].astype(np.uint8) * 255
    ms = (time.perf_counter() - t0) * 1000.0

    sdir = Path(sess["dir"])
    mask_path = sdir / "mask.png"
    Image.fromarray(mask_bin).save(mask_path)
    sess["mask_path"] = str(mask_path)

    h, w = mask_bin.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    m = mask_bin > 127
    overlay[m] = [16, 232, 138, 115]
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (64, 255, 175, 245), 2)
    Image.fromarray(overlay, mode="RGBA").save(sdir / "mask_overlay.png")

    return {
        "ok": True,
        "has_mask": True,
        "ms": round(ms, 1),
        "fg_pct": round(float(m.mean() * 100.0), 1),
        "overlay_url": f"/api/session/{req.session_id}/mask_overlay.png?t={int(time.time() * 1000)}",
    }


def _open_encoder(out_path: Path, w: int, h: int, fps: float, pix_in: str, vcodec: list[str], audio_src: Path | None) -> subprocess.Popen:
    cmd = [
        FFMPEG, "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", pix_in,
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0",
    ]
    if audio_src is not None:
        cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"]
    else:
        cmd += ["-map", "0:v:0", "-an"]
    cmd += vcodec + [str(out_path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _run_matting_job(job_id: str, req: MatteRequest) -> None:
    job = _JOBS[job_id]
    sess = _SESSIONS[req.session_id]
    sdir = Path(sess["dir"])
    video_path = Path(sess["video_path"])
    mask_path = Path(sess["mask_path"])
    use_compile = req.use_compile and CAN_COMPILE
    use_nvenc = req.use_nvenc and HAS_NVENC

    try:
        job.update(status="running", stage="loading",
                   message="Loading MatAnyone 2" + (" (Inductor FP16 NHWC)..." if use_compile else " (eager)..."))
        with _GPU_LOCK, torch.inference_mode():
            model = get_matanyone(use_compile=use_compile)
            cfg = copy.deepcopy(model.cfg)
            n_warmup = req.n_warmup
            max_size = req.max_size
            if req.profile == "turbo":
                cfg.mem_every = 15
                cfg.top_k = 16
                n_warmup = min(n_warmup, 4)
            elif req.profile == "ultra720":
                cfg.mem_every = 10
                cfg.top_k = 20
                max_size = 720 if max_size == 0 else min(max_size, 720)
                n_warmup = min(n_warmup, 4)

            if IS_CUDA:
                torch.cuda.reset_peak_memory_stats(DEVICE)
            processor = InferenceCore(model, cfg=cfg)

            cap0 = cv2.VideoCapture(str(video_path))
            fps = float(cap0.get(cv2.CAP_PROP_FPS) or 24.0)
            orig_len = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ok, first_bgr = cap0.read()
            cap0.release()
            if not ok or first_bgr is None:
                raise RuntimeError("Could not read first frame")
            h, w = first_bgr.shape[:2]

            new_h, new_w = h, w
            if max_size > 0 and min(h, w) > max_size:
                scale = max_size / float(min(h, w))
                new_h = int(round(h * scale / 2.0) * 2)
                new_w = int(round(w * scale / 2.0) * 2)
            new_h, new_w = (new_h // 2) * 2, (new_w // 2) * 2  # yuv420p needs even sizes

            mask_np = np.array(Image.open(mask_path).convert("L"))
            if req.r_dilate > 0:
                mask_np = gen_dilate(mask_np, req.r_dilate, req.r_dilate)
            if req.r_erode > 0:
                mask_np = gen_erosion(mask_np, req.r_erode, req.r_erode)
            mask_t = torch.from_numpy(mask_np).float().to(DEVICE)
            if mask_t.shape[-2:] != (new_h, new_w):
                mask_t = F.interpolate(mask_t.unsqueeze(0).unsqueeze(0), size=(new_h, new_w), mode="nearest")[0, 0]

            stamp = time.strftime("%H%M%S")
            alpha_path = sdir / f"alpha_{stamp}.mp4"
            green_path = sdir / f"greenscreen_{stamp}.mp4"
            audio_src = video_path if _has_audio(video_path) else None

            h264_args = (
                ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
                if use_nvenc
                else ["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            )
            p_alpha = _open_encoder(alpha_path, new_w, new_h, fps, "rgb24", h264_args, None)
            p_green = _open_encoder(green_path, new_w, new_h, fps, "rgb24", h264_args, audio_src)

            bgr_green = torch.tensor([120.0 / 255.0, 1.0, 155.0 / 255.0], device=DEVICE, dtype=torch.float32).view(3, 1, 1)
            sync = torch.cuda.synchronize if IS_CUDA else (lambda: None)

            read_q: queue.Queue = queue.Queue(maxsize=8)
            write_q: queue.Queue = queue.Queue(maxsize=12)
            stop = threading.Event()

            def reader_thread():
                cap = cv2.VideoCapture(str(video_path))
                while not stop.is_set():
                    ok_f, frame = cap.read()
                    if not ok_f or frame is None:
                        break
                    read_q.put(frame)
                cap.release()
                read_q.put(None)

            def writer_thread():
                while True:
                    item = write_q.get()
                    if item is None:
                        break
                    a_b, g_b = item
                    p_alpha.stdin.write(a_b)
                    p_green.stdin.write(g_b)

            def prep_frame(bgr_arr: np.ndarray) -> torch.Tensor:
                rgb = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2RGB)
                if rgb.shape[0] != new_h or rgb.shape[1] != new_w:
                    rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
                t = torch.from_numpy(rgb)
                if IS_CUDA:
                    t = t.pin_memory().to(DEVICE, non_blocking=True)
                else:
                    t = t.to(DEVICE)
                return t.permute(2, 0, 1).float().div_(255.0)

            t_all0 = time.perf_counter()
            rt = threading.Thread(target=reader_thread, daemon=True)
            wt = threading.Thread(target=writer_thread, daemon=True)
            rt.start()
            wt.start()

            step_ms: list[float] = []
            frame_idx = 0

            try:
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=IS_CUDA):
                    f0 = read_q.get()
                    if f0 is None:
                        raise RuntimeError("Could not read frames from video")
                    img0 = prep_frame(f0)
                    job.update(stage="warmup", message=f"Warming up ({n_warmup} steps"
                               + ("; first run compiles Triton kernels, ~1-2 min)..." if use_compile else ")..."))
                    processor.step(img0, mask_t, objects=[1])
                    for _ in range(max(1, n_warmup)):
                        out0 = processor.step(img0, first_frame_pred=True)

                    pred = processor.output_prob_to_mask(out0)
                    cur_img = img0
                    while True:
                        pha = pred.float().clamp_(0.0, 1.0).unsqueeze(0)
                        com_u8 = (cur_img * pha + bgr_green * (1.0 - pha)).mul_(255.0).round_().clamp_(0, 255).to(torch.uint8)
                        pha_u8 = pha.mul(255.0).round_().clamp_(0, 255).to(torch.uint8)
                        alpha_rgb = pha_u8.expand(3, -1, -1)

                        write_q.put((
                            alpha_rgb.permute(1, 2, 0).contiguous().cpu().numpy().tobytes(),
                            com_u8.permute(1, 2, 0).contiguous().cpu().numpy().tobytes(),
                        ))
                        frame_idx += 1
                        if frame_idx % 4 == 0 or frame_idx == orig_len:
                            steady = step_ms[8:] if len(step_ms) > 12 else step_ms
                            med = float(np.median(steady)) if steady else 0.0
                            live_fps = (1000.0 / med) if med > 0 else 0.0
                            job.update(
                                stage="matting",
                                frame=frame_idx,
                                total_frames=max(orig_len, frame_idx),
                                progress=round(min(0.96, frame_idx / max(orig_len, 1)), 3),
                                live_fps=round(live_fps, 1),
                                ms_per_frame=round(med, 1),
                                message=f"Matting frame {frame_idx}/{max(orig_len, frame_idx)} ({live_fps:.1f} FPS)",
                            )

                        nxt = read_q.get()
                        if nxt is None:
                            break
                        cur_img = prep_frame(nxt)
                        sync()
                        ts = time.perf_counter()
                        out_prob = processor.step(cur_img)
                        pred = processor.output_prob_to_mask(out_prob)
                        sync()
                        step_ms.append((time.perf_counter() - ts) * 1000.0)
            finally:
                stop.set()
                # Drain the reader so it can exit even if it is blocked on a full queue.
                while rt.is_alive():
                    try:
                        read_q.get(timeout=0.1)
                    except queue.Empty:
                        pass
                write_q.put(None)
                wt.join()
                job.update(stage="encoding", progress=0.98, message="Finalizing video streams...")
                for p in (p_alpha, p_green):
                    try:
                        if p.stdin:
                            p.stdin.close()
                        p.wait(timeout=120)
                    except Exception:
                        p.kill()

            wall_s = round(time.perf_counter() - t_all0, 2)
            steady = step_ms[8:] if len(step_ms) > 12 else step_ms
            med_ms = round(float(np.median(steady)), 2) if steady else 0.0
            fps_model = round(1000.0 / med_ms, 1) if med_ms > 0 else 0.0
            e2e_fps = round(frame_idx / max(wall_s, 1e-3), 1)
            peak_vram = round(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3), 2) if IS_CUDA else 0.0

            sess["last_alpha_path"] = str(alpha_path)
            sess["last_size"] = (new_w, new_h)

            print(f"[studio] {sess['name']}: {frame_idx} frames {new_w}x{new_h} in {wall_s}s "
                  f"({e2e_fps} E2E FPS, {fps_model} model FPS, {peak_vram} GB peak VRAM, "
                  f"compile={use_compile}, nvenc={use_nvenc}, profile={req.profile})", flush=True)
            job.update(
                status="complete",
                stage="complete",
                progress=1.0,
                message=f"Done in {wall_s}s ({e2e_fps} E2E FPS · {fps_model} model FPS · {med_ms} ms/f · {peak_vram} GB VRAM)",
                metrics={
                    "frames": frame_idx,
                    "width": new_w,
                    "height": new_h,
                    "wall_s": wall_s,
                    "median_ms": med_ms,
                    "fps": fps_model,
                    "e2e_fps": e2e_fps,
                    "peak_vram_gb": peak_vram,
                    "compiled": use_compile,
                    "nvenc": use_nvenc,
                    "profile": req.profile,
                },
                outputs={
                    "alpha_url": f"/api/session/{req.session_id}/out/{alpha_path.name}",
                    "green_url": f"/api/session/{req.session_id}/out/{green_path.name}",
                    "alpha_name": alpha_path.name,
                    "green_name": green_path.name,
                    "folder": str(sdir),
                },
            )
    except Exception as exc:
        import traceback
        traceback.print_exc()
        job.update(status="failed", stage="error", error=f"{type(exc).__name__}: {exc}", message=f"Error: {exc}")


@app.post("/api/export_rgba")
def export_rgba(req: ExportRgbaRequest) -> dict[str, Any]:
    """Transparent export: source video + computed alpha matte merged by ffmpeg (alphamerge)."""
    sess = _SESSIONS.get(req.session_id)
    if not sess or not sess.get("last_alpha_path"):
        raise HTTPException(status_code=400, detail="Run MatAnyone 2 first before exporting RGBA.")
    sdir = Path(sess["dir"])
    video_path = Path(sess["video_path"])
    alpha_path = Path(sess["last_alpha_path"])
    w, h = sess["last_size"]
    use_prores = req.rgba_format == "prores"
    stamp = time.strftime("%H%M%S")
    out_path = sdir / (f"rgba_{stamp}.mov" if use_prores else f"rgba_{stamp}.webm")

    t0 = time.perf_counter()
    fc = f"[0:v]scale={w}:{h}:flags=area,format=rgba[fg];[1:v]format=gray[a];[fg][a]alphamerge[out]"
    cmd = [FFMPEG, "-v", "error", "-y", "-i", str(video_path), "-i", str(alpha_path),
           "-filter_complex", fc, "-map", "[out]"]
    if _has_audio(video_path):
        cmd += ["-map", "0:a:0?", "-c:a", "aac" if use_prores else "libopus", "-shortest"]
    else:
        cmd += ["-an"]
    if use_prores:
        cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]
    else:
        cmd += ["-c:v", "libvpx-vp9", "-auto-alt-ref", "0", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "24",
                "-deadline", "realtime", "-cpu-used", "6", "-row-mt", "1"]
    cmd.append(str(out_path))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise HTTPException(status_code=500, detail=f"ffmpeg failed: {r.stderr.strip()[-400:]}")
    return {
        "ok": True,
        "rgba_url": f"/api/session/{req.session_id}/out/{out_path.name}",
        "rgba_name": out_path.name,
        "rgba_playable": not use_prores,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@app.post("/api/matte")
def start_matte(req: MatteRequest) -> dict[str, Any]:
    sess = _session(req.session_id)
    if not sess.get("mask_path") or not Path(sess["mask_path"]).is_file():
        raise HTTPException(status_code=400, detail="Click on the subject on frame 1 first to generate a mask.")
    jid = uuid.uuid4().hex[:12]
    _JOBS[jid] = {
        "job_id": jid,
        "status": "queued",
        "stage": "queued",
        "progress": 0.0,
        "frame": 0,
        "total_frames": sess["frames"],
        "message": "Starting...",
    }
    _ensure_matte_worker()
    _MATTE_QUEUE.put((jid, req))
    return _JOBS[jid]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str):
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail="Job not found")

    async def gen():
        last = None
        while True:
            cur = dict(_JOBS[job_id])
            blob = json.dumps(cur)
            if blob != last:
                yield f"data: {blob}\n\n"
                last = blob
            if cur["status"] in ("complete", "failed"):
                break
            await asyncio.sleep(0.15)

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("MATANYONE_PORT", "7865")))
    args = parser.parse_args()
    print(f"[studio] device={DEVICE} compile={'on' if CAN_COMPILE else 'unavailable'} "
          f"nvenc={'on' if HAS_NVENC else 'unavailable (libx264)'}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
