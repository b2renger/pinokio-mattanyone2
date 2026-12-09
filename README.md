# MatAnyone 2 (Pinokio launcher)

One-click launcher for [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) — *Scaling Video Matting via a Learned Quality Evaluator* (CVPR 2026).

MatAnyone 2 is a human video matting model: it separates people from the background in a video (or a single image) and produces a clean foreground video plus an alpha matte, keeping fine details such as hair. The bundled web demo uses Segment Anything (SAM) so you only need a few clicks on the first frame to choose who to keep. The original MatAnyone (v1) model can also be selected in the UI.

## What the launcher does

| Button | Script | What it does |
|---|---|---|
| Install | `install.js` | Clones the repo into `app/`, creates the `app/env` virtual environment, installs `matanyone2` (editable) + the gradio demo requirements, then installs the right PyTorch build for your GPU plus Triton (`torch.js`, used by the Fast Studio's `torch.compile`). |
| Start | `start.js` | Launches the gradio demo on `127.0.0.1` (local only) and shows an **Open Web UI** button. |
| Start Fast Studio | `start_studio.js` | Launches the **Fast Studio** (`studio/server.py` + `studio/index.html`): a faster video-only UI using the same MatAnyone 2 model. See below. |
| Update | `update.js` | `git pull` for the launcher and the app, then refreshes the Python dependencies. |
| Reset | `reset.js` | Deletes `app/` (code, venv **and downloaded models**) so you can reinstall from scratch. |
| Delete Gradio Cache | `delete-cache.js` | Removes temporary upload/result files gradio keeps in `cache/GRADIO_TEMP_DIR`. |

Notes:

- **First start is slow**: the demo downloads its checkpoints into `app/pretrained_models` (SAM `vit_h` ≈ 2.4 GB, `matanyone.pth`, `matanyone2.pth`) plus a few sample videos. Later starts are fast.
- The upstream demo calls `demo.launch(share=True)`, which would open a public `*.gradio.live` link to your computer. The launcher runs it through `launch.py`, which forces `share=False`, injects `zoom.js` (zoom/pan on the mask frame) and otherwise runs the upstream `app.py` unchanged.
- An NVIDIA GPU is strongly recommended. Apple Silicon (MPS) and CPU work but are much slower.

## How to use

1. Click **Install**, wait for it to finish.
2. Click **Start**, wait for the models to download the first time, then click **Open Web UI**.
3. In the **Video** tab (or **Image** tab):
   1. Upload a video and click **Load Video**.
   2. Click on the person in the first frame to add positive points (switch to *Negative* to exclude areas). Click **Add Mask** for each target; add several masks for multiple people.
      - **Subject not in the first frame?** Drag the **Start Frame** slider (under the video) to a frame where the person is visible, then click on them there. Matting starts at that frame, so the frames before it are left out of the result. To keep the full length, use the Fast Studio instead (see below).
      - **Zoom for precise points** (launcher addition): use the mouse wheel over the frame to zoom around the cursor (up to 1600%), drag to pan while zoomed, and click to place points as usual. The **− / + / Fit** controls in the bottom-right corner of the frame do the same. Zoom is kept while you add points and resets when a new video/image is loaded.
   3. Click **Video Matting**. The foreground and alpha videos appear on the right and can be downloaded.
4. Results are also written to `app/hugging_face/results/` (`<name>_fg.mp4`, `<name>_alpha.mp4`).

## Fast Studio (optimised video matting)

**Start Fast Studio** opens a second web UI that ports the inference optimisations of
[filliptm/matanyone-e-fast-studio](https://github.com/filliptm/matanyone-e-fast-studio) (written for MatAnyone-E) to MatAnyone 2. The model code in `app/` is not modified:

- `torch.compile` (Inductor/Triton) of the 9 heavy submodules, FP16 autocast, `channels_last` (NHWC) layout, and `F.interpolate(mode="area")` swapped for an equivalent average pooling so the compiled graphs have no breaks.
- One persistent GPU worker thread for every job, so cuDNN/Inductor stay warm between runs.
- Frames are streamed instead of held in RAM. Decoding runs in a background thread, the green-screen composite is made on the GPU, and two `h264_nvenc` encoders write the alpha and green-screen videos in parallel. Without NVENC it falls back to `libx264`.
- On-demand transparent export: WebM VP9 with alpha (plays in the browser) or ProRes 4444 (`.mov`, for DaVinci/Premiere).
- Masking uses the SAM `vit_h` checkpoint that the Gradio demo already downloads. The mask frame is embedded once, so each click only runs the SAM decoder (~20–45 ms).
- **Mask on any frame.** If the person is not in the first frame (they walk in, or appear after a cut), drag the timeline under the image to a frame where they are fully visible (or step with **‹ ›**), then click on them there. **Frames Before the Mask Frame** decides what happens earlier in the clip:
  - **Track backwards** (default): MatAnyone 2 also runs from the mask frame back to frame 1, so a person who is partly visible while entering is matted too. If they are not in the shot at all, their alpha stays empty.
  - **Transparent**: earlier frames get an empty alpha and no model time. Use this after a hard cut, or if backward tracking picks up something you don't want.

  Outputs always keep the full length of the source, so they stay in sync with it and its audio. Frames before the mask frame are held in RAM while the backward pass runs (about 6 MB per 1080p frame). On long clips, cap the working resolution.
- Mouse-wheel zoom and drag-to-pan on the masking frame, the same as `zoom.js` in the Gradio demo.

MatAnyone-E's model changes (sparse memory propagation, depthwise decoder) are not included because they need MatAnyone-E's own weights.

Measured on an RTX 5090 with the 1080p sample (96 frames, 1920×1088), including decoding and encoding both output videos:

| Pipeline | Total time | Model speed | Alpha difference vs Gradio |
|---|---:|---:|---:|
| Gradio demo inference path (fp16 autocast, CPU compositing, imageio encode) | 22–32 s | – | reference |
| Fast Studio, eager | 6.4 s | 17 FPS | – |
| Fast Studio, compiled (warm) | **5.3 s** | **21.5 FPS** | 0.58×10⁻³ MAD |

Notes:

- **The first compiled run per resolution/profile takes ~1–2 min** because Triton kernels are compiled. Later runs are fast, and kernels are cached on disk across restarts. Pick **Eager** if you only need one quick run.
- Profiles: **Max Quality** uses the original MatAnyone 2 settings. **Turbo** writes to memory less often (`mem_every 15`, `top_k 16`, 4 warmup steps) and runs about 15% faster with a small quality cost (1.5×10⁻³ MAD). **Ultra Fast** processes at 720p (≈57 model FPS on the 1080p sample).
- Results go to `outputs/studio/<session>/`: `alpha_*.mp4`, `greenscreen_*.mp4`, `rgba_*.webm|mov`, plus the SAM `mask.png` and the chosen `anchor_<frame>.png`.
- Compile needs an NVIDIA GPU with Triton (installed by **Install**). If you installed before this was added, click **Install** again, or the Studio will run in eager mode. On other devices it runs eager, and with no NVENC it encodes with libx264.
- The Studio handles one target per video. Use the Gradio UI for images, several targets, or the MatAnyone v1 model.

### Fast Studio HTTP API

The Studio uses plain JSON endpoints (base URL = the **Open Web UI** URL):

```bash
B=http://127.0.0.1:<port>
curl -F "file=@clip.mp4" $B/api/upload                       # -> {"session_id": ...}
curl -X POST $B/api/anchor -H "Content-Type: application/json" \
  -d '{"session_id":"<sid>","frame":120}'                    # optional: mask on frame 120 (0-based) instead of frame 0
curl -X POST $B/api/mask -H "Content-Type: application/json" \
  -d '{"session_id":"<sid>","points":[{"x":960,"y":540,"label":1}]}'   # label 1 = include, 0 = exclude (pixel coords)
curl -X POST $B/api/matte -H "Content-Type: application/json" \
  -d '{"session_id":"<sid>","profile":"lossless","use_compile":true,"before_anchor":"track"}'  # "track" | "empty"; -> {"job_id": ...}
curl $B/api/jobs/<job_id>                                     # poll; "outputs" has the file URLs when complete
curl -X POST $B/api/export_rgba -H "Content-Type: application/json" -d '{"session_id":"<sid>","rgba_format":"webm"}'
```

```python
import requests, time
B = "http://127.0.0.1:<port>"
sid = requests.post(f"{B}/api/upload", files={"file": open("clip.mp4", "rb")}).json()["session_id"]
requests.post(f"{B}/api/anchor", json={"session_id": sid, "frame": 120})  # person only appears later in the clip
requests.post(f"{B}/api/mask", json={"session_id": sid, "points": [{"x": 960, "y": 540, "label": 1}]})
job = requests.post(f"{B}/api/matte", json={"session_id": sid, "profile": "lossless", "before_anchor": "track"}).json()
while (j := requests.get(f"{B}/api/jobs/{job['job_id']}").json())["status"] not in ("complete", "failed"):
    time.sleep(1)
print(j["message"], {k: B + v for k, v in j["outputs"].items() if k.endswith("_url")})
```

```javascript
const B = "http://127.0.0.1:<port>";
const fd = new FormData(); fd.append("file", fileBlob, "clip.mp4");
const { session_id } = await (await fetch(`${B}/api/upload`, { method: "POST", body: fd })).json();
const post = (u, b) => fetch(B + u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }).then(r => r.json());
await post("/api/anchor", { session_id, frame: 120 });          // optional: pick the mask frame
await post("/api/mask", { session_id, points: [{ x: 960, y: 540, label: 1 }] });
const { job_id } = await post("/api/matte", { session_id, profile: "turbo" });
const es = new EventSource(`${B}/api/jobs/${job_id}/events`);   // live progress (SSE)
es.onmessage = (e) => { const d = JSON.parse(e.data); if (d.status === "complete") { es.close(); console.log(d.outputs); } };
```

## Programmatic access

### Command line (no UI, needs a first-frame mask)

The install puts a `matanyone2` CLI in the app's venv. Supply a video (or a folder of frames) and a black/white PNG mask of the target person on the first frame:

```bash
cd app
# Windows: env\Scripts\activate      macOS/Linux: source env/bin/activate
matanyone2 -i inputs/video/test-sample2.mp4 -m inputs/mask/test-sample2.png -o results
matanyone2 --help    # --max-size, --save-image, --warmup, --erode-kernel, --dilate-kernel ...
```

### Python

Run with the app's venv (`app/env`):

```python
from matanyone2 import MatAnyone2, InferenceCore

model = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2")
processor = InferenceCore(model, device="cuda:0")   # or "mps" / "cpu"
processor.process_video(
    input_path="inputs/video/test-sample2.mp4",
    mask_path="inputs/mask/test-sample2.png",
    output_path="results",
)
```

### HTTP API of the running web UI

The demo is a gradio app (default `http://127.0.0.1:7860`, use the URL shown by **Open Web UI**). Its workflow is stateful (load video → click points → add mask → matting), so the endpoints have to be called in sequence with the state objects returned by the previous call. List the available endpoints and their parameters first:

**curl**

```bash
# endpoint list + parameter schema
curl http://127.0.0.1:7860/info
```

**Python** (`pip install gradio_client`)

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860/")
client.view_api()          # prints every endpoint with its inputs/outputs
```

**JavaScript** (`npm install @gradio/client`)

```javascript
import { Client } from "@gradio/client";

const client = await Client.connect("http://127.0.0.1:7860/");
const api = await client.view_api();
console.log(JSON.stringify(api, null, 2));
```

For batch/automated matting, the CLI or Python API above is simpler than driving the interactive UI endpoints.

## License

MatAnyone 2 is released under the [NTU S-Lab License 1.0](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt) (non-commercial). Check it before using the outputs commercially. The Fast Studio code (`studio/`) is adapted from [matanyone-e-fast-studio](https://github.com/filliptm/matanyone-e-fast-studio), which uses the same S-Lab License 1.0.
