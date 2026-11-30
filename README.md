# MatAnyone 2 (Pinokio launcher)

One-click launcher for [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) — *Scaling Video Matting via a Learned Quality Evaluator* (CVPR 2026).

MatAnyone 2 is a human video matting model: it separates people from the background in a video (or a single image) and produces a clean foreground video plus an alpha matte, keeping fine details such as hair. The bundled web demo uses Segment Anything (SAM) so you only need a few clicks on the first frame to choose who to keep. The original MatAnyone (v1) model can also be selected in the UI.

## What the launcher does

| Button | Script | What it does |
|---|---|---|
| Install | `install.js` | Clones the repo into `app/`, creates the `app/env` virtual environment, installs `matanyone2` (editable) + the gradio demo requirements, then installs the right PyTorch build for your GPU (`torch.js`). |
| Start | `start.js` | Launches the gradio demo on `127.0.0.1` (local only) and shows an **Open Web UI** button. |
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
      - **Zoom for precise points** (launcher addition): use the mouse wheel over the frame to zoom around the cursor (up to 1600%), drag to pan while zoomed, and click to place points as usual. The **− / + / Fit** controls in the bottom-right corner of the frame do the same. Zoom is kept while you add points and resets when a new video/image is loaded.
   3. Click **Video Matting**. The foreground and alpha videos appear on the right and can be downloaded.
4. Results are also written to `app/hugging_face/results/` (`<name>_fg.mp4`, `<name>_alpha.mp4`).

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

MatAnyone 2 is released under the [NTU S-Lab License 1.0](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt) (non-commercial). Check it before using the outputs commercially.
