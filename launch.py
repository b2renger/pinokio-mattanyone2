"""
Launcher-side entry point for the MatAnyone 2 gradio demo.

Runs the upstream app/hugging_face/app.py unmodified, with two launcher additions:
- The upstream demo calls `demo.launch(debug=True, share=True)`, which opens a public
  *.gradio.live tunnel to this machine. This wrapper forces a local-only launch.
- zoom.js (next to this file) adds mouse-wheel zoom / drag-to-pan on the "Start Frame"
  image, so mask points can be placed precisely.

Run from the app/hugging_face folder:  python ../../launch.py [app.py args]
"""
import os
import runpy
import sys

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, "zoom.js"), encoding="utf-8") as f:
    ZOOM_JS = f.read()

_original_launch = gr.Blocks.launch
_original_init = gr.Blocks.__init__


def _local_launch(self, *args, **kwargs):
    kwargs["share"] = False
    return _original_launch(self, *args, **kwargs)


def _init_with_zoom(self, *args, **kwargs):
    # Only the top-level demo page uses `js`; leave it alone if the app ever sets its own.
    if not kwargs.get("js"):
        kwargs["js"] = ZOOM_JS
    return _original_init(self, *args, **kwargs)


gr.Blocks.launch = _local_launch
gr.Blocks.__init__ = _init_with_zoom

# Behave exactly like `python app.py` run from the current folder
sys.path.insert(0, os.getcwd())
sys.argv = ["app.py"] + sys.argv[1:]
runpy.run_path("app.py", run_name="__main__")
