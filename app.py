"""Declutter: tidies up the fine clutter in an image.

Each round adds a little noise and lets SDXL lightly redraw the image. A per-image
threshold then keeps the redraw where it changed little (the 60% of the image it
changed least) and falls back to the previous round where it changed most (the top
15%), blending in between. This protects faces and text from being reinvented.

Run:  python app.py   (opens http://127.0.0.1:7860)
"""
import inspect
import math
import os
import re
import tempfile

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline
from PIL import Image, ImageOps

from captioner import caption

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="declutter_")   # files offered for download
ACTIVE_STEPS = 10                              # denoising steps actually run per round
GUIDANCE = 7.0
SEED_BASE = 1000                               # round k uses seed + SEED_BASE + k

# ---------------------------------------------------------------- model

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
i2i = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
).to(device)
i2i.scheduler = EulerDiscreteScheduler.from_config(i2i.scheduler.config, timestep_spacing="trailing")


# ---------------------------------------------------------------- image helpers

def gaussian_blur(x, sigma):
    """Separable Gaussian blur of a (1, C, H, W) tensor."""
    r = int(3 * sigma + 0.5)
    t = torch.arange(-r, r + 1, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def prep(img):
    """Fix EXIF rotation, flatten transparency onto white, resize long side to 1024 (multiples of 8)."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        img = bg
    img = img.convert("RGB")
    s = 1024 / max(img.size)
    w, h = [max(8, int(round(v * s / 8)) * 8) for v in img.size]
    return img.resize((w, h), Image.LANCZOS)


def redraw_round(cur, prompt, strength, seed):
    """One round: light redraw, then keep it only where it changed little."""
    total_steps = max(ACTIVE_STEPS + 1, math.ceil(ACTIVE_STEPS / strength))
    g = torch.Generator("cpu").manual_seed(seed)
    redrawn = i2i(prompt, image=Image.fromarray((cur + 0.5).astype(np.uint8)),
                  strength=ACTIVE_STEPS / total_steps + 1e-6, num_inference_steps=total_steps,
                  guidance_scale=GUIDANCE, generator=g).images[0]
    redrawn = np.asarray(redrawn, dtype=np.float32)
    diff = torch.from_numpy(np.abs(redrawn - cur).mean(2, keepdims=True)).permute(2, 0, 1)[None].float()
    local = gaussian_blur(diff, 3)[0, 0].numpy()[..., None]
    t1, t2 = np.percentile(local, 60), np.percentile(local, 85)
    keep = np.clip((t2 - local) / (t2 - t1 + 1e-6), 0, 1)   # 1 = use redraw, 0 = keep previous
    return (cur + keep * (redrawn - cur)).clip(0, 255)


# ---------------------------------------------------------------- status line

def status_html(text, done=0, total=0, running=False):
    bar = ""
    if total:
        bar = f'<div class="dc-bar"><div class="dc-fill" style="width:{100 * done / total:.1f}%"></div></div>'
    cls = "dc-status is-running" if running else "dc-status"
    return f'<div class="{cls}">{bar}<div class="dc-text"><span class="dc-dot"></span>{text}</div></div>'


IDLE = status_html("Ready")


# ---------------------------------------------------------------- event handlers

def run(path, passes, strength, offset, seed):
    """Generator: yields after every round so results appear as they finish.

    offset is the number of rounds already applied to this input (set by "Continue from result").
    """
    if not path:
        gr.Warning("Please upload an image first")
        return
    passes, offset, seed = int(passes), int(offset or 0), int(seed or 0)
    stem = os.path.splitext(os.path.basename(path))[0]
    base = re.sub(r"(_declutter_\d+x[\d.]+|_original)$", "", stem)
    img0 = prep(Image.open(path))
    start_label = "Original" if offset == 0 else f"Round {offset}"

    # Images are passed on as files, so every download button offers the same names:
    # <name>_original.png, <name>_declutter_<round>x<strength>.png
    start_path = os.path.join(TMP, f"{base}_original.png" if offset == 0 else f"{stem}.png")
    img0.save(start_path)

    # outputs: result, gallery, download, continue, latest, done, status, picker, files, running
    yield (None, [(start_path, start_label)], gr.DownloadButton(value=None, interactive=False),
           gr.Button(interactive=False), None, offset, status_html("Preparing…", 0, passes, True),
           gr.Radio(choices=[], value=None, visible=False), {}, True)
    prompt = caption(img0, "florence")
    yield (gr.update(), gr.update(), gr.update(), gr.update(), None, offset,
           status_html(f"Running round 1 of {passes}…", 0, passes, True), gr.update(), gr.update(), True)

    files = {start_label: start_path}
    gallery = [(start_path, start_label)]
    cur = np.asarray(img0, dtype=np.float32)   # kept in float so small changes are not rounded away

    for p in range(1, passes + 1):
        k = offset + p
        cur = redraw_round(cur, prompt, strength, seed + SEED_BASE + k)
        out = Image.fromarray((cur + 0.5).astype(np.uint8))
        path_k = os.path.join(TMP, f"{base}_declutter_{k}x{strength:g}.png")
        out.save(path_k)
        files = {**files, f"Round {k}": path_k}
        gallery.append((path_k, f"Round {k}"))
        finished = p == passes
        if finished:
            msg = status_html(f"Done · {k} round{'s' if k > 1 else ''} in total", p, passes)
        else:
            msg = status_html(f"Running round {p + 1} of {passes}…", p, passes, True)
        yield (path_k, list(gallery), gr.DownloadButton(value=path_k, interactive=finished),
               gr.Button(interactive=finished), path_k, k, msg,
               gr.Radio(choices=list(files), value=f"Round {k}", visible=True), files, not finished)


def continue_from(latest, done):
    """Put the selected result back as the input; round numbering continues from `done`."""
    if not latest:
        gr.Warning("No result yet")
        return gr.update(), 0
    return latest, done


def on_stop(latest):
    ok = bool(latest)
    return (status_html("Stopped · finished rounds are kept"),
            gr.DownloadButton(value=latest, interactive=ok), gr.Button(interactive=ok), False)


def pick(label, files, running):
    """Show the chosen round on the right; download / continue follow it when idle."""
    f = files.get(label)
    if not f:
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    k = 0 if label == "Original" else int(label.split()[-1])
    return f, gr.DownloadButton(value=f, interactive=not running), gr.Button(interactive=not running), f, k


# ---------------------------------------------------------------- UI

CSS = """
footer {display: none !important;}

/* full width, content centered vertically */
.gradio-container {max-width: 1800px !important; width: 100% !important; margin: 0 auto !important;
  padding: 14px 22px !important; min-height: 100vh !important; box-sizing: border-box;
  display: flex !important; flex-direction: column !important;}
.gradio-container .main {max-width: none !important; padding-left: 0 !important; padding-right: 0 !important;}
.gradio-container > .main {flex: 1 1 auto !important; display: flex !important; flex-direction: column !important;}
.gradio-container > .main > .wrap {flex: 1 1 auto !important; display: flex !important;
  flex-direction: column !important; justify-content: center !important;}
.gradio-container > .main > .wrap > .contain {flex-grow: 0 !important;}

/* sliders: filled part bright, rest grey */
input[type="range"]::-webkit-slider-runnable-track {background: linear-gradient(to right,
  var(--body-text-color) var(--range_progress), var(--border-color-primary) var(--range_progress)) !important;}
input[type="range"]::-moz-range-track {background: var(--border-color-primary) !important;}
input[type="range"]::-moz-range-progress {background: var(--body-text-color) !important;}

/* the two large images: box follows the image's aspect ratio, no letterboxing */
#dc-input, #dc-result {height: auto !important;}
#dc-input .image-container, #dc-input .upload-container, #dc-input .image-frame,
#dc-result .image-container, #dc-result .image-frame {height: auto !important;}
#dc-input img, #dc-result img {display: block; width: 100% !important; height: auto !important;
  max-height: 72vh; object-fit: contain !important;}
#dc-input [aria-label^="Drop"] {min-height: 42vh;}
#dc-input img, #dc-result img, #dc-rounds img {cursor: zoom-in;}

/* rounds: one horizontal strip, scrolls sideways only */
#dc-rounds .grid-wrap {overflow-x: auto !important; overflow-y: hidden !important;}
#dc-rounds .grid-container {display: flex !important; flex-wrap: nowrap !important; gap: 10px !important;
  height: 100% !important; align-items: center;}
#dc-rounds .gallery-item {flex: 0 0 auto !important; height: calc(100% - 8px) !important;
  width: auto !important; min-width: 0 !important;}
#dc-rounds .thumbnail-item {height: 100% !important; width: fit-content !important; min-width: 0 !important;
  max-width: none !important; aspect-ratio: auto !important;}
#dc-rounds .thumbnail-item img {height: 100% !important; width: auto !important; max-width: none !important;
  object-fit: contain !important;}

#dc-start {background: var(--body-text-color) !important; color: var(--background-fill-primary) !important;
  border: none !important;}

#dc-header {text-align: center; padding: 2px 0 0;}
#dc-header .dc-name {font-size: 15px; font-weight: 650; letter-spacing: 0.02em;}
#dc-header .dc-sub {font-size: 13px; color: var(--body-text-color-subdued); margin-left: 10px;}

/* status line */
.dc-status {padding: 2px 2px 0; min-height: 34px;}
.dc-bar {position: relative; height: 4px; border-radius: 99px; overflow: hidden; background: var(--border-color-primary);}
.dc-fill {height: 100%; border-radius: 99px; background: var(--body-text-color); transition: width .6s ease;}
.is-running .dc-bar::after {content: ""; position: absolute; inset: 0;
  background: linear-gradient(90deg, transparent, rgba(150,150,150,.55), transparent);
  transform: translateX(-100%); animation: dc-sweep 1.3s ease-in-out infinite;}
@keyframes dc-sweep {to {transform: translateX(100%);}}
.dc-text {display: flex; align-items: center; gap: 8px; margin-top: 10px; font-size: 13px;
  color: var(--body-text-color-subdued);}
.dc-dot {width: 7px; height: 7px; border-radius: 50%; background: var(--body-text-color-subdued); opacity: .5;}
.is-running .dc-dot {background: #22c55e; opacity: 1; animation: dc-pulse 1s ease-in-out infinite;}
@keyframes dc-pulse {50% {opacity: .25; transform: scale(.7);}}
"""

HEAD = "<script>" + open(os.path.join(HERE, "lightbox.js"), encoding="utf-8").read() + "</script>"
THEME = gr.themes.Base(primary_hue="zinc", neutral_hue="zinc", radius_size="lg",
                       font=["-apple-system", "BlinkMacSystemFont", "Helvetica Neue", "Arial", "sans-serif"])

# Gradio moved some options between versions; pick whichever this install supports.
_launch_params = inspect.signature(gr.Blocks.launch).parameters
LAUNCH_STYLE = {k: v for k, v in (("css", CSS), ("head", HEAD), ("theme", THEME)) if k in _launch_params}
BLOCKS_STYLE = {k: v for k, v in (("css", CSS), ("head", HEAD), ("theme", THEME)) if k not in _launch_params}

# Galleries: only a download button; enlarging is handled by lightbox.js.
_gp = inspect.signature(gr.Gallery.__init__).parameters
if "buttons" in _gp:
    GALLERY_OPTS = {"buttons": ["download"]}
else:
    GALLERY_OPTS = {k: False for k in ("show_share_button", "show_fullscreen_button") if k in _gp}
GALLERY_OPTS["elem_classes"] = ["declutter-gallery"]
if "allow_preview" in _gp:
    GALLERY_OPTS["allow_preview"] = False
if "object_fit" in _gp:
    GALLERY_OPTS["object_fit"] = "contain"

# Large images: no corner buttons.
_ip = inspect.signature(gr.Image.__init__).parameters
IMAGE_OPTS = {"buttons": []} if "buttons" in _ip else {
    k: False for k in ("show_download_button", "show_share_button", "show_fullscreen_button") if k in _ip}

with gr.Blocks(title="Declutter", **BLOCKS_STYLE) as demo:
    with gr.Row(equal_height=True):
        inp = gr.Image(type="filepath", label="Original", format="png", sources=["upload"],
                       elem_id="dc-input", **IMAGE_OPTS)
        result = gr.Image(type="pil", label="Result", format="png", interactive=False,
                          elem_id="dc-result", **IMAGE_OPTS)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=320):
            with gr.Row():
                passes = gr.Slider(1, 10, value=5, step=1, label="Rounds")
                strength = gr.Slider(0.03, 0.15, value=0.08, step=0.01, label="Strength per round")
                seed = gr.Number(value=0, precision=0, label="Seed", min_width=90, scale=0)
            with gr.Row():
                start = gr.Button("Start", variant="primary", elem_id="dc-start")
                stop = gr.Button("Stop")
            status = gr.HTML(IDLE)
        with gr.Column(scale=1, min_width=320):
            picker = gr.Radio(choices=[], show_label=False, visible=False, elem_id="dc-picker")
            with gr.Row():
                download = gr.DownloadButton("Download result", value=None, interactive=False,
                                             variant="secondary", size="md")
                again = gr.Button("Continue from result", variant="secondary", size="md", interactive=False)
            gallery = gr.Gallery(label="Each round", columns=6, format="png", height=150,
                                 elem_id="dc-rounds", **GALLERY_OPTS)
    gr.HTML("<span class='dc-name'>Declutter</span><span class='dc-sub'>Tidies up the fine clutter.</span>",
            elem_id="dc-header")

    offset = gr.State(0)       # rounds already applied to the current input
    latest = gr.State(None)    # file of the selected / newest result
    done = gr.State(0)         # round number of that result
    files = gr.State({})       # label -> file, for the picker
    running = gr.State(False)

    run_event = start.click(run, [inp, passes, strength, offset, seed],
                            [result, gallery, download, again, latest, done, status, picker, files, running],
                            show_progress="minimal")
    stop.click(on_stop, latest, [status, download, again, running], cancels=[run_event])
    again.click(continue_from, [latest, done], [inp, offset])
    picker.input(pick, [picker, files, running], [result, download, again, latest, done])
    inp.upload(lambda: 0, None, offset)   # new image: round count restarts

if __name__ == "__main__":
    demo.queue().launch(inbrowser=True, **LAUNCH_STYLE)
