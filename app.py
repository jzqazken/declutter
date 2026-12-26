"""Declutter: tidies up the fine clutter in an image.

Each round adds a little noise and lets SDXL lightly redraw the image. A per-image
threshold then keeps the redraw where it changed little (the 60% of the image it
changed least) and falls back to the previous round where it changed most (the top
15%), blending in between. This protects faces and text from being reinvented.
Any finished round can then be sharpened, which also enlarges it back to its original size.

Run:  python app.py   (opens http://127.0.0.1:7860)
"""
import inspect
import math
import os
import re
import tempfile
import time

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline
from PIL import Image, ImageOps

from captioner import caption
from sharpen import sharpen

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="declutter_")   # files offered for download
ACTIVE_STEPS = 10                              # denoising steps actually run per round
GUIDANCE = 7.0
SEED_BASE = 1000                               # round k uses seed + SEED_BASE + k
SHARP = " sharp"                               # "Round 2" -> "Round 2 sharp"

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


def true_size(path):
    """(width, height) of an image file as it is displayed, i.e. after EXIF rotation."""
    return ImageOps.exif_transpose(Image.open(path)).size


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

NAME_SUFFIX = r"(_declutter_\d+x[\d.]+|_original)(_(illustration|photo)[\d.]+)?$"   # endings added by this app


def strip_items(files):
    return [(f, label) for label, f in files.items()]


def buttons(ready, download_file=None):
    """Updates for the three buttons that act on the selected image."""
    return {download: gr.DownloadButton(value=download_file, interactive=ready),
            again: gr.Button(interactive=ready), sharp_btn: gr.Button(interactive=ready)}


def run(path, passes, strength, offset, seed, full_size):
    """Generator: yields after every round so results appear as they finish.

    offset is the number of rounds already applied to this input (set by "Continue from result").
    full_size is the size of the uploaded image; it is kept with the results for sharpening.
    """
    if not path:
        gr.Warning("Please upload an image first")
        return
    passes, offset, seed = int(passes), int(offset or 0), int(seed or 0)
    stem = os.path.splitext(os.path.basename(path))[0]
    base = re.sub(NAME_SUFFIX, "", stem)
    img0 = prep(Image.open(path))
    start_label = "Original" if offset == 0 else f"Round {offset}"

    # Images are passed on as files, so every download button offers the same names:
    # <name>_original.png, <name>_declutter_<round>x<strength>.png
    start_path = os.path.join(TMP, f"{base}_original.png" if offset == 0 else f"{stem}.png")
    img0.save(start_path)
    images = {start_label: start_path}

    yield {result: None, gallery: strip_items(images), **buttons(False), latest: None, done: offset,
           status: status_html("Preparing…", 0, passes, True),
           picker: gr.Radio(choices=[], value=None, visible=False), files: {}, running: True,
           result_size: full_size or true_size(path)}
    prompt = caption(img0, "florence")
    yield {status: status_html(f"Running round 1 of {passes}…", 0, passes, True)}

    cur = np.asarray(img0, dtype=np.float32)   # kept in float so small changes are not rounded away
    for p in range(1, passes + 1):
        k = offset + p
        cur = redraw_round(cur, prompt, strength, seed + SEED_BASE + k)
        path_k = os.path.join(TMP, f"{base}_declutter_{k}x{strength:g}.png")
        Image.fromarray((cur + 0.5).astype(np.uint8)).save(path_k)
        images = {**images, f"Round {k}": path_k}
        finished = p == passes
        if finished:
            msg = status_html(f"Done · {k} round{'s' if k > 1 else ''} in total", p, passes)
        else:
            msg = status_html(f"Running round {p + 1} of {passes}…", p, passes, True)
        yield {result: path_k, gallery: strip_items(images), **buttons(finished, path_k), latest: path_k, done: k,
               status: msg, picker: gr.Radio(choices=list(images), value=f"Round {k}", visible=True),
               files: images, running: not finished}


def sharpen_selected(label, images, mode, amount, size):
    """Generator: add a sharpened copy of the selected image, placed right after it.

    With a sharpened image selected, it is made again from the round it came from.
    """
    if label not in images:
        gr.Warning("Nothing to sharpen yet. Run at least one round first.")
        return
    source = label.removesuffix(SHARP)
    yield {status: status_html(f"Sharpening {source}…", 0, 1, True), **buttons(False), running: True}
    started = time.time()
    try:
        out = sharpen(Image.open(images[source]), size, mode, amount)
        stem = os.path.splitext(os.path.basename(images[source]))[0]
        path_s = os.path.join(TMP, f"{stem}_{mode.lower()}{amount:g}.png")
        out.save(path_s)
    except Exception as e:   # e.g. no internet for the first download
        print("Sharpening failed:", repr(e), flush=True)
        gr.Warning(f"Sharpening failed. {e}")
        yield {status: status_html("Sharpening failed"), **buttons(True, images[label]), running: False}
        return
    new = {}
    for name, f in images.items():
        if name != source + SHARP:
            new[name] = f
        if name == source:
            new[source + SHARP] = path_s
    msg = f"Done · {source} sharpened in {time.time() - started:.0f} s · {out.width} × {out.height}"
    yield {result: path_s, gallery: strip_items(new), **buttons(True, path_s), status: status_html(msg, 1, 1),
           picker: gr.Radio(choices=list(new), value=source + SHARP, visible=True), files: new, running: False,
           latest: images[source], done: round_number(source)}


def continue_from(latest, done):
    """Put the selected result back as the input; round numbering continues from `done`."""
    if not latest:
        gr.Warning("No result yet")
        return gr.update(), 0
    return latest, done


def on_upload(path):
    """New image: the round count restarts and its size is remembered for sharpening."""
    return 0, true_size(path) if path else None


def on_stop(label, images, is_running):
    if not is_running:
        return {running: False}
    f = images.get(label)
    return {status: status_html("Stopped · finished images are kept"), **buttons(bool(f), f), running: False}


def round_number(label):
    return 0 if label == "Original" else int(label.split()[1])


def pick(label, images, is_running):
    """Show the chosen image on the right; the buttons follow it when idle."""
    if label not in images:
        return {result: gr.update()}
    source = label.removesuffix(SHARP)   # "Continue from result" always uses the version before sharpening
    return {result: images[label], **buttons(not is_running, images[label]),
            latest: images[source], done: round_number(source)}


def delete_sharp(target, label, images, is_running):
    """Remove one sharpened image. If it was selected, its unsharpened version is selected instead."""
    if is_running or target not in images or not target.endswith(SHARP):
        return {result: gr.update()}
    new = {name: f for name, f in images.items() if name != target}
    keep = target.removesuffix(SHARP) if label == target else label
    return {**pick(keep, new, False), gallery: strip_items(new), files: new,
            picker: gr.Radio(choices=list(new), value=keep, visible=True), status: status_html(f"Deleted {target}")}


# ---------------------------------------------------------------- UI

CSS = """
footer {display: none !important;}

/* full width, content centered vertically */
.gradio-container {max-width: 1800px !important; width: 100% !important; margin: 0 auto !important;
  padding: 14px 22px !important; min-height: 100vh !important; box-sizing: border-box;
  display: flex !important; flex-direction: column !important;}
.gradio-container .main {max-width: none !important; padding: 0 !important;}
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

/* sharpen controls: one line, the button as tall as the settings next to it */
#dc-sharpen {flex-wrap: nowrap !important; align-items: stretch !important;}
#dc-sharpen > .form {flex: 1 1 0 !important; min-width: 0 !important; flex-wrap: nowrap !important;}
#dc-sharpen > button {flex: 0 0 170px !important; min-width: 0 !important; height: auto !important;}

/* the x on sharpened images in the picker; it clicks the hidden button */
#dc-delete {display: none !important;}
.dc-del {margin-left: 6px; width: 18px; height: 18px; border-radius: 50%; font-size: 15px; line-height: 16px;
  text-align: center; color: inherit; opacity: .55; cursor: pointer;}
.dc-del:hover {opacity: 1; background: rgba(127,127,127,.45);}
body:has(.dc-status.is-running) .dc-del {display: none;}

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
                passes = gr.Slider(1, 10, value=3, step=1, label="Rounds")
                strength = gr.Slider(0.03, 0.15, value=0.05, step=0.01, label="Strength")
                seed = gr.Number(value=0, precision=0, label="Seed", min_width=90, scale=0)
            with gr.Row():
                start = gr.Button("Start", variant="primary", elem_id="dc-start")
                stop = gr.Button("Stop")
            with gr.Row(elem_id="dc-sharpen"):
                sharp_mode = gr.Dropdown(["Illustration", "Photo"], value="Illustration", label="Sharpen for",
                                         filterable=False, min_width=165, scale=0)
                amount = gr.Slider(0, 1, value=1, step=0.05, label="Amount", min_width=160)
                sharp_btn = gr.Button("Sharpen selected", interactive=False, min_width=160)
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
    full_size = gr.State(None)     # size of the uploaded image
    result_size = gr.State(None)   # the same, for the images currently shown as results

    shown = [result, gallery, download, again, sharp_btn, latest, done, status, picker, files, running]
    # one at a time on the GPU
    run_event = start.click(run, [inp, passes, strength, offset, seed, full_size], shown + [result_size],
                            show_progress="minimal", concurrency_id="gpu", concurrency_limit=1)
    sharp_event = sharp_btn.click(sharpen_selected, [picker, files, sharp_mode, amount, result_size], shown,
                                  show_progress="hidden", concurrency_id="gpu")
    stop.click(on_stop, [picker, files, running], [status, download, again, sharp_btn, running],
               cancels=[run_event, sharp_event])
    again.click(continue_from, [latest, done], [inp, offset])
    picker.input(pick, [picker, files, running], [result, download, again, sharp_btn, latest, done])
    # lightbox.js puts the name of the image to delete in window.__dcDelete, then clicks this button
    target = gr.Textbox(visible=False)
    delete = gr.Button("Delete", elem_id="dc-delete")
    delete.click(delete_sharp, [target, picker, files, running],
                 [result, download, again, sharp_btn, latest, done, gallery, files, picker, status],
                 js="(target, ...rest) => [window.__dcDelete || '', ...rest]", show_progress="hidden")
    inp.upload(on_upload, inp, [offset, full_size])

if __name__ == "__main__":
    demo.queue().launch(inbrowser=True, **LAUNCH_STYLE)
