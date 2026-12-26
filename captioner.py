"""Automatic image captions used as the SDXL prompt.

Uses Florence-2 (detailed caption). Needs a recent `transformers` that ships
Florence2ForConditionalGeneration; otherwise falls back to BLIP.

Test captions only:  python captioner.py image1.png image2.png ...
"""
import torch

_cache = {}


def _device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _florence(img, task="<DETAILED_CAPTION>"):
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    if "florence" not in _cache:
        name = "florence-community/Florence-2-base-ft"
        dev = _device()
        proc = AutoProcessor.from_pretrained(name)
        model = Florence2ForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float32).to(dev)
        _cache["florence"] = (proc, model, dev)
    proc, model, dev = _cache["florence"]
    inputs = proc(text=task, images=img, return_tensors="pt").to(dev)
    ids = model.generate(**inputs, max_new_tokens=120, num_beams=3, do_sample=False)
    text = proc.batch_decode(ids, skip_special_tokens=False)[0]
    out = proc.post_process_generation(text, task=task, image_size=img.size)
    return out[task].strip() if isinstance(out, dict) else str(out).strip()


def _blip(img):
    from transformers import BlipForConditionalGeneration, BlipProcessor
    if "blip" not in _cache:
        name = "Salesforce/blip-image-captioning-large"
        _cache["blip"] = (BlipProcessor.from_pretrained(name), BlipForConditionalGeneration.from_pretrained(name))
    proc, model = _cache["blip"]
    ids = model.generate(**proc(img, return_tensors="pt"), max_new_tokens=40)
    return proc.decode(ids[0], skip_special_tokens=True)


def caption(img, which="florence"):
    if which == "florence":
        try:
            return _florence(img)
        except ImportError as e:
            print("Florence-2 unavailable (transformers too old); falling back to BLIP. "
                  "Run `pip install -U transformers` to use Florence-2. Error:", e, flush=True)
    return _blip(img)


if __name__ == "__main__":
    import sys
    from PIL import Image
    for p in sys.argv[1:]:
        im = Image.open(p).convert("RGB")
        print(p)
        print("  Florence-2:", caption(im, "florence"))
        print("  BLIP      :", caption(im, "blip"))
