"""Sharpening: enlarge an image back to its original size with Real-ESRGAN.

Two pretrained models (https://github.com/xinntao/Real-ESRGAN, BSD 3-Clause):
  Illustration  crisp, flat lines; best for anime and drawings
  Photo         softer, keeps texture; best for photos and paintings
The weights are downloaded on first use to ~/.cache/declutter.

Test on its own:  python sharpen.py image.png [Illustration|Photo]
"""
import hashlib
import os

import httpx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download/"
MODELS = {   # name: (url, sha256, number of residual blocks)
    "Illustration": (RELEASES + "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                     "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da", 6),
    "Photo": (RELEASES + "v0.1.0/RealESRGAN_x4plus.pth",
              "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1", 23),
}
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "declutter")
SCALE = 4          # the models always enlarge 4x
TILE, PAD = 256, 16   # work in tiles to limit memory; PAD hides the seams

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
_loaded = {}
_last = {}          # the last enlarged image, so changing only the amount is instant


# ---------------------------------------------------------------- network (RRDBNet, as published)

class DenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i + 1}", nn.Conv2d(nf + i * gc, gc if i < 4 else nf, 3, 1, 1))

    def forward(self, x):
        feats = [x]
        for i in range(1, 5):
            feats.append(F.leaky_relu(getattr(self, f"conv{i}")(torch.cat(feats, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(feats, 1))


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDBNet(nn.Module):
    def __init__(self, blocks, nf=64):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB() for _ in range(blocks)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for up in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(up(F.interpolate(x, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))


# ---------------------------------------------------------------- weights

def _weights(name):
    """Path of the weight file; downloads and verifies it the first time."""
    url, sha, _ = MODELS[name]
    path = os.path.join(CACHE, url.rsplit("/", 1)[-1])
    if os.path.exists(path):
        return path
    os.makedirs(CACHE, exist_ok=True)
    print(f"Downloading the {name} sharpening model…", flush=True)
    digest, part = hashlib.sha256(), path + ".part"
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r, open(part, "wb") as f:
        r.raise_for_status()
        for chunk in r.iter_bytes():
            digest.update(chunk)
            f.write(chunk)
    if digest.hexdigest() != sha:
        os.remove(part)
        raise RuntimeError("the downloaded sharpening model is damaged, please try again")
    os.replace(part, path)
    return path


def _model(name):
    if name not in _loaded:
        net = RRDBNet(MODELS[name][2])
        net.load_state_dict(torch.load(_weights(name), map_location="cpu", weights_only=True)["params_ema"])
        _loaded[name] = net.eval().to(device)
    return _loaded[name]


# ---------------------------------------------------------------- main function

@torch.inference_mode()
def _enlarge(img, name):
    """The network's 4x enlargement of a PIL image, computed tile by tile."""
    key = (name, img.size, hashlib.sha256(img.tobytes()).hexdigest())
    if key in _last:
        return _last[key]
    net = _model(name)
    w, h = img.size
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].float() / 255
    x = F.pad(x, (PAD, PAD, PAD, PAD), mode="reflect")
    out = np.empty((h * SCALE, w * SCALE, 3), dtype=np.uint8)
    for top in range(0, h, TILE):
        for left in range(0, w, TILE):
            th, tw = min(TILE, h - top), min(TILE, w - left)
            y = net(x[:, :, top:top + th + 2 * PAD, left:left + tw + 2 * PAD].to(device))[0]
            y = y[:, PAD * SCALE:(PAD + th) * SCALE, PAD * SCALE:(PAD + tw) * SCALE]
            y = (y.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            out[top * SCALE:(top + th) * SCALE, left * SCALE:(left + tw) * SCALE] = y
    _last.clear()
    _last[key] = Image.fromarray(out)
    return _last[key]


def sharpen(img, size, name="Illustration", amount=1.0):
    """Enlarge a PIL image to `size` (width, height) and sharpen it.

    amount: 0 = plain enlargement, 1 = fully sharpened, a mix of both in between.
    The result is never smaller than the image and never larger than 4x.
    """
    img = img.convert("RGB")
    w, h = img.size
    ratio = max(size) / max(w, h)
    if ratio <= 1:
        size = (w, h)
    elif ratio >= SCALE:
        size = (w * SCALE, h * SCALE)
    size = tuple(size)
    plain = img.resize(size, Image.LANCZOS)
    if amount <= 0:
        return plain
    return Image.blend(plain, _enlarge(img, name).resize(size, Image.LANCZOS), min(amount, 1))


if __name__ == "__main__":
    import sys
    src = Image.open(sys.argv[1]).convert("RGB")
    mode = sys.argv[2] if len(sys.argv) > 2 else "Illustration"
    dst = os.path.splitext(sys.argv[1])[0] + f"_sharp_{mode.lower()}.png"
    sharpen(src, (src.width * 2, src.height * 2), mode).save(dst)
    print("saved", dst)
