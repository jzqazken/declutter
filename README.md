# Declutter

Tidies up the fine clutter in AI-generated images while keeping faces and text intact.

Most "remove the AI look" tools add detail: grain, pores, texture. Declutter goes the other way. It takes an image that is already finished, such as a cover or a thumbnail, and gently calms the busy, over-detailed parts, without restyling it or redrawing its content.

## Quick start (no terminal)

1. Install [Python 3](https://www.python.org/downloads/) if you don't have it.
2. Download the latest release from the [Releases](https://github.com/jzqazken/declutter/releases) page (**Source code (zip)**) and unzip it.
3. Double-click **Start Declutter.command** on a Mac, or **Start Declutter (Windows).bat** on Windows.

The first start installs everything and downloads the models, which takes a while. After that it starts in under a minute, and the page opens in your browser.

On a Mac, if it says the file can't be opened because it is from an unidentified developer, right-click it, choose **Open**, then **Open** again. This is needed only once.

## How it works

Each round:

1. A small amount of noise is added and Stable Diffusion XL lightly redraws the image. A light redraw cleans up the finest layer of detail, but it occasionally invents things, such as a closed eye or a changed letter.
2. A per-image threshold compares the redraw with the round's input. Where the redraw changed little (the 60% of the image it changed least) it is kept; where it changed most (the top 15%) the previous round is kept; in between the two are blended. This is what protects faces and text.

Several rounds are applied one after another, so the change is gradual and you can stop at any round.

Any finished image can then be sharpened with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), which also enlarges it back to the size of your original.

## Requirements

- Python 3.10+
- An Apple Silicon Mac (MPS) or an NVIDIA GPU. CPU works but is very slow.
  On Windows, `pip install torch` installs the CPU-only build; for an NVIDIA GPU, install PyTorch with the command from [pytorch.org](https://pytorch.org/get-started/locally/) first.
- About 8 GB of free disk space. The models are downloaded automatically on first run:
  - [`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
  - [`madebyollin/sdxl-vae-fp16-fix`](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)
  - [`florence-community/Florence-2-base-ft`](https://huggingface.co/florence-community/Florence-2-base-ft) for automatic captions (falls back to BLIP if your `transformers` is too old)
  - [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) for sharpening

## Install from the terminal

```bash
git clone https://github.com/jzqazken/declutter.git
cd declutter
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

A page opens at `http://127.0.0.1:7860`. Everything runs locally on your machine.

1. Drop an image into **Original**.
2. Choose **Rounds** and **Strength**, then press **Start**.
3. Each finished round appears right away. Use the buttons under **Result** (or the left / right arrow keys) to switch between the original and any round.
4. Click any image to view it full screen; left / right arrows switch images there too.
5. To sharpen an image, select it under **Result** and press **Sharpen selected**. The sharpened copy is added next to it. Press it again with another **Amount** to redo it, or click its × to delete it.
6. **Download result** saves the selected image. **Continue from result** feeds it back in for more rounds (always the version before sharpening).

### Settings

| Setting | Effect |
|---|---|
| Rounds | How many rounds to run. Default 3. |
| Strength | How much noise each round adds. Higher changes more per round. Default 0.05. |
| Sharpen for | Illustration: crisp lines, for anime and drawings. Photo: softer, for photos and paintings. |
| Amount | How strong the sharpening is: 1 is full, 0 only enlarges the image. |
| Seed | The same seed gives the same result. Change it to get a different variation. |

Images are processed with the long side at 1024 px, the resolution SDXL works best at. Sharpening then brings the result back to the original size (up to 4096 px).

## License

MIT. See [LICENSE](LICENSE). The models are covered by their own licenses.
