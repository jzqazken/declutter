// Front-end helpers for app.py: a full-screen image viewer, slider value tooltips,
// arrow-key switching of the result picker, and its delete buttons.

// ---------------------------------------------------------------- viewer
// Click a large image or a thumbnail to view it full screen.
// Left / right arrows switch images, Esc or a click outside the image closes it.
(() => {
  if (window.__declutterViewer) return;
  window.__declutterViewer = true;

  let box = null, imgs = [], caps = [], idx = 0, mode = "strip";

  const caption = () => {
    if (mode === "pair") return `${caps[idx]}   ${idx + 1} / ${imgs.length}`;   // "Original 1 / 2"
    const rounds = caps.map(c => (c.match(/^Round (\d+)$/) || [])[1]).filter(Boolean);   // "Round 3 / 5"
    return /^Round \d+$/.test(caps[idx]) ? `${caps[idx]} / ${rounds[rounds.length - 1]}` : caps[idx];
  };

  // File name for the viewer's Download button, taken from the image URL.
  const fileName = () => {
    const stem = decodeURIComponent(new URL(imgs[idx], location.href).pathname.split("/").pop())
      .replace(/\.[^.]+$/, "");
    const named = /(_declutter_\d+x[\d.]+|_original)(_(illustration|photo)[\d.]+)?$/.test(stem);
    return (stem || "image") + (caps[idx] === "Original" && !named ? "_original" : "") + ".png";
  };

  // The server's own file name would override the link's `download` name, so save from a blob.
  const save = async () => {
    const name = fileName();
    const url = URL.createObjectURL(await (await fetch(imgs[idx])).blob());
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  };

  const show = () => {
    box.querySelector("img").src = imgs[idx];
    box.querySelector(".lb-cap").textContent = caption();
    box.querySelector(".lb-dl").href = imgs[idx];
  };

  const close = () => { if (box) { box.remove(); box = null; } };

  const open = (srcs, labels, start, m) => {
    if (!srcs.length) return;
    imgs = srcs; caps = labels; idx = start; mode = m || "strip";
    box = document.createElement("div");
    box.style.cssText = "position:fixed;inset:0;z-index:99999;background:rgba(0,0,0,.92);" +
      "display:flex;align-items:center;justify-content:center;";
    box.innerHTML =
      // fixed box, so images of different resolutions show at the same size
      '<img style="width:96vw;height:90vh;object-fit:contain">' +
      '<div class="lb-cap" style="position:absolute;bottom:16px;left:0;right:0;text-align:center;color:#ddd;font-size:15px"></div>' +
      '<a class="lb-dl" style="position:absolute;top:18px;right:70px;color:#fff;font-size:15px;text-decoration:none;' +
      'border:1px solid #888;border-radius:6px;padding:4px 12px">Download</a>' +
      '<div class="lb-x" style="position:absolute;top:12px;right:20px;color:#fff;font-size:34px;cursor:pointer;line-height:1">×</div>';
    // close on any click outside the visible picture (the <img> box is larger than the picture itself)
    const onPicture = e => {
      const im = box.querySelector("img"), r = im.getBoundingClientRect();
      const s = Math.min(r.width / im.naturalWidth, r.height / im.naturalHeight);
      const w = im.naturalWidth * s, h = im.naturalHeight * s;
      const x0 = r.left + (r.width - w) / 2, y0 = r.top + (r.height - h) / 2;
      return e.clientX >= x0 && e.clientX <= x0 + w && e.clientY >= y0 && e.clientY <= y0 + h;
    };
    box.addEventListener("click", e => {
      if (e.target.closest(".lb-dl")) { e.preventDefault(); save(); return; }
      if (e.target.tagName === "IMG" && onPicture(e)) return;
      close();
    });
    document.body.appendChild(box);
    show();
  };

  document.addEventListener("click", e => {
    // Original / Result: open both so the arrows compare them.
    const big = e.target.closest("#dc-input img, #dc-result img");
    if (big) {
      e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
      const orig = document.querySelector("#dc-input img");
      const res = document.querySelector("#dc-result img");
      const srcs = [], labels = [];
      if (orig) { srcs.push(orig.src); labels.push("Original"); }
      if (res) { srcs.push(res.src); labels.push("Result"); }
      open(srcs, labels, big === res && orig ? 1 : 0, "pair");
      return;
    }
    // Thumbnail in a gallery: open every image of that gallery.
    const item = e.target.closest(".declutter-gallery .thumbnail-item");
    if (!item) return;
    e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
    const items = [...item.closest(".declutter-gallery").querySelectorAll(".thumbnail-item")]
      .filter(b => b.querySelector("img"));
    open(items.map(b => b.querySelector("img").src),
         items.map(b => (b.querySelector(".caption-label, figcaption, span") || {}).textContent || ""),
         Math.max(0, items.indexOf(item)));
  }, true);

  document.addEventListener("keydown", e => {
    if (!box) return;
    if (e.key === "ArrowRight") { idx = (idx + 1) % imgs.length; show(); }
    else if (e.key === "ArrowLeft") { idx = (idx - 1 + imgs.length) % imgs.length; show(); }
    else if (e.key === "Escape") close();
    else return;
    e.preventDefault(); e.stopPropagation();
  }, true);
})();

// ---------------------------------------------------------------- slider tooltip
// Shows the value above the slider thumb while hovering or dragging.
(() => {
  if (window.__declutterSliderTip) return;
  window.__declutterSliderTip = true;

  const tip = document.createElement("div");
  tip.style.cssText = "position:fixed;z-index:99998;pointer-events:none;padding:3px 8px;border-radius:6px;" +
    "font-size:12px;font-weight:600;background:var(--body-text-color,#eee);color:var(--background-fill-primary,#111);" +
    "transform:translate(-50%,-100%);opacity:0";
  if (document.body) document.body.appendChild(tip);
  else document.addEventListener("DOMContentLoaded", () => document.body.appendChild(tip));

  const THUMB = 16;   // thumb diameter in px
  let dragging = false;
  const isRange = t => t && t.matches && t.matches('input[type="range"]');

  const place = r => {
    const box = r.getBoundingClientRect();
    const min = +r.min, max = +r.max;
    const frac = max > min ? (+r.value - min) / (max - min) : 0;
    tip.textContent = r.value;
    tip.style.left = (box.left + THUMB / 2 + frac * (box.width - THUMB)) + "px";
    tip.style.top = (box.top - 8) + "px";
    tip.style.opacity = "1";
  };
  const hide = () => { tip.style.opacity = "0"; };

  document.addEventListener("pointerover", e => { if (isRange(e.target)) place(e.target); }, true);
  document.addEventListener("pointerout", e => { if (isRange(e.target) && !dragging) hide(); }, true);
  document.addEventListener("pointerdown", e => { if (isRange(e.target)) { dragging = true; place(e.target); } }, true);
  document.addEventListener("pointerup", e => { dragging = false; if (!isRange(e.target)) hide(); }, true);
  document.addEventListener("input", e => { if (isRange(e.target)) place(e.target); }, true);
})();

// ---------------------------------------------------------------- delete buttons
// Every sharpened image in the picker gets an x that removes it.
(() => {
  if (window.__declutterDelete) return;
  window.__declutterDelete = true;

  const sync = () => {
    for (const label of document.querySelectorAll("#dc-picker label")) {
      const input = label.querySelector('input[type="radio"]');
      const name = input ? input.value : "", x = label.querySelector(".dc-del");
      if (!name.endsWith(" sharp")) { if (x) x.remove(); continue; }
      if (x) { if (x.dataset.name !== name) { x.dataset.name = name; x.title = "Delete " + name; } continue; }
      const b = document.createElement("button");
      b.type = "button";
      b.className = "dc-del";
      b.textContent = "×";
      b.dataset.name = name;
      b.title = "Delete " + name;
      b.addEventListener("click", e => {
        e.preventDefault(); e.stopPropagation();   // do not select the image
        window.__dcDelete = b.dataset.name;
        document.querySelector("#dc-delete").click();
      });
      label.appendChild(b);
    }
  };
  const start = () => {
    new MutationObserver(sync).observe(document.body, { childList: true, subtree: true, characterData: true });
    sync();
  };
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);
})();

// ---------------------------------------------------------------- picker keys
// On the main page, left / right arrows step through Original / Round 1 / Round 2 ...
document.addEventListener("keydown", e => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;   // the viewer already handled it
  const a = document.activeElement;
  if (a && (a.isContentEditable || (/^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName) && a.type !== "radio"))) return;
  const radios = [...document.querySelectorAll('#dc-picker input[type="radio"]')];
  if (radios.length < 2) return;
  let i = radios.findIndex(r => r.checked);
  if (i < 0) i = radios.length - 1;
  const j = e.key === "ArrowRight" ? Math.min(i + 1, radios.length - 1) : Math.max(i - 1, 0);
  e.preventDefault();
  if (j !== i) radios[j].click();
});
