"""Live layer for the web studio: webcam mode and the "living ASCII" animated export.

Webcam frames are captured in the browser and sent to ``/api/render`` one at a time (the next
frame is requested only after the previous answer arrives), so the server is never flooded.
Living ASCII renders the current art onto a canvas with an animation effect and records it with
``MediaRecorder`` as MP4 (where supported) or WebM. Nothing leaves the machine.
"""

UI_LIVE_CSS = r"""
    .live-pill { display: none; align-items: center; gap: 8px; position: absolute; left: 30px; top: 30px; z-index: 6;
      padding: 4px 10px; border-radius: 999px; background: rgba(0, 0, 0, 0.7); border: 1px solid rgba(255, 255, 255, 0.2);
      font-family: var(--mono); font-size: 11px; color: #fff; letter-spacing: 0.08em; }
    .live-pill.on { display: flex; }
    .live-pill i { width: 8px; height: 8px; border-radius: 50%; background: #ff3b30; animation: blink 1s steps(2, start) infinite; }
    .dock button.rec .ico { color: #ff3b30; }
    .dock button.on.rec .ico { color: var(--bg); }

    .living { width: min(860px, calc(100vw - 32px)); }
    .living-body { display: grid; grid-template-columns: minmax(0, 1fr) 230px; gap: 0; }
    .living-stage { background: #000; display: grid; place-items: center; min-height: 340px; padding: 14px; border-right: 1px solid var(--border-strong); }
    .living-stage canvas { max-width: 100%; max-height: 52vh; image-rendering: auto; }
    .living-side { padding: 14px; display: flex; flex-direction: column; gap: 14px; }
    .living-side h3 { margin: 0; font-family: var(--mono); font-weight: 400; font-size: 11px; letter-spacing: 0.16em; color: var(--muted); }
    .fx-list { display: grid; gap: 6px; }
    .fx-list button { text-align: left; display: grid; gap: 2px; padding: 8px 10px; background: var(--panel-alt); border-color: var(--border); }
    .fx-list button small { color: var(--muted); font-size: 11px; }
    .fx-list button.on { border-color: var(--fg); box-shadow: inset 0 0 0 1px var(--fg); }
    .living-side label { display: grid; gap: 6px; font-size: 12px; }
    .living-side select { width: 100%; }
    .rec-btn { width: 100%; padding: 10px !important; font-size: 13px !important; }
    .rec-bar { height: 3px; background: var(--border); border-radius: 2px; overflow: hidden; }
    .rec-bar span { display: block; height: 100%; width: 0; background: var(--accent); }
    .living-note { font-size: 11px; color: var(--muted); line-height: 1.45; }
    @media (max-width: 720px) { .living-body { grid-template-columns: 1fr; } .living-stage { border-right: 0; border-bottom: 1px solid var(--border-strong); } }
"""

UI_LIVE_JS = r"""
(() => {
  "use strict";
  if (typeof state === "undefined") return;
  const h = (tag, attrs, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") n.className = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (v !== null && v !== undefined) n.setAttribute(k, v);
    }
    kids.forEach((c) => c !== null && c !== undefined && n.append(c));
    return n;
  };
  const say = (msg, kind) => {
    const host = document.querySelector(".toast-host");
    if (!host) return;
    const t = h("div", { class: "toast toast-" + (kind || "ok") }, h("span", { class: "toast-tag" }, kind === "err" ? "ERR" : kind === "warn" ? "WARN" : "OK"), h("span", {}, msg));
    host.append(t);
    requestAnimationFrame(() => t.classList.add("in"));
    setTimeout(() => { t.classList.remove("in"); setTimeout(() => t.remove(), 250); }, 3200);
  };
  const dock = document.querySelector(".dock");
  const vp = el("art-viewport");
  const GLYPHS = "@#%&8BWM*oahkbdpqwmZO0QLCJUYXzcvunxrjft/|()1{}[]?-_+~<>i!lI;:,^";

  // ================= webcam mode =================
  const cam = { on: false, stream: null, video: null, canvas: null, frames: 0, t0: 0, busy: false };
  const pill = h("div", { class: "live-pill", "aria-live": "polite" }, h("i", {}), h("span", {}, "LIVE"));
  el("stage-grid").append(pill);

  async function camStart() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { say("This browser has no camera access", "err"); return; }
    try {
      cam.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
    } catch (e) {
      say(e && e.name === "NotAllowedError" ? "Camera permission was denied" : "No camera available", "err");
      return;
    }
    cam.video = h("video", { playsinline: "", muted: "" });
    cam.video.srcObject = cam.stream;
    await cam.video.play();
    cam.canvas = document.createElement("canvas");
    cam.on = true; cam.frames = 0; cam.t0 = performance.now();
    if (state.animTimer) stopAnimation();
    vp.classList.add("is-live");
    vp.querySelectorAll(".cmp-layer").forEach((n) => n.remove());
    pill.classList.add("on");
    syncCamBtn();
    say("Camera on: every style and setting applies live");
    camLoop();
  }
  function camStop() {
    cam.on = false;
    if (cam.stream) cam.stream.getTracks().forEach((t) => t.stop());
    cam.stream = null;
    pill.classList.remove("on");
    vp.classList.remove("is-live");
    syncCamBtn();
    performRender();
  }
  async function camLoop() {
    if (!cam.on) return;
    const v = cam.video;
    if (v.videoWidth) {
      // mirror like a selfie camera, cap at 480px wide to keep latency low
      const w = Math.min(480, v.videoWidth), hgt = Math.round(w * v.videoHeight / v.videoWidth);
      cam.canvas.width = w; cam.canvas.height = hgt;
      const ctx = cam.canvas.getContext("2d");
      ctx.setTransform(-1, 0, 0, 1, w, 0);
      ctx.drawImage(v, 0, 0, w, hgt);
      const blob = await new Promise((r) => cam.canvas.toBlob(r, "image/jpeg", 0.8));
      if (blob && cam.on) {
        const fd = buildFormData();
        fd.delete("sample");
        fd.delete("file");
        fd.set("file", new File([blob], "webcam.jpg", { type: "image/jpeg" }));
        fd.set("crop_to_face", "false");
        try {
          const resp = await fetch("/api/render", { method: "POST", body: fd });
          const data = await resp.json();
          if (!resp.ok) throw new Error(data.detail || "render failed");
          if (cam.on) {
            vp.querySelectorAll("pre").forEach((p) => p.remove());
            vp.insertAdjacentHTML("afterbegin", data.html_fragment);
            applyZoom();
            state.lastResult = data;
            cam.frames++;
            const fps = cam.frames / ((performance.now() - cam.t0) / 1000);
            pill.lastChild.textContent = "LIVE · " + fps.toFixed(1) + " FPS · " + data.width + "×" + data.height;
          }
        } catch (e) {
          say("Live render failed: " + e.message, "err");
          camStop();
          return;
        }
      }
    }
    requestAnimationFrame(camLoop);
  }
  function camToggle() { cam.on ? camStop() : camStart(); }

  // keep the normal renderer from overwriting the live feed while the camera is on
  const prevRender = window.performRender;
  window.performRender = async function () { if (cam.on) return; return prevRender(); };

  // ================= living ASCII export =================
  // Read the rendered art (glyph + colour per cell) straight from the DOM.
  function readGrid() {
    const pre = vp.querySelector("pre");
    if (!pre) return null;
    const rows = [[]];
    const base = getComputedStyle(pre).color;
    const walk = (node, color, bg) => {
      for (const n of node.childNodes) {
        if (n.nodeType === 3) {
          for (const c of n.nodeValue) {
            if (c === "\n") rows.push([]);
            else rows[rows.length - 1].push({ c, color, bg });
          }
        } else if (n.nodeType === 1) {
          walk(n, n.style.color || color, n.style.backgroundColor || bg);
        }
      }
    };
    walk(pre, base, "");
    while (rows.length && rows[rows.length - 1].length === 0) rows.pop();
    const bgStyle = getComputedStyle(vp).backgroundColor;
    return { rows, font: getComputedStyle(pre).fontFamily, cols: Math.max(...rows.map((r) => r.length)), bg: bgStyle && bgStyle !== "rgba(0, 0, 0, 0)" ? bgStyle : "#000" };
  }

  const FX = {
    decode: { name: "Decode", note: "A scan sweeps in, glyphs scramble then lock", loop: false },
    glitch: { name: "Glitch", note: "Signal noise: flickering cells and torn rows", loop: true },
    rain: { name: "Rain", note: "Falling code columns reveal the image", loop: false },
    pulse: { name: "Pulse", note: "A brightness wave breathes through the art", loop: true },
    typewriter: { name: "Typewriter", note: "Printed line by line with a cursor", loop: false }
  };
  const rnd = (seed) => { const x = Math.sin(seed * 12.9898) * 43758.5453; return x - Math.floor(x); };

  function drawFrame(ctx, grid, cell, fx, p, frameNo) {
    const { rows, cols } = grid;
    const W = cols * cell.w, H = rows.length * cell.h;
    ctx.fillStyle = grid.bg;
    ctx.fillRect(0, 0, W, H);
    ctx.font = cell.font;
    ctx.textBaseline = "top";
    const FXL = window.asciiStudioFX;
    if (FXL) FXL.drawBackdrop(ctx, W, H, cell);
    const nR = rows.length;
    for (let y = 0; y < nR; y++) {
      const row = rows[y];
      for (let x = 0; x < row.length; x++) {
        if (!row[x].bg) continue;
        ctx.fillStyle = row[x].bg;
        ctx.fillRect(x * cell.w, y * cell.h, cell.w + 0.5, cell.h + 0.5);
      }
    }
    for (let y = 0; y < nR; y++) {
      const row = rows[y];
      let shift = 0;
      if (fx === "glitch" && rnd(y * 7 + Math.floor(frameNo / 3)) > 0.965) shift = Math.round((rnd(y + frameNo) - 0.5) * 8) * cell.w;
      for (let x = 0; x < row.length; x++) {
        let { c, color } = row[x];
        if (c === " ") continue;
        let alpha = 1;
        const k = (x + y * 0.9) / (cols + nR * 0.9);
        if (fx === "decode") {
          if (k > p) continue;
          if (k > p - 0.12) c = GLYPHS[(Math.random() * GLYPHS.length) | 0];
        } else if (fx === "rain") {
          const drop = rnd(x * 3.1) * 0.6;
          const front = (p * 1.6 - drop) * nR;
          if (y > front) continue;
          if (y > front - 3) { c = GLYPHS[(Math.random() * GLYPHS.length) | 0]; color = "#d7ffd9"; }
        } else if (fx === "typewriter") {
          const line = p * (nR + 2), cur = Math.floor(line);
          if (y > cur) continue;
          if (y === cur && x / cols > line - cur) continue;
        } else if (fx === "glitch") {
          if (rnd(x * 13 + y * 7 + frameNo) > 0.985) c = GLYPHS[(rnd(x + y + frameNo) * GLYPHS.length) | 0];
        } else if (fx === "pulse") {
          const wave = 0.5 + 0.5 * Math.sin((x / cols) * 6.28 - p * 6.28 * 2 + y / nR * 3);
          alpha = 0.35 + 0.65 * wave;
        }
        ctx.globalAlpha = alpha;
        ctx.fillStyle = color;
        ctx.fillText(c, x * cell.w + shift, y * cell.h);
      }
    }
    ctx.globalAlpha = 1;
    if (fx === "typewriter") {
      const line = p * (nR + 2), cur = Math.floor(line);
      if (cur < nR && frameNo % 16 < 9) {
        ctx.fillStyle = "#ff5a1f";
        ctx.fillRect(Math.min(cols - 1, (line - cur) * cols) * cell.w, cur * cell.h, cell.w, cell.h);
      }
    }
    if (fx === "glitch") {
      ctx.fillStyle = "rgba(0,0,0,0.18)";
      for (let y = 0; y < H; y += 3) ctx.fillRect(0, y, W, 1);
    }
    if (FXL) FXL.post(ctx, W, H, frameNo, cell);
  }

  // Still PNG of the current art with post effects and backdrop applied (large, for crisp output).
  async function snapshot() {
    if (window.asciiStudioFX) await window.asciiStudioFX.ready();
    const grid = readGrid();
    if (!grid) throw new Error("nothing rendered");
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    const fs = Math.max(10, Math.round(Math.min(28, 2400 / grid.cols)));
    const font = fs + "px " + grid.font;
    ctx.font = font;
    const cell = { w: Math.ceil(ctx.measureText("M").width), h: Math.ceil(fs * 1.05), font };
    canvas.width = grid.cols * cell.w;
    canvas.height = grid.rows.length * cell.h;
    drawFrame(ctx, grid, cell, "none", 1, 0);
    const blob = await new Promise((r) => canvas.toBlob(r, "image/png"));
    const url = URL.createObjectURL(blob);
    const a = h("a", { href: url, download: "ascii_art_fx.png" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  const living = (() => {
    let fx = "decode", grid = null, cell = null, raf = 0, recording = false;
    const canvas = h("canvas", { "aria-label": "Living ASCII preview" });
    const fxList = h("div", { class: "fx-list", role: "radiogroup", "aria-label": "Effect" });
    const dur = h("select", { "aria-label": "Duration" }, ...[3, 5, 8].map((s) => h("option", { value: String(s) }, s + " seconds")));
    dur.value = "5";
    const size = h("select", { "aria-label": "Output size" }, h("option", { value: "1" }, "Standard"), h("option", { value: "2" }, "Large (2×)"));
    const bar = h("span", {});
    const recBtn = h("button", { type: "button", class: "primary rec-btn", onclick: record }, "Record video");
    Object.entries(FX).forEach(([id, f]) => fxList.append(h("button", { type: "button", role: "radio", "data-fx": id,
      onclick: () => { fx = id; sync(); restart(); } }, h("span", {}, f.name), h("small", {}, f.note))));
    function sync() {
      fxList.querySelectorAll("button").forEach((b) => { const on = b.dataset.fx === fx; b.classList.toggle("on", on); b.setAttribute("aria-checked", String(on)); });
    }
    const box = h("div", { class: "modal living", role: "dialog", "aria-modal": "true", "aria-label": "Living ASCII export" },
      h("div", { class: "modal-head" }, h("span", {}, "// LIVING ASCII"), h("kbd", {}, "Esc")),
      h("div", { class: "living-body" },
        h("div", { class: "living-stage" }, canvas),
        h("div", { class: "living-side" }, h("h3", {}, "/ EFFECT"), fxList,
          h("label", {}, "Duration", dur), h("label", {}, "Size", size), recBtn,
          h("div", { class: "rec-bar" }, bar),
          h("div", { class: "living-note" }, "Records the current art as a video loop. MP4 where the browser supports it, WebM otherwise."))));
    const scrim = h("div", { class: "modal-scrim", onmousedown: (e) => { if (e.target === scrim && !recording) close(); } }, box);
    scrim.addEventListener("keydown", (e) => { if (e.key === "Escape" && !recording) { e.preventDefault(); close(); } });
    document.body.append(scrim);

    function setup() {
      grid = readGrid();
      if (!grid) return false;
      const scale = parseInt(size.value, 10);
      const fs = Math.max(6, Math.round(Math.min(14, 1100 / grid.cols) * scale));
      const probe = canvas.getContext("2d");
      const font = fs + "px " + grid.font;
      probe.font = font;
      cell = { w: Math.ceil(probe.measureText("M").width), h: Math.ceil(fs * 1.05), font };
      canvas.width = grid.cols * cell.w;
      canvas.height = grid.rows.length * cell.h;
      return true;
    }
    function restart() {
      cancelAnimationFrame(raf);
      if (!setup()) return;
      const ctx = canvas.getContext("2d");
      const seconds = parseFloat(dur.value);
      let t0 = performance.now(), n = 0;
      const loop = (now) => {
        let p = (now - t0) / (seconds * 1000);
        if (p >= 1) { t0 = now; p = 0; }
        drawFrame(ctx, grid, cell, fx, p, n++);
        raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
    }
    dur.addEventListener("change", restart);
    size.addEventListener("change", restart);

    async function record() {
      if (window.asciiStudioFX) await window.asciiStudioFX.ready();
      if (recording || !setup()) return;
      if (typeof MediaRecorder === "undefined" || !canvas.captureStream) { say("Video recording is not supported in this browser", "err"); return; }
      const types = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm"];
      const mime = types.find((t) => MediaRecorder.isTypeSupported(t));
      if (!mime) { say("No supported video format in this browser", "err"); return; }
      cancelAnimationFrame(raf);
      recording = true;
      recBtn.disabled = true;
      recBtn.textContent = "Recording...";
      // Frames are pushed explicitly (captureStream(0) + requestFrame) so every drawn frame
      // reaches the encoder exactly once; timing is paced at 30 fps on the wall clock.
      const stream = canvas.captureStream(0);
      const track = stream.getVideoTracks()[0];
      const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 8000000 });
      const chunks = [];
      rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      const done = new Promise((r) => { rec.onstop = r; });
      const ctx = canvas.getContext("2d");
      const seconds = parseFloat(dur.value);
      const total = Math.round(seconds * 30);
      if (document.hidden) say("Keep this tab visible while recording", "warn");
      try {
        rec.start();
        const t0 = performance.now();
        for (let i = 0; i <= total; i++) {
          drawFrame(ctx, grid, cell, fx, i / total, i);
          if (track.requestFrame) track.requestFrame();
          bar.style.width = (100 * i / total).toFixed(1) + "%";
          const wait = t0 + (i + 1) * (1000 / 30) - performance.now();
          await new Promise((r) => setTimeout(r, Math.max(0, wait)));
        }
        rec.stop();
        await done;
        const ext = mime.startsWith("video/mp4") ? "mp4" : "webm";
        const url = URL.createObjectURL(new Blob(chunks, { type: mime.split(";")[0] }));
        const a = h("a", { href: url, download: "living_ascii_" + fx + "." + ext });
        document.body.append(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 4000);
        say("Exported living ASCII (" + FX[fx].name + ", " + ext.toUpperCase() + ")");
      } catch (e) {
        say("Recording failed: " + (e && e.message ? e.message : e), "err");
        if (rec.state !== "inactive") rec.stop();
      } finally {
        stream.getTracks().forEach((t) => t.stop());
        recording = false;
        recBtn.disabled = false;
        recBtn.textContent = "Record video";
        bar.style.width = "0";
        restart();
      }
    }
    async function open() {
      if (!vp.querySelector("pre")) { say("Render something first", "warn"); return; }
      if (window.asciiStudioFX) await window.asciiStudioFX.ready();
      if (state.animated) { say("Living ASCII works on still images; animated sources already export as GIF/MP4", "warn"); return; }
      sync();
      scrim.classList.add("open");
      fxList.querySelector("button.on").focus();
      restart();
    }
    function close() { cancelAnimationFrame(raf); scrim.classList.remove("open"); }
    return { open };
  })();

  // ================= wiring: dock, palette, keys =================
  const camBtn = h("button", { type: "button", class: "rec", title: "Webcam live mode (W)", "aria-pressed": "false", onclick: camToggle },
    h("span", { class: "ico", "aria-hidden": "true" }, "●"), h("span", { class: "lbl" }, "Webcam"));
  const liveBtn = h("button", { type: "button", title: "Living ASCII video export (L)", onclick: () => living.open() },
    h("span", { class: "ico", "aria-hidden": "true" }, "▶"), h("span", { class: "lbl" }, "Living ASCII"));
  function syncCamBtn() { camBtn.classList.toggle("on", cam.on); camBtn.setAttribute("aria-pressed", String(cam.on)); }
  if (dock) {
    dock.insertBefore(camBtn, dock.children[1]);
    dock.append(liveBtn);
  }
  document.addEventListener("keydown", (e) => {
    const t = e.target;
    if (e.ctrlKey || e.metaKey || e.altKey || (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName))) return;
    if (document.querySelector(".modal-scrim.open")) return;
    if (e.key === "w" || e.key === "W") camToggle();
    else if (e.key === "l" || e.key === "L") living.open();
  });
  window.addEventListener("beforeunload", () => { if (cam.stream) cam.stream.getTracks().forEach((t) => t.stop()); });
  window.asciiStudioLive = { camToggle, openLiving: () => living.open(), snapshot };
})();
"""
