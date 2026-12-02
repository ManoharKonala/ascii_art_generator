"""Pro layer for the web studio: categorised style library with favourites, post effects,
and an image backdrop behind the art.

Post effects run in the browser on top of the rendered art (CSS on screen, canvas for exports),
so changing them never triggers a server render. ``window.asciiStudioFX`` exposes the same
effects to the living-ASCII recorder and the PNG snapshot so exports match the screen.
"""

UI_PRO_CSS = r"""
    /* glyph-heavy modes need a font that has every shape at the same advance width */
    .art-viewport[data-glyphs="ext"] pre, .deck-thumb[data-glyphs="ext"] pre { font-family: "Cascadia Mono", "DejaVu Sans Mono", Consolas, monospace; }

    /* ---------- post effects (on the art box itself, so they follow pan and zoom) ---------- */
    .art-viewport pre { position: relative; isolation: isolate; }
    /* declared on every span so currentColor resolves to each glyph's own colour */
    .art-viewport pre, .art-viewport pre span { text-shadow: var(--fx-ts, none) !important; }
    .tabs { display: grid !important; grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .tab-btn { min-width: 0; padding-inline: 4px !important; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .art-viewport pre::after { content: ""; position: absolute; inset: 0; pointer-events: none; z-index: 2;
      background-image: var(--fx-scan, none), var(--fx-vig, none), var(--fx-crt, none), var(--fx-grain, none);
      background-position: 0 0, center, center, var(--fx-gx, 0) var(--fx-gy, 0);
      background-size: 100% 3px, 100% 100%, 100% 100%, 128px 128px;
      box-shadow: var(--fx-crt-shadow, none); border-radius: var(--fx-radius, 0); }
    .art-viewport pre::before { content: ""; position: absolute; inset: 0; z-index: -1; pointer-events: none;
      background: var(--bd-img, none) center / 100% 100% no-repeat; opacity: var(--bd-op, 0);
      filter: blur(var(--bd-blur, 0)); clip-path: inset(0); }
    .art-viewport.fx-crt pre { border-radius: var(--fx-radius, 0); filter: contrast(1.08) saturate(1.15); animation: fx-flicker 4s steps(1) infinite; }
    .art-viewport.fx-glitch pre { animation: fx-glitch var(--fx-glitch-dur, 2.6s) steps(1) infinite; }
    .art-viewport.fx-glitch.fx-crt pre { animation: fx-glitch var(--fx-glitch-dur, 2.6s) steps(1) infinite, fx-flicker 4s steps(1) infinite; }
    @keyframes fx-flicker { 0%, 100% { opacity: 1; } 31% { opacity: 0.94; } 33% { opacity: 1; } 71% { opacity: 0.97; } }
    @keyframes fx-glitch {
      0%, 100% { transform: none; clip-path: none; }
      7% { transform: translate(-0.6em, 0) skewX(-4deg); clip-path: inset(18% 0 61% 0); }
      9% { transform: translate(0.5em, 0); clip-path: inset(54% 0 22% 0); }
      11% { transform: none; clip-path: none; }
      52% { transform: translate(0.3em, 0); clip-path: inset(72% 0 8% 0); filter: hue-rotate(70deg); }
      54% { transform: none; clip-path: none; filter: none; }
    }
    @media (prefers-reduced-motion: reduce) { .art-viewport.fx-crt pre, .art-viewport.fx-glitch pre { animation: none; } }

    /* ---------- effects tab ---------- */
    .fx-panel { display: grid; gap: 6px; }
    .fx-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: 4px 10px; padding: 9px 10px;
      border: 1px solid var(--border); border-radius: 8px; background: var(--panel-alt); }
    .fx-row.on { border-color: var(--border-strong); background: var(--bg); }
    .fx-row b { font-weight: 500; font-size: 12.5px; }
    .fx-row small { grid-column: 1 / -1; color: var(--muted); font-size: 11px; line-height: 1.35; }
    .fx-row input[type="range"] { grid-column: 1 / -1; width: 100%; display: none; }
    .fx-row.on input[type="range"] { display: block; }
    .switch { position: relative; width: 34px; height: 20px; flex: none; padding: 0 !important; border-radius: 999px !important;
      background: var(--border-strong) !important; border: 0 !important; }
    .switch::after { content: ""; position: absolute; left: 3px; top: 3px; width: 14px; height: 14px; border-radius: 50%; background: var(--bg); transition: transform 0.15s; }
    .switch[aria-checked="true"] { background: var(--accent) !important; }
    .switch[aria-checked="true"]::after { transform: translateX(14px); background: #fff; }
    .fx-actions { display: flex; gap: 6px; margin-top: 4px; }
    .fx-actions button { flex: 1; font-size: 12px; }
    .bd-modes { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
    .bd-modes button { font-size: 12px; padding: 8px; }
    .bd-modes button.on { border-color: var(--fg); box-shadow: inset 0 0 0 1px var(--fg); }
    .fx-label { display: grid; gap: 6px; font-size: 12px; margin-top: 10px; }
    .fx-note { font-size: 11px; color: var(--muted); line-height: 1.45; margin-top: 8px; }
    .tab-btn .fx-dot[hidden] { display: none; }
    .tab-btn .fx-dot { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--accent); margin-left: 5px; vertical-align: middle; }

    /* ---------- style library ---------- */
    .deck-group { grid-column: 1 / -1; display: flex; align-items: baseline; justify-content: space-between; margin: 10px 2px 0;
      font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); }
    .deck-group:first-child { margin-top: 0; }
    .deck-group span { letter-spacing: 0; text-transform: none; }
    .deck-group[hidden] { display: none; }
    .deck-card { position: relative; }
    .deck-star { position: absolute; right: 6px; top: 6px; z-index: 2; width: 22px; height: 22px; display: grid; place-items: center;
      border-radius: 50%; font-size: 12px; line-height: 1; color: #fff; background: rgba(0, 0, 0, 0.55); opacity: 0; transition: opacity 0.12s; }
    .deck-card:hover .deck-star, .deck-card:focus-visible .deck-star, .deck-star.on { opacity: 1; }
    .deck-star.on { color: var(--accent); }
    .deck-tag { display: inline-block; margin-left: 2px; }
    /* 16 modes no longer fit in one row: fade the edge so it reads as scrollable */
    .chips { -webkit-mask-image: linear-gradient(90deg, #000 88%, transparent); mask-image: linear-gradient(90deg, #000 88%, transparent); padding-right: 40px; }
"""

UI_PRO_JS = r"""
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
  const store = {
    get(k, d) { try { const v = localStorage.getItem("ascii_studio." + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
    set(k, v) { try { localStorage.setItem("ascii_studio." + k, JSON.stringify(v)); } catch (_) { /* private mode */ } }
  };
  const vp = el("art-viewport");
  const EXT_GLYPH_MODES = new Set(["cross", "diamond", "diagonal", "quadrant", "mosaic"]);

  // =====================================================================
  // Post effects
  // =====================================================================
  const FX_DEFS = [
    ["bloom", "Glow", "Soft light around every character, like a bright screen.", 0.5],
    ["chroma", "Chromatic split", "Red and cyan fringes, like a misaligned old monitor.", 0.4],
    ["scan", "Scanlines", "Thin dark lines across the art, like a CRT display.", 0.45],
    ["vignette", "Vignette", "Darkens the edges to pull focus to the middle.", 0.5],
    ["crt", "CRT screen", "Rounded glass screen with a faint flicker and edge shading.", 0.5],
    ["grain", "Film grain", "Animated noise on top, like film or a camera sensor.", 0.35],
    ["glitch", "Glitch", "Rows tear and jump now and then. Strength makes it happen more often.", 0.5]
  ];
  const fx = Object.assign(Object.fromEntries(FX_DEFS.map(([id, , , d]) => [id, { on: false, s: d }])), store.get("fx", {}));
  const backdrop = Object.assign({ mode: "none", op: 0.45 }, store.get("backdrop", {}));
  const anyFx = () => FX_DEFS.some(([id]) => fx[id] && fx[id].on);
  const fxActive = () => anyFx() || backdrop.mode !== "none";

  // grain texture, regenerated when the strength changes
  let grainUrl = "", grainFor = -1, grainTimer = 0;
  function grainTexture(s) {
    if (grainFor === s && grainUrl) return grainUrl;
    const c = document.createElement("canvas");
    c.width = c.height = 128;
    const g = c.getContext("2d");
    const img = g.createImageData(128, 128);
    const a = Math.round(30 + 110 * s);
    for (let i = 0; i < img.data.length; i += 4) {
      const v = Math.random() < 0.5 ? 0 : 255;
      img.data[i] = img.data[i + 1] = img.data[i + 2] = v;
      img.data[i + 3] = Math.random() * a;
    }
    g.putImageData(img, 0, 0);
    grainFor = s;
    grainUrl = c.toDataURL("image/png");
    grainCanvas = c;
    return grainUrl;
  }
  let grainCanvas = null;

  function applyCss() {
    const S = vp.style;
    const set = (k, v) => (v === null ? S.removeProperty(k) : S.setProperty(k, v));
    const shadows = [];
    if (fx.bloom.on) shadows.push("0 0 " + (0.2 + 0.7 * fx.bloom.s).toFixed(2) + "em currentColor");
    if (fx.chroma.on) {
      const d = (0.04 + 0.16 * fx.chroma.s).toFixed(3) + "em";
      shadows.push("-" + d + " 0 rgba(255, 40, 90, 0.75)", d + " 0 rgba(0, 220, 255, 0.75)");
    }
    set("--fx-ts", shadows.length ? shadows.join(", ") : null);
    set("--fx-scan", fx.scan.on ? "linear-gradient(rgba(0,0,0,0) 0 1px, rgba(0,0,0," + (0.15 + 0.5 * fx.scan.s).toFixed(2) + ") 1px 3px)" : null);
    set("--fx-vig", fx.vignette.on ? "radial-gradient(ellipse at center, rgba(0,0,0,0) " + Math.round(62 - 30 * fx.vignette.s) + "%, rgba(0,0,0," + (0.45 + 0.5 * fx.vignette.s).toFixed(2) + ") 100%)" : null);
    if (fx.crt.on) {
      const s = fx.crt.s;
      set("--fx-crt", "radial-gradient(ellipse 90% 70% at 30% 15%, rgba(255,255,255," + (0.02 + 0.04 * s).toFixed(3) + "), rgba(255,255,255,0) 70%)");
      set("--fx-crt-shadow", "inset 0 0 " + Math.round(30 + 60 * s) + "px rgba(0,0,0," + (0.6 + 0.35 * s).toFixed(2) + ")");
      set("--fx-radius", Math.round(8 + 28 * s) + "px");
    } else { set("--fx-crt", null); set("--fx-crt-shadow", null); set("--fx-radius", null); }
    set("--fx-grain", fx.grain.on ? 'url("' + grainTexture(Math.round(fx.grain.s * 20) / 20) + '")' : null);
    set("--fx-glitch-dur", (4.2 - 3.2 * fx.glitch.s).toFixed(2) + "s");
    vp.classList.toggle("fx-crt", fx.crt.on);
    vp.classList.toggle("fx-glitch", fx.glitch.on);
    clearInterval(grainTimer);
    if (fx.grain.on && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      grainTimer = setInterval(() => {
        if (document.hidden) return;
        set("--fx-gx", Math.round(Math.random() * 128) + "px");
        set("--fx-gy", Math.round(Math.random() * 128) + "px");
      }, 90);
    }
    const dot = document.querySelector('.tab-btn[data-tab="fx"] .fx-dot');
    if (dot) dot.hidden = !fxActive();
  }

  // ---------- backdrop (source image behind the glyphs) ----------
  let bdImg = null, bdKey = "";
  function sourceUrl() {
    const f = state.uploadedFile;
    if (f) return f.type && f.type.startsWith("image/") ? state.uploadedUrl : null;
    return state.sampleName ? "/api/sample/" + encodeURIComponent(state.sampleName) : null;
  }
  async function backdropSource() {
    let url = sourceUrl();
    if (!url || state.animated) return null;
    const cfg = getCurrentConfigDict();
    const box = state.lastResult && state.lastResult.face_box;
    const crop = cfg.crop_to_face && Array.isArray(box) && box.length === 4 ? box : null;
    const key = url + "|" + (crop ? crop.join(",") : "");
    if (key === bdKey && bdImg) return bdImg;
    const img = new Image();
    img.src = url;
    await img.decode();
    let out = img;
    if (crop) {
      const c = document.createElement("canvas");
      c.width = crop[2]; c.height = crop[3];
      c.getContext("2d").drawImage(img, crop[0], crop[1], crop[2], crop[3], 0, 0, crop[2], crop[3]);
      out = new Image();
      out.src = c.toDataURL("image/png");
      await out.decode();
    }
    bdKey = key;
    bdImg = out;
    return out;
  }
  async function applyBackdrop() {
    const S = vp.style;
    if (backdrop.mode === "none") { ["--bd-img", "--bd-op", "--bd-blur"].forEach((k) => S.removeProperty(k)); return; }
    let img = null;
    try { img = await backdropSource(); } catch (_) { img = null; }
    if (!img) { S.removeProperty("--bd-img"); return; }
    S.setProperty("--bd-img", 'url("' + img.src + '")');
    S.setProperty("--bd-op", String(backdrop.op));
    S.setProperty("--bd-blur", backdrop.mode === "blur" ? "1.4em" : "0px");
  }

  function persist() { store.set("fx", fx); store.set("backdrop", backdrop); }
  function refreshArt() {
    const mode = el("mode-select").value;
    vp.dataset.glyphs = EXT_GLYPH_MODES.has(mode) ? "ext" : "";
    applyBackdrop();
  }

  // ---------- canvas versions for exports (used by the living-ASCII recorder and snapshots) ----------
  function tinted(src, color) {
    const c = document.createElement("canvas");
    c.width = src.width; c.height = src.height;
    const g = c.getContext("2d");
    g.drawImage(src, 0, 0);
    g.globalCompositeOperation = "multiply";
    g.fillStyle = color;
    g.fillRect(0, 0, c.width, c.height);
    g.globalCompositeOperation = "destination-in";
    g.drawImage(src, 0, 0);
    return c;
  }
  function copyOf(canvas) {
    const c = document.createElement("canvas");
    c.width = canvas.width; c.height = canvas.height;
    c.getContext("2d").drawImage(canvas, 0, 0);
    return c;
  }
  const rnd = (seed) => { const x = Math.sin(seed * 78.233) * 43758.5453; return x - Math.floor(x); };
  function drawBackdrop(ctx, W, H, cell) {
    if (backdrop.mode === "none" || !bdImg) return;
    ctx.save();
    ctx.globalAlpha = backdrop.op;
    if (backdrop.mode === "blur") ctx.filter = "blur(" + Math.round(cell.h * 1.4) + "px)";
    ctx.drawImage(bdImg, 0, 0, W, H);
    ctx.restore();
  }
  function post(ctx, W, H, frameNo, cell) {
    const canvas = ctx.canvas;
    if (fx.glitch.on) {
      const rate = 0.03 + 0.12 * fx.glitch.s;
      const band = Math.floor(frameNo / 4);
      if (rnd(band) < rate * 4) {
        const src = copyOf(canvas);
        for (let i = 0; i < 3; i++) {
          const y = Math.floor(rnd(band * 3 + i) * H), bh = Math.max(cell.h, Math.floor(rnd(band * 5 + i) * H * 0.12));
          const dx = Math.round((rnd(band * 7 + i) - 0.5) * cell.w * 10);
          ctx.drawImage(src, 0, y, W, bh, dx, y, W, bh);
        }
      }
    }
    if (fx.chroma.on) {
      const src = copyOf(canvas), d = Math.max(1, Math.round(cell.h * (0.04 + 0.16 * fx.chroma.s)));
      ctx.save();
      ctx.globalCompositeOperation = "screen";
      ctx.globalAlpha = 0.75;
      ctx.drawImage(tinted(src, "#ff285a"), -d, 0);
      ctx.drawImage(tinted(src, "#00dcff"), d, 0);
      ctx.restore();
    }
    if (fx.bloom.on) {
      const src = copyOf(canvas);
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.globalAlpha = 0.35 + 0.4 * fx.bloom.s;
      ctx.filter = "blur(" + Math.max(1, Math.round(cell.h * (0.2 + 0.7 * fx.bloom.s))) + "px)";
      ctx.drawImage(src, 0, 0);
      ctx.restore();
    }
    if (fx.scan.on) {
      ctx.fillStyle = "rgba(0,0,0," + (0.15 + 0.5 * fx.scan.s).toFixed(2) + ")";
      for (let y = 1; y < H; y += 3) ctx.fillRect(0, y, W, 2);
    }
    if (fx.grain.on) {
      grainTexture(Math.round(fx.grain.s * 20) / 20);
      if (grainCanvas) {
        ctx.save();
        const pat = ctx.createPattern(grainCanvas, "repeat");
        ctx.translate(-(rnd(frameNo) * 128) | 0, -(rnd(frameNo + 9) * 128) | 0);
        ctx.fillStyle = pat;
        ctx.fillRect(0, 0, W + 128, H + 128);
        ctx.restore();
      }
    }
    if (fx.vignette.on) {
      const g = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * (0.62 - 0.3 * fx.vignette.s) * 0.5, W / 2, H / 2, Math.hypot(W, H) / 2);
      g.addColorStop(0, "rgba(0,0,0,0)");
      g.addColorStop(1, "rgba(0,0,0," + (0.45 + 0.5 * fx.vignette.s).toFixed(2) + ")");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, W, H);
    }
    if (fx.crt.on) {
      const s = fx.crt.s, r = Math.round((8 + 28 * s) * (cell.h / 9));
      const g = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.35, W / 2, H / 2, Math.hypot(W, H) / 2);
      g.addColorStop(0, "rgba(0,0,0,0)");
      g.addColorStop(1, "rgba(0,0,0," + (0.6 + 0.35 * s).toFixed(2) + ")");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, W, H);
      const hl = ctx.createRadialGradient(W * 0.3, H * 0.15, 0, W * 0.3, H * 0.15, Math.max(W, H) * 0.7);
      hl.addColorStop(0, "rgba(255,255,255," + (0.02 + 0.04 * s).toFixed(3) + ")");
      hl.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = hl;
      ctx.fillRect(0, 0, W, H);
      ctx.save();
      ctx.globalCompositeOperation = "destination-in";
      ctx.beginPath();
      ctx.roundRect(0, 0, W, H, r);
      ctx.fill();
      ctx.restore();
    }
  }
  window.asciiStudioFX = { active: fxActive, drawBackdrop, post, ready: () => (backdrop.mode === "none" ? Promise.resolve() : backdropSource().catch(() => null)) };

  // ---------- the Effects tab ----------
  const tabs = document.querySelector(".tabs");
  const tabBtn = h("button", { class: "tab-btn", type: "button", "data-tab": "fx" }, "4:FX", h("span", { class: "fx-dot", hidden: "" }));
  tabs.append(tabBtn);
  tabBtn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === tabBtn));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("hidden-panel", p.id !== "tab-fx"));
  });

  const rows = FX_DEFS.map(([id, name, note]) => {
    const sw = h("button", { type: "button", class: "switch", role: "switch", "aria-checked": String(fx[id].on), "aria-label": name });
    const range = h("input", { type: "range", min: "0", max: "1", step: "0.05", value: String(fx[id].s), "aria-label": name + " strength" });
    const row = h("div", { class: "fx-row" + (fx[id].on ? " on" : "") }, h("b", {}, name), sw, h("small", {}, note), range);
    sw.addEventListener("click", () => {
      fx[id].on = !fx[id].on;
      sw.setAttribute("aria-checked", String(fx[id].on));
      row.classList.toggle("on", fx[id].on);
      applyCss(); persist();
    });
    range.addEventListener("input", () => { fx[id].s = parseFloat(range.value); applyCss(); persist(); });
    return { id, row, sw, range };
  });
  function syncRows() {
    rows.forEach(({ id, row, sw, range }) => {
      sw.setAttribute("aria-checked", String(fx[id].on));
      row.classList.toggle("on", fx[id].on);
      range.value = String(fx[id].s);
    });
  }
  const LOOKS = {
    "Retro CRT": { scan: 0.5, crt: 0.6, bloom: 0.4, vignette: 0.4 },
    "VHS glitch": { chroma: 0.55, glitch: 0.5, grain: 0.4, scan: 0.3 },
    "Clean": {}
  };
  const lookBtns = Object.entries(LOOKS).map(([name, look]) => h("button", { type: "button", onclick: () => {
    FX_DEFS.forEach(([id, , , d]) => { fx[id].on = id in look; fx[id].s = id in look ? look[id] : d; });
    syncRows(); applyCss(); persist();
    say(name === "Clean" ? "Effects off" : "Look: " + name);
  } }, name));

  const bdBtns = [["none", "None"], ["blur", "Blurred photo"], ["image", "Photo"]].map(([id, label]) =>
    h("button", { type: "button", "data-bd": id, "aria-pressed": String(backdrop.mode === id), class: backdrop.mode === id ? "on" : "", onclick: () => {
      backdrop.mode = id;
      bdBtns.forEach((b) => { const on = b.dataset.bd === id; b.classList.toggle("on", on); b.setAttribute("aria-pressed", String(on)); });
      applyBackdrop(); applyCss(); persist();
    } }, label));
  const bdRange = h("input", { type: "range", min: "0.05", max: "1", step: "0.05", value: String(backdrop.op), "aria-label": "Backdrop strength" });
  bdRange.addEventListener("input", () => { backdrop.op = parseFloat(bdRange.value); vp.style.setProperty("--bd-op", String(backdrop.op)); persist(); });

  const panel = h("div", { id: "tab-fx", class: "tab-panel hidden-panel" },
    h("div", { class: "section" }, h("h2", {}, "/ POST EFFECTS"),
      h("div", { class: "fx-panel" }, ...rows.map((r) => r.row)),
      h("div", { class: "fx-actions" }, ...lookBtns),
      h("div", { class: "fx-note" }, "Effects are instant (no re-render) and are included in Export PNG and Living ASCII videos.")),
    h("div", { class: "section" }, h("h2", {}, "/ BACKDROP"),
      h("div", { class: "bd-modes" }, ...bdBtns),
      h("label", { class: "fx-label" }, "Backdrop strength", bdRange),
      h("div", { class: "fx-note" }, "Shows your photo behind the characters. Try it with sparse styles such as Dots, Cross or Lines.")));
  const lastPanel = [...document.querySelectorAll(".tab-panel")].pop();
  lastPanel.after(panel);

  function say(msg, kind) {
    const host = document.querySelector(".toast-host");
    if (!host) return;
    const t = h("div", { class: "toast toast-" + (kind || "ok") }, h("span", { class: "toast-tag" }, kind === "warn" ? "WARN" : "OK"), h("span", {}, msg));
    host.append(t);
    requestAnimationFrame(() => t.classList.add("in"));
    setTimeout(() => { t.classList.remove("in"); setTimeout(() => t.remove(), 250); }, 2600);
  }

  // ---------- export PNG: with effects on, snapshot the canvas version instead of the plain server PNG ----------
  document.addEventListener("click", (e) => {
    const b = e.target.closest('.exp-btn[data-fmt="png"]');
    if (!b || !fxActive() || !window.asciiStudioLive || !window.asciiStudioLive.snapshot || state.animated) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    window.asciiStudioLive.snapshot().then(() => say("Exported PNG with effects")).catch((err) => say("Export failed: " + err, "warn"));
  }, true);

  // ---------- re-apply after every render ----------
  const prevRender = window.performRender;
  window.performRender = async function () { const r = await prevRender(); refreshArt(); return r; };
  el("mode-select").addEventListener("change", refreshArt);

  // =====================================================================
  // Style library: categories, tags, favourites
  // =====================================================================
  const MODE_NAMES = { ascii: "Characters", directional: "Edge strokes", half_block: "Half blocks", braille: "Braille", quadrant: "Quadrants",
    box_edge: "Box lines", halftone: "Halftone", mosaic: "Mosaic", lego: "Bricks", pixel: "Pixel art", dither: "1-bit dither",
    cross: "Cross", diamond: "Diamond", lines: "Lines", diagonal: "Diagonal", mixed: "Mixed glyphs" };
  const CATS = [
    ["ASCII & text", ["ascii", "directional", "mixed"]],
    ["Pixel & blocks", ["half_block", "quadrant", "pixel", "mosaic", "lego"]],
    ["Print & dither", ["halftone", "dither", "braille"]],
    ["Geometric", ["cross", "diamond", "lines", "diagonal", "box_edge"]]
  ];
  const catOf = (mode) => (CATS.find(([, m]) => m.includes(mode)) || ["More"])[0];
  let favs = new Set(store.get("favs", []));
  let savedOnly = false;
  const grid = document.querySelector("#styles-panel .deck");
  const seg = document.querySelector("#styles-panel .seg");
  if (!grid) return;

  function tagFor(p) {
    const colour = !p.color_mode || p.color_mode === "none" ? "Mono"
      : p.color_mode === "true_color" ? "Colour"
      : (p.color_palette || "palette").replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
    return (MODE_NAMES[p.render_mode] || p.render_mode) + " · " + colour;
  }
  function toggleFav(name, star) {
    favs.has(name) ? favs.delete(name) : favs.add(name);
    store.set("favs", [...favs]);
    star.classList.toggle("on", favs.has(name));
    star.textContent = favs.has(name) ? "★" : "☆";
    say(favs.has(name) ? "Saved " + name.replace(/_/g, " ") : "Removed from saved");
    if (savedOnly) applySaved();
  }
  function decorate(card) {
    const name = card.dataset.preset;
    const p = state.meta && state.meta.presets[name];
    if (!p || card.dataset.cat) return;
    card.dataset.cat = catOf(p.render_mode);
    const meta = card.querySelector(".deck-meta");
    if (meta) meta.textContent = tagFor(p);
    const thumb = card.querySelector(".deck-thumb");
    if (thumb && EXT_GLYPH_MODES.has(p.render_mode)) thumb.dataset.glyphs = "ext";
    const star = h("span", { class: "deck-star" + (favs.has(name) ? " on" : ""), "aria-hidden": "true", title: "Save style (S)" }, favs.has(name) ? "★" : "☆");
    star.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); toggleFav(name, star); });
    card.addEventListener("keydown", (e) => { if ((e.key === "s" || e.key === "S") && !e.ctrlKey && !e.metaKey) { e.preventDefault(); e.stopPropagation(); toggleFav(name, star); } });
    card.title = "Apply " + name.replace(/_/g, " ") + " (S to save)";
    card.append(star);
  }
  let obs = null;
  function group() {
    const cards = [...grid.querySelectorAll(".deck-card")];
    if (!cards.length) return;
    cards.forEach(decorate);
    grid.querySelectorAll(".deck-group").forEach((g) => g.remove());
    const order = CATS.map(([c]) => c).concat(["More"]);
    order.forEach((cat) => {
      const mine = cards.filter((c) => c.dataset.cat === cat);
      if (!mine.length) return;
      grid.append(h("div", { class: "deck-group", "data-cat": cat, role: "presentation" }, cat, h("span", {}, String(mine.length))));
      mine.forEach((c) => grid.append(c));
    });
    if (obs) obs.takeRecords();
    updateGroups();
  }
  function updateGroups() {
    grid.querySelectorAll(".deck-group").forEach((g) => {
      const vis = [...grid.querySelectorAll('.deck-card[data-cat="' + g.dataset.cat + '"]')].filter((c) => !c.hidden).length;
      g.hidden = vis === 0;
      g.querySelector("span").textContent = String(vis);
    });
  }
  function applySaved() {
    if (savedOnly) grid.querySelectorAll(".deck-card").forEach((c) => { if (!favs.has(c.dataset.preset)) c.hidden = true; });
    updateGroups();
    if (savedOnly && !favs.size) say("No saved styles yet: hover a style and click the star", "warn");
  }
  obs = new MutationObserver((recs) => {
    if (recs.some((r) => [...r.addedNodes].some((n) => n.classList && n.classList.contains("deck-card")))) group();
  });
  obs.observe(grid, { childList: true });
  group();

  if (seg) {
    const savedBtn = h("button", { type: "button", "aria-pressed": "false", "aria-label": "Saved styles", title: "Only your saved styles" }, "★");
    seg.append(savedBtn);
    seg.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b || b === savedBtn) return;
      savedOnly = false;
      savedBtn.classList.remove("on");
      savedBtn.setAttribute("aria-pressed", "false");
      setTimeout(updateGroups, 0);
    });
    savedBtn.addEventListener("click", () => {
      const all = seg.querySelector("button");
      if (all && all !== savedBtn) all.click();
      savedOnly = true;
      seg.querySelectorAll("button").forEach((b) => { const on = b === savedBtn; b.classList.toggle("on", on); b.setAttribute("aria-pressed", String(on)); });
      applySaved();
    });
  }
  const searchBox = document.querySelector("#styles-panel .style-search");
  if (searchBox) searchBox.addEventListener("input", () => setTimeout(() => applySaved(), 0));

  // mode chips: let a normal mouse wheel scroll the row sideways now that there are 16 modes
  const chips = document.querySelector(".chips");
  if (chips) chips.addEventListener("wheel", (e) => {
    if (Math.abs(e.deltaY) > Math.abs(e.deltaX) && chips.scrollWidth > chips.clientWidth) { chips.scrollLeft += e.deltaY; e.preventDefault(); }
  }, { passive: false });

  applyCss();
  refreshArt();
})();
"""
