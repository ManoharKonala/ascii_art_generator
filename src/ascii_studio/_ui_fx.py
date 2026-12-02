"""Motion layer for the web studio: intro splash, decode reveal, mode chips, window drop zone.

Loaded after ``_ui_plus``. Everything respects ``prefers-reduced-motion`` and degrades to the
static studio if it fails.
"""

UI_FX_CSS = r"""
    /* intro splash */
    .intro { position: fixed; inset: 0; z-index: 90; background: #000; color: #f2f2f2; display: grid;
      grid-template-rows: 1fr auto; overflow: hidden; transition: opacity 0.5s, visibility 0.5s; }
    .intro.gone { opacity: 0; visibility: hidden; }
    .intro canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
    .intro-veil { position: absolute; inset: 0; background: radial-gradient(ellipse at 30% 60%, rgba(0,0,0,0.92) 0%, rgba(0,0,0,0.55) 45%, transparent 75%); }
    .intro-copy { position: relative; align-self: end; padding: 0 clamp(20px, 7vw, 96px) clamp(32px, 9vh, 96px); max-width: 980px; }
    .intro-kicker { font-family: var(--mono); font-size: 11px; letter-spacing: 0.2em; color: #9a9a9a; margin-bottom: 18px; }
    .intro-kicker b { color: var(--accent); font-weight: 400; }
    .intro h1 { margin: 0; font-family: var(--mono); font-weight: 400; font-size: clamp(30px, 5.4vw, 72px); line-height: 1.08; letter-spacing: -0.03em; }
    .intro h1 .brace { color: #6b6b6b; }
    .intro h1 .word { display: inline-block; min-width: 1ch; }
    .intro h1 .caret { display: inline-block; width: 0.5em; height: 0.9em; background: var(--accent); vertical-align: -0.08em; margin-left: 2px;
      animation: blink 1s steps(2, start) infinite; }
    .intro p { margin: 22px 0 30px; max-width: 560px; color: #a8a8a8; font-size: 15px; line-height: 1.55; font-family: var(--sans); }
    .intro-cta { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    .intro-cta button { font-size: 14px; padding: 12px 22px; border-radius: 0; }
    .intro-cta .go { background: #fff; color: #000; border: 0; box-shadow: -4px 0 0 var(--accent); }
    .intro-cta .go:hover:not(:disabled) { background: #fff; color: #000; box-shadow: -8px 0 0 var(--accent); }
    .intro-cta .ghost { background: transparent; color: #ddd; border: 1px solid #3a3a3a; }
    .intro-cta .ghost:hover:not(:disabled) { background: #111; color: #fff; }
    .intro-cta kbd { margin-left: 8px; background: transparent; border-color: #bbb; color: #555; }
    .intro-stats { position: relative; display: flex; gap: 0; border-top: 1px solid #1c1c1c; font-family: var(--mono); font-size: 11px; color: #8a8a8a; }
    .intro-stats div { flex: 1; padding: 14px clamp(20px, 3vw, 40px); border-right: 1px solid #1c1c1c; }
    .intro-stats div:last-child { border-right: 0; }
    .intro-stats b { display: block; color: #fff; font-weight: 400; font-size: 20px; margin-bottom: 2px; }
    @media (max-width: 720px) { .intro-stats div:nth-child(n+3) { display: none; } }

    /* mode chips over the canvas */
    .stage-grid { position: relative; }
    .chips { position: absolute; left: 30px; right: 30px; bottom: 98px; z-index: 5; display: flex; gap: 6px; overflow-x: auto; scrollbar-width: none; pointer-events: none; }
    .chips::-webkit-scrollbar { display: none; }
    .chip { pointer-events: auto; flex: none; padding: 6px 11px; font-size: 12px; border-radius: 4px; color: #e8e8e8;
      background: rgba(0, 0, 0, 0.55); border: 1px solid rgba(255, 255, 255, 0.14); backdrop-filter: blur(6px); }
    .chip:hover:not(:disabled) { background: rgba(0, 0, 0, 0.75); color: #fff; border-color: rgba(255, 255, 255, 0.35); }
    .chip.on, .chip.on:hover:not(:disabled) { background: #000; color: #fff; border-color: #fff; box-shadow: inset 0 0 0 1px #fff; }

    /* window-wide drop zone */
    .dropveil { position: fixed; inset: 0; z-index: 80; display: none; place-items: center; background: color-mix(in srgb, var(--bg) 82%, transparent);
      backdrop-filter: blur(3px); }
    .dropveil.on { display: grid; }
    .dropveil div { padding: 46px 64px; border: 1px dashed var(--fg); border-radius: 16px; text-align: center; font-family: var(--mono); }
    .dropveil b { display: block; font-size: 28px; font-weight: 400; margin-bottom: 8px; }
    .dropveil span { color: var(--muted); font-size: 12px; }

    .brand { cursor: pointer; }
    @media (prefers-reduced-motion: reduce) { .intro h1 .caret { animation: none; } .intro { transition: none; } }
"""

UI_FX_JS = r"""
(() => {
  "use strict";
  if (typeof state === "undefined") return;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const h = (tag, attrs, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") n.className = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v);
    }
    kids.forEach((c) => c !== null && c !== undefined && n.append(c));
    return n;
  };
  const store = {
    get(k, d) { try { const v = localStorage.getItem("ascii_studio." + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
    set(k, v) { try { localStorage.setItem("ascii_studio." + k, JSON.stringify(v)); } catch (_) { /* unavailable */ } }
  };
  const RAMP = " .,:;-=+*x#%@";
  const GLYPHS = "@#%&8BWM*oahkbdpqwmZO0QLCJUYXzcvunxrjft/|()1{}[]?-_+~<>i!lI;:,^";

  // ---------- decode reveal: a scan sweeps the art, glyphs scramble then lock ----------
  let revealNext = true, revealRun = 0;
  function reveal() {
    const pre = el("art-viewport").querySelector("pre");
    if (!pre || reduce || state.animated) return;
    const walker = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT);
    const nodes = [];
    let row = 0, col = 0, cols = 1;
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const orig = n.nodeValue, t = new Float32Array(orig.length);
      for (let i = 0; i < orig.length; i++) {
        if (orig[i] === "\n") { row++; cols = Math.max(cols, col); col = 0; t[i] = -1; continue; }
        t[i] = col++ + row * 0.9;
      }
      nodes.push({ n, orig, t });
    }
    cols = Math.max(cols, col);
    const span = cols + row * 0.9 + 1;
    const my = ++revealRun, dur = 650, band = 0.12, t0 = performance.now();
    const step = (now) => {
      if (my !== revealRun) return;
      const p = Math.min(1, (now - t0) / dur) * (1 + band);
      for (const { n, orig, t } of nodes) {
        if (!n.isConnected) { revealRun++; return; }
        let s = "";
        for (let i = 0; i < orig.length; i++) {
          const c = orig[i];
          if (t[i] < 0 || c === " ") { s += c; continue; }
          const k = t[i] / span;
          s += k < p - band ? c : k < p ? GLYPHS[(Math.random() * GLYPHS.length) | 0] : " ";
        }
        n.nodeValue = s;
      }
      if (p < 1 + band) requestAnimationFrame(step);
      else for (const { n, orig } of nodes) n.nodeValue = orig;
    };
    requestAnimationFrame(step);
  }
  const armReveal = () => { revealNext = true; };
  ["preset-select", "mode-select", "style-select", "charset-select", "sample-select"].forEach((id) => el(id).addEventListener("change", armReveal));
  el("use-sample-btn").addEventListener("click", armReveal);
  el("file-input").addEventListener("change", armReveal);
  const prevRender = window.performRender;
  window.performRender = async function () {
    const want = revealNext;
    revealNext = false;
    await prevRender();
    if (want && state.lastResult) reveal();
  };

  // ---------- render-mode chips over the canvas ----------
  const chips = h("div", { class: "chips", role: "toolbar", "aria-label": "Render mode" });
  el("stage-grid").append(chips);
  const nice = (m) => m.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  function buildChips() {
    if (!state.meta || chips.childElementCount) return;
    state.meta.render_modes.forEach((m) => chips.append(h("button", { type: "button", class: "chip", "data-mode": m,
      onclick: () => { el("preset-select").value = "(custom)"; el("mode-select").value = m; el("mode-select").dispatchEvent(new Event("change")); } }, nice(m))));
    syncChips();
  }
  function syncChips() {
    const cur = el("mode-select").value;
    chips.querySelectorAll(".chip").forEach((c) => { const on = c.dataset.mode === cur; c.classList.toggle("on", on); c.setAttribute("aria-pressed", String(on)); });
  }
  el("mode-select").addEventListener("change", syncChips);
  const metaWait = setInterval(() => { if (state.meta) { clearInterval(metaWait); buildChips(); } }, 100);
  const chipsRender = window.performRender;
  window.performRender = async function () { await chipsRender(); syncChips(); };

  // ---------- window-wide drop zone ----------
  const veil = h("div", { class: "dropveil", "aria-hidden": "true" },
    h("div", {}, h("b", {}, "Drop to convert"), h("span", {}, "image · GIF · MP4 / MOV / WEBM")));
  document.body.append(veil);
  let depth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
  window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; depth++; veil.classList.add("on"); });
  window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) veil.classList.remove("on"); });
  window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener("drop", (e) => {
    depth = 0; veil.classList.remove("on");
    if (!hasFiles(e) || e.target.closest("#dropzone")) return;
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f) { revealNext = true; loadSelectedFile(f); }
  });

  // ---------- intro splash with a live ASCII field ----------
  const words = ["ASCII", "LEGO bricks", "Pixel art", "Braille", "Mosaic", "Halftone", "1-bit dither", "Cross-stitch", "Neon"];
  const word = h("span", { class: "word" }, words[0]);
  const go = h("button", { type: "button", class: "go" }, "Open the studio", h("kbd", {}, "Enter"));
  const intro = h("div", { class: "intro", role: "dialog", "aria-modal": "true", "aria-label": "Welcome to ASCII Studio" },
    h("canvas", { "aria-hidden": "true" }), h("div", { class: "intro-veil" }),
    h("div", { class: "intro-copy" },
      h("div", { class: "intro-kicker" }, h("b", {}, "✦ "), "ASCII STUDIO / STRUCTURE-AWARE TEXT ART"),
      h("h1", {}, "Turn images and video", h("br"), "into ", h("span", { class: "brace" }, "{"), word, h("span", { class: "caret" }), h("span", { class: "brace" }, "}")),
      h("p", {}, "Sixteen render modes, from Braille and halftone to LEGO bricks and 1-bit dither, with live effects, before/after compare and exports to TXT, ANSI, HTML, SVG, PNG, GIF and MP4. Runs locally; nothing leaves your machine."),
      h("div", { class: "intro-cta" }, go,
        h("button", { type: "button", class: "ghost", onclick: () => { close(); setTimeout(() => el("file-input").click(), 50); } }, "Upload an image"))),
    h("div", { class: "intro-stats" },
      h("div", {}, h("b", {}, "16"), "render modes"), h("div", {}, h("b", {}, "31"), "one-click styles"),
      h("div", {}, h("b", {}, "11"), "export formats"), h("div", {}, h("b", {}, "0"), "uploads to the cloud")));
  const canvas = intro.querySelector("canvas");
  let alive = true;
  function close() {
    if (!alive) return;
    alive = false;
    store.set("intro-seen", true);
    intro.classList.add("gone");
    setTimeout(() => intro.remove(), 600);
    document.removeEventListener("keydown", onKey, true);
  }
  function onKey(e) { if (e.key === "Enter" || e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); } }
  go.addEventListener("click", close);

  function runField() {
    const ctx = canvas.getContext("2d");
    let W = 0, H = 0, cw = 9, ch = 15, cols = 0, rows = 0;
    const resize = () => {
      const dpr = Math.min(2, devicePixelRatio || 1);
      W = canvas.clientWidth; H = canvas.clientHeight;
      canvas.width = W * dpr; canvas.height = H * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.font = "13px Consolas, 'Cascadia Mono', monospace";
      ctx.textBaseline = "top";
      cols = Math.ceil(W / cw); rows = Math.ceil(H / ch);
    };
    resize();
    addEventListener("resize", resize);
    let mx = 0.72, my = 0.4;
    intro.addEventListener("pointermove", (e) => { mx = e.clientX / W; my = e.clientY / H; });
    const t0 = performance.now();
    const frame = (now) => {
      if (!alive && intro.classList.contains("gone") && !intro.isConnected) return;
      const t = (now - t0) / 1000;
      ctx.clearRect(0, 0, W, H);
      for (let y = 0; y < rows; y++) {
        for (let x = 0; x < cols; x++) {
          const u = x / cols, v = y / rows;
          const dx = (u - mx) * 1.6, dy = v - my;
          const orb = Math.exp(-(dx * dx + dy * dy) * 9);
          const wave = 0.5 + 0.5 * Math.sin(u * 9 + t * 0.9) * Math.cos(v * 7 - t * 0.7);
          const b = Math.min(1, orb * 1.15 + wave * 0.22 * (0.4 + u));
          if (b < 0.07) continue;
          const gi = Math.min(RAMP.length - 1, (b * RAMP.length) | 0);
          const hot = orb > 0.55;
          ctx.fillStyle = hot ? "rgba(255," + (110 + ((orb * 120) | 0)) + ",60," + (0.35 + b * 0.65).toFixed(2) + ")"
            : "rgba(235,235,235," + (0.08 + b * 0.5).toFixed(2) + ")";
          ctx.fillText(RAMP[gi], x * cw, y * ch);
        }
      }
      if (!reduce) requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }
  function rotateWords() {
    let i = 0;
    const tick = () => {
      if (!alive) return;
      i = (i + 1) % words.length;
      const target = words[i];
      let k = 0;
      const scramble = setInterval(() => {
        k++;
        word.textContent = target.split("").map((c, j) => (j < k / 2 ? c : GLYPHS[(Math.random() * GLYPHS.length) | 0])).join("");
        if (k / 2 >= target.length) { clearInterval(scramble); word.textContent = target; }
      }, 35);
      setTimeout(tick, 2300);
    };
    setTimeout(tick, 2000);
  }
  function showIntro() {
    if (intro.isConnected) return;
    alive = true;
    intro.classList.remove("gone");
    document.body.append(intro);
    document.addEventListener("keydown", onKey, true);
    runField();
    if (!reduce) rotateWords();
    go.focus();
  }
  document.querySelector(".brand").addEventListener("click", showIntro);
  document.querySelector(".brand").title = "About ASCII Studio";
  if (!store.get("intro-seen", false)) showIntro();
})();
"""
