"""Help layer for the web studio: plain-language tooltips and "what does this option do" hints.

Every control gets a small (i) button that shows a tooltip on hover, focus or tap, and each
dropdown shows a one-line hint describing the option currently selected. Texts live here so
they can be edited without touching the UI code.
"""

UI_HELP_CSS = r"""
    .help-i { display: inline-grid; place-items: center; width: 15px; height: 15px; margin-left: 6px; padding: 0 !important;
      border-radius: 50% !important; border: 1px solid var(--border-strong) !important; background: transparent !important;
      color: var(--muted) !important; font: 600 9.5px/1 var(--mono) !important; vertical-align: 1px; cursor: help; flex: none; }
    .help-i:hover, .help-i:focus-visible, .help-i[aria-expanded="true"] { color: var(--bg) !important; background: var(--fg) !important; border-color: var(--fg) !important; }
    .opt-hint { font-size: 11.5px; line-height: 1.4; color: var(--muted); margin-top: 1px; min-height: 1.4em; }
    .opt-hint b { color: var(--fg); font-weight: 500; }
    #help-tip { position: fixed; z-index: 95; max-width: 290px; padding: 10px 12px; border-radius: 8px; pointer-events: none;
      background: var(--fg); color: var(--bg); font: 12.5px/1.45 var(--sans); box-shadow: 0 12px 30px -12px rgba(0, 0, 0, 0.6);
      opacity: 0; transform: translateY(4px); transition: opacity 0.12s, transform 0.12s; }
    #help-tip.on { opacity: 1; transform: none; }
    #help-tip b { display: block; font-weight: 600; margin-bottom: 3px; }
    #help-tip em { display: block; margin-top: 6px; font-style: normal; opacity: 0.7; font-size: 11.5px; }
    .checks label .help-i { margin-left: auto; }
    @media (prefers-reduced-motion: reduce) { #help-tip { transition: none; } }
"""

UI_HELP_JS = r"""
(() => {
  "use strict";
  if (typeof state === "undefined") return;

  // ---------- what each control does (title, explanation, tip) ----------
  const CONTROLS = {
    "preset-select": ["Preset", "A ready-made combination of all the settings below.", "Start here, then fine-tune."],
    "mode-select": ["Render mode", "How the picture is turned into characters: plain letters, line strokes, blocks, Braille dots and more."],
    "style-select": ["Artistic style", "A filter applied to the photo before it becomes text, such as sketch, comic, noir or thermal."],
    "color-mode-select": ["Colour", "Whether the characters are coloured, and where the colours come from."],
    "palette-select": ["Palette", "The colour gradient used when Colour is set to Palette or Palette density.", "Has no effect when Colour is None or True colour."],
    "charset-select": ["Character set", "Which characters are used, from darkest to lightest.", "Block and dot sets look smoother; letter sets look more classic."],
    "custom-chars-input": ["Custom ramp", "Type your own characters, darkest first, for example @%#*+=-:. ", "Leave empty to use the character set above."],
    "width-range": ["Columns", "How many characters wide the art is.", "More columns means more detail but a bigger result."],
    "dither-cb": ["Dither", "Scatters characters to fake smooth gradients instead of hard bands.", "Good for skies, skin and soft light."],
    "invert-cb": ["Invert", "Swaps dark and light. Use it for printing or light backgrounds."],
    "face-crop-cb": ["Face crop", "Finds a face and zooms in on it. Best for portraits.", "Does nothing if no face is found."],
    "show-source-cb": ["Source monitor", "Shows the original image next to the result."],
    "clahe-range": ["Local contrast (CLAHE)", "Boosts detail in dark and bright areas separately.", "Higher values look punchier; too high looks noisy."],
    "edge-range": ["Edge boost", "Strengthens outlines so shapes read clearly.", "Raise it for line-art looks; keep it low for photos."],
    "brightness-range": ["Brightness", "Makes the whole image lighter or darker before conversion."],
    "contrast-range": ["Contrast", "Spreads dark and light further apart (above 1) or flattens them (below 1)."],
    "gamma-range": ["Gamma", "Brightens or darkens the mid-tones while keeping blacks and whites.", "Below 1 brightens shadows; above 1 deepens them."],
    "smooth-palette-cb": ["Smooth palette", "Blends between palette colours instead of using hard steps."],
    "s-curve-cb": ["S-curve", "A gentle tone curve that adds punch to mid-tones, like a photo filter."],
    "zoom-range": ["Font size", "Display size of the characters on screen. Does not change the art itself."],
    "fps-range": ["Target FPS", "Frames per second used for GIFs and videos.", "Lower values make smaller, faster renders."],
    "max-frames-range": ["Max frames", "Upper limit of frames read from a GIF or video.", "Keeps long videos quick to convert."]
  };
  const BUTTONS = {
    "phosphor-btn": "Changes the colour of monochrome art (green, amber, cyan, white).",
    "crt-btn": "Turns the retro scanline effect on the canvas on or off.",
    "theme-btn": "Switches the studio between dark and light.",
    "copy-btn": "Copies the art as plain text, ready to paste anywhere.",
    "cfg-export-btn": "Downloads your current settings as a file you can load later.",
    "cfg-import-btn": "Loads settings from a file you saved before.",
    "preset-prev-btn": "Previous preset ( [ )", "preset-next-btn": "Next preset ( ] )",
    "zoom-out-btn": "Smaller characters on screen ( - )", "zoom-in-btn": "Larger characters on screen ( + )",
    "fit-btn": "Fit the whole art on screen ( F )", "compare-btn": "Drag a divider between the original and the art ( C )",
    "undo-btn": "Undo the last settings change ( Ctrl+Z )", "redo-btn": "Redo ( Ctrl+Shift+Z )"
  };
  const EXPORTS = {
    txt: "Plain text file. Opens anywhere, no colour.",
    ansi: "Coloured text for terminals (cat the file to see it).",
    html: "A web page with the coloured art and a copy button.",
    svg: "Vector image, sharp at any size. Good for print and design tools.",
    png: "Image file with full colour. Best for sharing.",
    jpg: "Smaller image file, slightly lossy.",
    webp: "Modern image format, small and sharp.",
    gif: "Animated image (only for GIF/video sources).",
    "html-anim": "Animated web page with play and speed controls (GIF/video sources).",
    mp4: "Video file (GIF/video sources).",
    avi: "Video file for older players (GIF/video sources)."
  };

  // ---------- what each option value means ----------
  const VALUES = {
    "mode-select": {
      ascii: "Classic letters and symbols chosen by brightness.",
      directional: "Follows the edges with line characters like | / - \\ for a drawn look.",
      half_block: "Two colour pixels per character using half blocks. Sharpest colour photos.",
      braille: "Braille dots: 8 tiny dots per character for very fine detail.",
      quadrant: "Quarter blocks: 4 pixels per character, bold and graphic.",
      box_edge: "Box-drawing lines that trace outlines like a blueprint.",
      halftone: "Printed-dot pattern like newspapers and comics.",
      mosaic: "Every character becomes a coloured square tile, set in darker grout.",
      lego: "Toy-brick look: flat brick colours with a round stud on each one.",
      pixel: "Chunky square pixels with a reduced colour count, like a retro game sprite.",
      dither: "Only two tones, mixed in a dot pattern like old computers. Dithering on gives a smoother pattern.",
      cross: "Little crosses that grow bigger in bright areas, like cross-stitch.",
      diamond: "Diamond shapes that grow and fill in as the image gets brighter.",
      lines: "Vertical strokes that get thicker with brightness, like a barcode or rain.",
      diagonal: "Slanted hatching strokes, like an engraving.",
      mixed: "Mixes three looks: line strokes on edges, letters on texture, dots on flat areas."
    },
    "style-select": {
      photorealistic: "No filter: keeps the photo as it is.", sketch: "Pencil-drawing look with strong lines.",
      painting: "Smoothed, painterly colour regions.", comic: "Bold outlines and flat colour, like a comic.",
      vintage: "Warm sepia tones of an old photo.", cyberpunk: "Cool, high-contrast neon look.",
      minimalist: "Simplified shapes and fewer tones.", abstract: "Loose, posterised shapes.",
      woodcut: "High-contrast carved print look.", synthwave: "Retro 80s purple and pink glow.",
      watercolor: "Soft, bleeding colour washes.", noir: "Dark black-and-white film look.",
      thermal: "Heat-camera false colour."
    },
    "color-mode-select": {
      none: "One colour. Change it with the Phosphor button.",
      true_color: "Uses the real colours of your image.",
      palette: "Recolours the image with the chosen palette.",
      palette_density: "Palette colour follows how dark each character is."
    },
    "charset-select": {
      professional: "70 characters for the finest classic detail.", ultra_sharp: "A short, crisp set: @#S%?*+;:,.",
      blocks_pro: "Solid and shaded blocks.", classic_pro: "The well-known 10-step ramp @%#*+=-:.",
      artistic_blocks: "Blocks with partial bars for texture.", double_width: "Vertical bars of decreasing width.",
      shaded_blocks: "Four shade levels: full, dark, medium, light.", fine_blocks: "Many thin block steps for smooth tone.",
      mixed_symbols: "Blocks, squares and circles mixed.", halftone_dots: "Dots of decreasing size.",
      code_glyphs: "Programming symbols like {} [] <> =.", binary: "Zeros and ones.",
      hatching: "Engraving-style hatching marks.", custom: "Uses the characters you type in Custom ramp."
    }
  };

  // ---------- tooltip element ----------
  const tip = document.createElement("div");
  tip.id = "help-tip";
  tip.setAttribute("role", "tooltip");
  document.body.append(tip);
  let owner = null;
  function show(target, title, body, extra) {
    tip.textContent = "";
    if (title) { const b = document.createElement("b"); b.textContent = title; tip.append(b); }
    tip.append(body);
    if (extra) { const e = document.createElement("em"); e.textContent = extra; tip.append(e); }
    const r = target.getBoundingClientRect();
    tip.style.left = "0px"; tip.style.top = "0px";
    tip.classList.add("on");
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let x = Math.min(window.innerWidth - tw - 8, Math.max(8, r.left + r.width / 2 - tw / 2));
    let y = r.bottom + 8;
    if (y + th > window.innerHeight - 8) y = r.top - th - 8;
    tip.style.left = x + "px"; tip.style.top = y + "px";
    if (owner && owner !== target) owner.setAttribute("aria-expanded", "false");
    owner = target;
    target.setAttribute("aria-expanded", "true");
    target.setAttribute("aria-describedby", "help-tip");
  }
  function hide() {
    tip.classList.remove("on");
    if (owner) { owner.setAttribute("aria-expanded", "false"); owner.removeAttribute("aria-describedby"); }
    owner = null;
  }
  const bind = (node, title, body, extra) => {
    node.addEventListener("mouseenter", () => show(node, title, body, extra));
    node.addEventListener("mouseleave", hide);
    node.addEventListener("focus", () => show(node, title, body, extra));
    node.addEventListener("blur", hide);
  };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
  window.addEventListener("scroll", hide, true);

  // ---------- (i) buttons on every control ----------
  function infoButton(id, [title, body, extra]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "help-i";
    b.textContent = "i";
    b.setAttribute("aria-label", "What is " + title + "?");
    b.setAttribute("aria-expanded", "false");
    bind(b, title, body, extra);
    b.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); owner === b ? hide() : show(b, title, body, extra); });
    return b;
  }
  for (const [id, info] of Object.entries(CONTROLS)) {
    const ctl = el(id);
    if (!ctl) continue;
    const checkLabel = ctl.closest(".checks label");
    if (checkLabel) { checkLabel.append(infoButton(id, info)); continue; }
    const label = document.querySelector('label[for="' + id + '"]');
    if (label) label.after(infoButton(id, info));
  }
  // in slider rows (label, value) keep label + (i) together on the left
  document.querySelectorAll(".field-row > label + .help-i").forEach((b) => {
    const wrap = document.createElement("span");
    wrap.style.cssText = "display:flex;align-items:center;background:none;border:0;padding:0";
    b.previousElementSibling.before(wrap);
    wrap.append(b.previousElementSibling, b);
  });
  // labels sit in .field (column) or .field-row (row): keep label + (i) on one line
  document.querySelectorAll(".field > label + .help-i").forEach((b) => {
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center";
    b.previousElementSibling.before(row);
    row.append(b.previousElementSibling, b);
  });

  for (const [id, text] of Object.entries(BUTTONS)) {
    const b = el(id);
    if (b) { b.removeAttribute("title"); bind(b, null, text); }
  }
  document.querySelectorAll(".exp-btn").forEach((b) => {
    const t = EXPORTS[b.dataset.fmt];
    if (t) { b.removeAttribute("title"); bind(b, "Export " + b.textContent.trim(), t); }
  });
  document.querySelectorAll(".dock button").forEach((b) => {
    const t = b.getAttribute("title");
    if (t) { b.removeAttribute("title"); bind(b, null, t); }
  });

  // ---------- live hint under each dropdown ----------
  function hint(id) {
    const sel = el(id);
    if (!sel) return;
    const box = document.createElement("div");
    box.className = "opt-hint";
    box.setAttribute("aria-live", "polite");
    sel.after(box);
    const update = () => {
      const v = sel.value;
      const text = (VALUES[id] || {})[v];
      box.textContent = "";
      if (!text) return;
      box.append(text);
    };
    sel.addEventListener("change", update);
    sel.addEventListener("input", update);
    // option tooltips for the native list where browsers show them
    const decorate = () => { for (const o of sel.options) { const t = (VALUES[id] || {})[o.value]; if (t) o.title = t; } update(); };
    new MutationObserver(decorate).observe(sel, { childList: true });
    decorate();
    return update;
  }
  const updaters = Object.keys(VALUES).map(hint).filter(Boolean);
  // values are also set programmatically (presets, undo, restore): refresh the hints after each render
  const prev = window.performRender;
  window.performRender = async function () { const r = await prev(); updaters.forEach((u) => u()); return r; };

  // palette hint is dynamic: explain when the palette is ignored
  const palHint = document.createElement("div");
  palHint.className = "opt-hint";
  el("palette-select").after(palHint);
  const syncPal = () => {
    const cm = el("color-mode-select").value;
    palHint.textContent = cm === "palette" || cm === "palette_density" ? "" : "Not used with this Colour setting.";
  };
  el("color-mode-select").addEventListener("change", syncPal);
  const prev2 = window.performRender;
  window.performRender = async function () { const r = await prev2(); syncPal(); return r; };
  syncPal();
})();
"""
