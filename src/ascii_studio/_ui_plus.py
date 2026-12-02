"""Interactive layer for the web studio, injected into the page after the core UI script.

It only builds on the core script's globals (``state``, ``el``, ``performRender``,
``getCurrentConfigDict``, ``applyConfigDict`` ...) and never changes element IDs, so the core
UI keeps working if this layer fails. Features: command palette (Ctrl/Cmd+K), live preset
deck, before/after compare slider, undo/redo history, session persistence, toasts,
drag-to-pan + fit-to-screen, render progress and a keyboard-shortcut sheet.
"""

UI_PLUS_CSS = r"""
    #busy-bar {
      position: fixed; left: 0; top: 0; height: 2px; width: 100%; z-index: 50; pointer-events: none;
      background: linear-gradient(90deg, transparent, var(--accent), transparent);
      background-size: 40% 100%; background-repeat: no-repeat; opacity: 0;
      transition: opacity 0.2s;
    }
    body.busy #busy-bar { opacity: 1; animation: busy 0.9s linear infinite; }
    @keyframes busy { from { background-position: -40% 0; } to { background-position: 140% 0; } }
    #status-badge[data-state="busy"] { color: var(--accent-amber); border-color: color-mix(in srgb, var(--accent-amber) 40%, transparent); }
    #status-badge[data-state="busy"]::before { animation: blink 0.6s steps(2, start) infinite; display: inline-block; }
    #status-badge[data-state="error"] { color: var(--danger); border-color: color-mix(in srgb, var(--danger) 45%, transparent); }
    .art-viewport pre { transition: opacity 0.15s, filter 0.15s; }
    .art-viewport.is-rendering pre { opacity: 0.45; filter: blur(0.4px); }
    .art-viewport.can-pan { cursor: grab; }
    .art-viewport.panning { cursor: grabbing; user-select: none; }

    /* toasts */
    .toast-host { position: fixed; right: 16px; bottom: 16px; z-index: 60; display: flex; flex-direction: column; gap: 8px; align-items: flex-end; }
    .toast {
      display: flex; gap: 10px; align-items: center; max-width: 420px;
      padding: 8px 12px; font-size: 12px; background: var(--panel); color: var(--fg);
      border: 1px solid var(--border-strong); border-left: 3px solid var(--accent);
      box-shadow: 0 8px 24px -12px rgba(0, 0, 0, 0.7);
      transform: translateY(8px); opacity: 0; transition: transform 0.2s, opacity 0.2s;
    }
    .toast.in { transform: none; opacity: 1; }
    .toast-tag { font-weight: 800; font-size: 10.5px; letter-spacing: 0.1em; color: var(--accent); }
    .toast-err { border-left-color: var(--danger); } .toast-err .toast-tag { color: var(--danger); }
    .toast-warn { border-left-color: var(--accent-amber); } .toast-warn .toast-tag { color: var(--accent-amber); }

    /* modal shell (command palette + shortcuts) */
    .modal-scrim {
      position: fixed; inset: 0; z-index: 70; display: none; align-items: flex-start; justify-content: center;
      padding-top: 12vh; background: color-mix(in srgb, var(--bg) 70%, transparent); backdrop-filter: blur(2px);
    }
    .modal-scrim.open { display: flex; }
    .modal {
      width: min(640px, calc(100vw - 32px)); background: var(--panel); border: 1px solid var(--accent);
      box-shadow: 0 0 0 1px var(--bg), 0 24px 60px -20px rgba(0, 0, 0, 0.8), 0 0 calc(30px * var(--glow-on)) -10px var(--accent-glow);
    }
    .modal-head {
      display: flex; justify-content: space-between; align-items: center; padding: 6px 10px;
      border-bottom: 1px solid var(--border-strong); font-size: 10.5px; letter-spacing: 0.14em; color: var(--accent-amber);
    }
    .cmd-input-row { display: flex; align-items: center; gap: 8px; padding: 10px 12px; border-bottom: 1px solid var(--border); }
    .cmd-input-row::before { content: ">"; color: var(--accent); font-weight: 800; }
    .cmd-input {
      flex: 1; font: inherit; font-size: 14px; color: var(--fg); background: transparent; border: 0; outline: none;
    }
    .cmd-list { max-height: 50vh; overflow-y: auto; padding: 4px 0; margin: 0; list-style: none; }
    .cmd-group { padding: 8px 12px 3px; font-size: 10px; letter-spacing: 0.16em; color: var(--muted); }
    .cmd-item {
      display: grid; grid-template-columns: 1fr auto; gap: 12px; padding: 6px 12px 6px 22px; cursor: pointer; position: relative;
    }
    .cmd-item[aria-selected="true"] { background: var(--accent-soft); color: var(--accent); }
    .cmd-item[aria-selected="true"]::before { content: ">"; position: absolute; left: 10px; }
    .cmd-item mark { background: none; color: var(--accent); text-decoration: underline; text-underline-offset: 2px; }
    .cmd-item .cur { color: var(--accent-amber); font-size: 10.5px; }
    .cmd-empty { padding: 18px 12px; color: var(--muted); }
    kbd {
      font: inherit; font-size: 10.5px; padding: 1px 5px; border: 1px solid var(--border-strong);
      border-bottom-width: 2px; color: var(--muted); background: var(--stage-bg); white-space: nowrap;
    }
    .keys-grid { display: grid; grid-template-columns: auto 1fr; gap: 8px 16px; padding: 14px 16px 18px; font-size: 12px; }
    .keys-grid span { color: var(--muted); }

    /* preset deck */
    .deck { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
    .deck-card {
      display: flex; flex-direction: column; gap: 0; padding: 0; text-align: left; overflow: hidden;
      background: var(--stage-bg); border: 1px solid var(--border); text-transform: none; letter-spacing: 0;
    }
    .deck-card::before, .deck-card::after { content: none; }
    .deck-card:hover:not(:disabled) { box-shadow: none; }
    .deck-card.active { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
    .deck-thumb {
      height: 58px; display: flex; align-items: center; justify-content: center; overflow: hidden;
      background: radial-gradient(ellipse at center, color-mix(in srgb, var(--accent) 5%, var(--stage-bg)), var(--stage-bg));
      color: var(--stage-fg);
    }
    .deck-thumb pre { margin: 0; font-size: 3.4px; line-height: 1; white-space: pre; font-family: Consolas, monospace; }
    .deck-thumb.loading::after { content: "\2591\2592\2593"; color: var(--border-strong); font-size: 11px; animation: blink 0.8s steps(2, start) infinite; }
    .deck-name {
      padding: 4px 6px; font-size: 10px; letter-spacing: 0.04em; border-top: 1px solid var(--border);
      color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .deck-card.active .deck-name { color: var(--accent); }
    .deck-note { font-size: 10.5px; color: var(--muted); }

    /* compare slider */
    .cmp-layer { position: absolute; pointer-events: none; z-index: 2; }
    .cmp-layer img { width: 100%; height: 100%; display: block; object-fit: fill; }
    .cmp-handle {
      position: absolute; top: -6px; bottom: -6px; width: 2px; margin-left: -1px; z-index: 3;
      background: var(--accent); box-shadow: 0 0 calc(10px * var(--glow-on)) var(--accent-glow);
      cursor: ew-resize; pointer-events: auto; touch-action: none;
    }
    .cmp-handle::after {
      content: "\25C0\25B6"; position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
      padding: 3px 4px; font-size: 9px; letter-spacing: -1px; background: var(--accent); color: var(--bg);
    }
    .cmp-tag {
      position: absolute; top: 4px; font-size: 9.5px; letter-spacing: 0.14em; padding: 1px 5px; z-index: 3;
      background: var(--bg); color: var(--muted); border: 1px solid var(--border); pointer-events: none;
    }
    .tool-btn.on { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
    #hist-pill { min-width: 64px; text-align: center; }
    @media (prefers-reduced-motion: reduce) {
      body.busy #busy-bar, #status-badge[data-state="busy"]::before, .deck-thumb.loading::after { animation: none; }
      .toast { transition: none; }
    }

    /* ================= studio theme: monochrome editor, one signal colour ================= */
    :root {
      --bg: #060606; --panel: #0b0b0b; --panel-alt: #121212; --panel-hover: #1a1a1a;
      --border: #1d1d1d; --border-strong: #2a2a2a; --fg: #ededed; --muted: #8a8a8a;
      --accent: #ff5a1f; --accent-amber: #8a8a8a; --stage-bg: #000; --stage-fg: #f2f2f2; --glow-on: 0;
      --dot: rgba(255, 255, 255, 0.035);
      --sans: "Inter", "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif;
      --mono: "Cascadia Mono", "JetBrains Mono", "Consolas", ui-monospace, monospace;
    }
    body.light-theme {
      --bg: #f4f4f2; --panel: #fbfbfa; --panel-alt: #efefec; --panel-hover: #e6e6e2;
      --border: #e2e2de; --border-strong: #cfcfca; --fg: #111; --muted: #6b6b66;
      --accent: #e14a12; --accent-amber: #6b6b66; --stage-bg: #fff; --stage-fg: #111; --dot: rgba(0, 0, 0, 0.04);
    }
    body {
      font-family: var(--sans); font-size: 13px; background: var(--bg); height: 100vh; overflow: hidden;
    }
    button, select, input[type="text"] { font-family: var(--sans); font-size: 12.5px; border-radius: 6px; }
    button { text-transform: none; letter-spacing: 0; font-weight: 500; }
    button::before, button::after { content: none !important; }
    button:hover:not(:disabled) { background: var(--panel-hover); border-color: var(--border-strong); color: var(--fg); box-shadow: none; }
    button.primary, button.primary:hover:not(:disabled) { background: var(--fg); color: var(--bg); border-color: var(--fg); box-shadow: none; }
    select:focus, input[type="text"]:focus, button:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; border-color: transparent; }

    /* top bar */
    header { position: static; padding: 0 14px; height: 52px; flex-wrap: nowrap; background: var(--bg); border-bottom: 1px solid var(--border); box-shadow: none; backdrop-filter: none; }
    .logo, .version-pill, .brand-word > span { display: none; }
    .brand { gap: 10px; }
    .brand::before { content: "\2726"; color: var(--accent); font-size: 18px; line-height: 1; }
    .brand-word b { font-family: var(--mono); font-weight: 500; font-size: 17px; letter-spacing: -0.01em; }
    #status-badge { font-family: var(--mono); font-size: 10.5px; border-radius: 999px; border-color: var(--border-strong); color: var(--muted); background: transparent; }
    #status-badge::before { color: var(--accent); }
    .header-actions { flex-wrap: nowrap; gap: 4px; }
    .header-actions button { background: transparent; border-color: transparent; color: var(--muted); padding: 6px 9px; }
    .header-actions button:hover:not(:disabled) { color: var(--fg); background: var(--panel-alt); }
    .header-actions button.primary { background: transparent; border-color: var(--border-strong); color: var(--fg); font-family: var(--mono); font-size: 11.5px; }
    .header-actions button.primary kbd { margin-left: 6px; }

    /* three-pane editor */
    .workspace { grid-template-columns: 300px minmax(0, 1fr) 300px; min-height: 0; height: calc(100vh - 52px); }
    #styles-panel { order: 0; } main { order: 1; } aside.settings-panel { order: 2; }
    aside, #styles-panel { background: var(--bg); border: 0; padding: 16px; gap: 16px; }
    #styles-panel { border-right: 1px solid var(--border); overflow-y: auto; display: flex; flex-direction: column; }
    aside.settings-panel { border-left: 1px solid var(--border); }
    .pane-head { display: flex; align-items: center; justify-content: space-between; }
    .pane-head h1 { margin: 0; font-size: 15px; font-weight: 500; }
    .pane-head span { font-family: var(--mono); font-size: 10.5px; color: var(--muted); }
    .style-search { width: 100%; padding: 9px 11px 9px 30px !important; background: var(--panel-alt) !important; border-color: var(--border) !important;
      background-image: radial-gradient(circle at 13px 50%, transparent 4px, var(--muted) 4.6px, transparent 5.4px) !important; }
    .seg { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; background: var(--panel-alt); border: 1px solid var(--border); border-radius: 8px; padding: 3px; }
    .seg button { border: 0; background: transparent; color: var(--muted); padding: 6px 4px; border-radius: 6px; }
    .seg button.on { background: var(--bg); color: var(--fg); box-shadow: 0 0 0 1px var(--border-strong); }

    /* sections: "/ LABEL" headings, no boxes */
    .section { border: 0; border-top: 1px solid var(--border); background: transparent; padding: 14px 0 0; margin: 0; gap: 12px; }
    .section::before, .section::after { content: none; }
    .section h2 { position: static; padding: 0; background: none; font-family: var(--mono); font-weight: 400; font-size: 11px;
      letter-spacing: 0.16em; color: var(--muted); line-height: 1.2; }
    .section h2::first-letter { color: var(--accent); }
    .field label { font-family: var(--sans); text-transform: none; letter-spacing: 0; font-size: 12px; color: var(--fg); }
    .field-row span { font-family: var(--mono); color: var(--muted); text-shadow: none; }
    .field-row span::before { content: none; }
    select, input[type="text"] { background: var(--panel-alt); border-color: var(--border); padding: 7px 9px; }
    input[type="range"]::-webkit-slider-runnable-track { height: 2px; background: var(--border-strong); }
    input[type="range"]::-moz-range-track { height: 2px; background: var(--border-strong); }
    input[type="range"]::-moz-range-progress { background: var(--fg); }
    input[type="range"]::-webkit-slider-thumb { width: 12px; height: 12px; margin-top: -5px; border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 3px var(--bg); }
    input[type="range"]::-moz-range-thumb { width: 12px; height: 12px; border-radius: 50%; background: var(--fg); box-shadow: 0 0 0 3px var(--bg); }
    .checks label { border-radius: 6px; font-size: 12px; letter-spacing: 0; color: var(--muted); }
    .checks label:has(input:checked) { color: var(--fg); background: var(--panel-alt); border-color: var(--border-strong); }
    .checks input[type="checkbox"]::before { content: ""; display: inline-block; width: 22px; height: 12px; border-radius: 999px;
      vertical-align: -2px; background: radial-gradient(circle at 6px 50%, #fff 4px, transparent 4.6px), var(--border-strong); }
    .checks input[type="checkbox"]:checked::before { content: "";
      background: radial-gradient(circle at 16px 50%, #fff 4px, transparent 4.6px), var(--accent); }
    .tabs { border: 1px solid var(--border); border-radius: 8px; padding: 3px; background: var(--panel-alt); gap: 0; }
    .tab-btn { border: 0 !important; border-radius: 6px; font-family: var(--sans); font-size: 12px; letter-spacing: 0; text-transform: none; }
    .tab-btn.active, .tab-btn.active:hover:not(:disabled) { background: var(--bg); color: var(--fg); box-shadow: 0 0 0 1px var(--border-strong); }
    .dropzone { border-radius: 10px; background: var(--panel-alt); border-color: var(--border-strong); font-family: var(--sans); letter-spacing: 0; }
    .dropzone::before { color: var(--fg); text-shadow: none; }
    .dropzone:hover, .dropzone.dragover, .dropzone:focus-visible { color: var(--fg); border-color: var(--accent); box-shadow: none; background: var(--panel-hover); }

    /* style gallery */
    .deck { grid-template-columns: 1fr 1fr; gap: 14px 10px; }
    .deck-card { border: 0; background: transparent; border-radius: 8px; gap: 6px; }
    .deck-card.active { box-shadow: none; }
    .deck-thumb { height: 104px; border-radius: 8px; border: 1px solid var(--border); background: #000; position: relative; }
    .deck-card:hover .deck-thumb { border-color: var(--border-strong); }
    .deck-card.active .deck-thumb { border-color: var(--fg); box-shadow: 0 0 0 1px var(--fg); }
    .deck-name { border: 0; padding: 0 2px; font-size: 12.5px; color: var(--fg); }
    .deck-meta { padding: 0 2px; font-size: 11px; color: var(--muted); margin-top: -4px; }
    .deck-card.active .deck-name { color: var(--fg); }
    .deck-card.active .deck-thumb::after { content: "Active"; position: absolute; left: 6px; top: 6px; font-family: var(--mono); font-size: 10px;
      padding: 2px 6px; background: var(--fg); color: var(--bg); border-radius: 4px; }
    .deck-card[hidden] { display: none; }

    /* canvas */
    main { padding: 0; gap: 0; position: relative; background: radial-gradient(var(--dot) 1px, transparent 1.3px) 0 0 / 16px 16px, var(--bg); }
    main > .toolbar { border: 0; border-bottom: 1px solid var(--border); background: transparent; padding: 8px 14px; }
    main > .toolbar:has(#cell-hud) { display: none; }
    .export-group::before { content: "Export"; font-family: var(--sans); letter-spacing: 0; font-size: 12px; }
    .exp-btn { border-radius: 5px; font-family: var(--mono); font-size: 10.5px; background: transparent; border-color: var(--border); }
    .tool-btn.on { background: var(--fg); color: var(--bg); border-color: var(--fg); }
    #metrics-label, #hist-pill { border-radius: 999px; font-family: var(--mono); color: var(--muted); border-color: var(--border); background: transparent; }
    .stage-grid { padding: 18px 18px 86px; grid-template-columns: 1fr !important; min-height: 0; }
    .source-card { display: none !important; }
    .art-viewport { border-radius: 12px; border-color: var(--border); background: #000; box-shadow: none; min-height: 0; height: 100%; }
    body.light-theme .art-viewport { background: #fff; }
    .art-viewport::before { content: "AFTER"; left: auto; right: 14px; top: 12px; font-family: var(--mono); font-size: 10px; padding: 3px 7px;
      border: 1px solid var(--border-strong); color: var(--fg); background: var(--bg); border-radius: 4px; z-index: 4; letter-spacing: 0.12em; }
    .art-viewport pre { text-shadow: none; }
    .cmp-handle { background: var(--fg); box-shadow: none; }
    .cmp-handle::after { content: "\2039  \203A"; width: 34px; height: 34px; display: grid; place-items: center; padding: 0; border-radius: 50%;
      background: rgba(0, 0, 0, 0.55); color: #fff; border: 1px solid rgba(255, 255, 255, 0.7); font-size: 15px; letter-spacing: 0; backdrop-filter: blur(4px); }
    .cmp-tag { top: 10px; border-radius: 4px; font-family: var(--mono); color: var(--fg); border-color: var(--border-strong); }
    .cmp-tag[style*="right"] { display: none; }

    /* floating action dock */
    .dock { position: absolute; left: 50%; bottom: 18px; transform: translateX(-50%); z-index: 6; display: flex; gap: 2px; padding: 5px;
      background: color-mix(in srgb, var(--panel) 88%, transparent); border: 1px solid var(--border-strong); border-radius: 12px;
      backdrop-filter: blur(10px); box-shadow: 0 16px 40px -18px rgba(0, 0, 0, 0.9); white-space: nowrap; }
    .dock button { background: transparent; border: 0; color: var(--fg); padding: 8px 13px; border-radius: 8px; font-size: 13px; display: flex; align-items: center; gap: 7px; }
    .dock button .ico { font-family: var(--mono); color: var(--muted); }
    .dock button:hover:not(:disabled) { background: var(--panel-hover); }
    .dock button.on { background: var(--fg); color: var(--bg); }
    .dock button.on .ico { color: var(--bg); }
    .dock .sep { width: 1px; background: var(--border-strong); margin: 6px 3px; }
    .toast { border-radius: 8px; font-family: var(--sans); }
    .modal { border-color: var(--border-strong); border-radius: 12px; overflow: hidden; box-shadow: 0 30px 80px -20px rgba(0, 0, 0, 0.9); }
    .modal-head { font-family: var(--mono); color: var(--muted); }
    .cmd-item[aria-selected="true"] { color: var(--fg); background: var(--panel-hover); }
    .cmd-item mark { color: var(--accent); }
    #busy-bar { background: linear-gradient(90deg, transparent, var(--accent), transparent); background-size: 40% 100%; background-repeat: no-repeat; }
    /* containment: big art scrolls inside the canvas instead of spilling over the side panels */
    main { min-width: 0; overflow: hidden; container-type: inline-size; }
    .stage-grid { grid-template-columns: minmax(0, 1fr) !important; grid-template-rows: minmax(0, 1fr); }
    .art-viewport { min-width: 0; justify-content: safe center; align-items: safe center; padding-bottom: 60px; }
    .dock { max-width: calc(100% - 24px); overflow-x: auto; scrollbar-width: none; }
    .dock::-webkit-scrollbar { display: none; }
    @container (max-width: 860px) { .dock button .lbl { display: none; } .dock button { padding: 8px 11px; } }
    @container (max-width: 640px) { main > .toolbar .export-group::before { display: none; } }
    @media (max-width: 1100px) {
      .workspace { grid-template-columns: 260px minmax(0, 1fr); height: auto; }
      aside.settings-panel { grid-column: 1 / -1; border-left: 0; border-top: 1px solid var(--border); }
      body { overflow: auto; height: auto; }
      .art-viewport { min-height: 60vh; }
    }
    @media (max-width: 720px) {
      .workspace { grid-template-columns: 1fr; }
      #styles-panel { order: 2; border-right: 0; border-top: 1px solid var(--border); }
      aside.settings-panel { order: 3; }
      .header-actions button:not(.primary) { display: none; }
      .stage-grid { padding: 10px 10px 76px; }
      .dock { max-width: calc(100% - 20px); overflow-x: auto; }
      .dock button { padding: 8px 10px; }
      .dock button .lbl { display: none; }
    }
"""

UI_PLUS_JS = r"""
(() => {
  "use strict";
  if (typeof state === "undefined" || typeof performRender !== "function") return;

  // ---------- helpers ----------
  const h = (tag, attrs, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") n.className = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (v !== null && v !== undefined && v !== false) n.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids) if (kid !== null && kid !== undefined) n.append(kid);
    return n;
  };
  const store = {
    get(k, d) { try { const v = localStorage.getItem("ascii_studio." + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
    set(k, v) { try { localStorage.setItem("ascii_studio." + k, JSON.stringify(v)); } catch (_) { /* storage unavailable */ } }
  };
  const isTyping = (t) => t && (/^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName) || t.isContentEditable);
  const fire = (node, type) => node.dispatchEvent(new Event(type, { bubbles: true }));

  // ---------- toasts ----------
  const toastHost = h("div", { class: "toast-host", role: "status", "aria-live": "polite" });
  document.body.append(toastHost, h("div", { id: "busy-bar", "aria-hidden": "true" }));
  function toast(msg, kind = "ok", ms = 2600) {
    const tag = kind === "err" ? "ERR" : kind === "warn" ? "WARN" : "OK";
    const t = h("div", { class: "toast toast-" + kind }, h("span", { class: "toast-tag" }, tag), h("span", {}, msg));
    toastHost.append(t);
    requestAnimationFrame(() => t.classList.add("in"));
    setTimeout(() => { t.classList.remove("in"); setTimeout(() => t.remove(), 250); }, ms);
    while (toastHost.children.length > 4) toastHost.firstChild.remove();
  }

  const coreSetStatus = window.setStatus;
  window.setStatus = function (msg) {
    coreSetStatus(msg);
    const m = String(msg || "");
    el("status-badge").dataset.state = /error|failed/i.test(m) ? "error" : /\.\.\.$/.test(m) ? "busy" : "ready";
    document.body.classList.toggle("busy", /\.\.\.$/.test(m));
    if (/^(Exported|Copied)/i.test(m)) toast(m);
    else if (/failed/i.test(m)) toast(m, "err");
  };
  const coreShowError = window.showError;
  window.showError = function (msg) {
    coreShowError(msg);
    if (msg) toast(msg, "err", 5200);
  };

  // ---------- history + persistence ----------
  const hist = { stack: [], idx: -1, applying: false };
  const snap = () => JSON.stringify(getCurrentConfigDict());
  function updHist() {
    const pill = el("hist-pill");
    if (pill) pill.textContent = "HIST " + (hist.idx + 1) + "/" + hist.stack.length;
    const u = el("undo-btn"), r = el("redo-btn");
    if (u) u.disabled = hist.idx <= 0;
    if (r) r.disabled = hist.idx >= hist.stack.length - 1;
  }
  function pushHistory() {
    if (hist.applying) { hist.applying = false; return; }
    const s = snap();
    if (hist.stack[hist.idx] === s) return;
    hist.stack = hist.stack.slice(0, hist.idx + 1);
    hist.stack.push(s);
    if (hist.stack.length > 100) hist.stack.shift();
    hist.idx = hist.stack.length - 1;
    updHist();
  }
  function applyAndRender(cfg) {
    applyConfigDict(cfg);
    updateSliderLabels();
    applyZoom();
    scheduleRender();
  }
  function go(delta) {
    const n = hist.idx + delta;
    if (n < 0 || n >= hist.stack.length) { toast(delta < 0 ? "Nothing to undo" : "Nothing to redo", "warn", 1400); return; }
    hist.idx = n;
    hist.applying = true;
    el("preset-select").value = "(custom)";
    applyAndRender(JSON.parse(hist.stack[n]));
    updHist();
  }
  function resetDefaults() {
    if (!state.meta) return;
    el("preset-select").value = "(custom)";
    applyAndRender({ ...state.meta.defaults, custom_chars: "" });
    toast("Settings reset to defaults");
  }
  function persist() {
    store.set("config", getCurrentConfigDict());
    if (!state.uploadedFile) store.set("sample", state.sampleName);
    store.set("zoom", el("zoom-range").value);
  }
  let restored = false;
  function restoreSession() {
    restored = true;
    if (!state.meta) return;
    const saved = store.get("config", null);
    const sample = store.get("sample", null);
    const zoom = store.get("zoom", null);
    try {
      if (sample && (state.meta.samples || []).includes(sample)) {
        state.sampleName = sample;
        el("sample-select").value = sample;
      }
      if (saved && typeof saved === "object") {
        applyConfigDict({ ...state.meta.defaults, ...saved });
        el("preset-select").value = "(custom)";
      }
      if (zoom) el("zoom-range").value = zoom;
      updateSliderLabels();
      applyZoom();
      if (saved) toast("Restored your last session");
    } catch (_) { /* ignore a corrupt saved session */ }
  }

  // ---------- render wrapper ----------
  let seq = 0;
  const coreRender = window.performRender;
  window.performRender = async function () {
    if (!restored) restoreSession();
    const my = ++seq;
    const vp = el("art-viewport");
    vp.classList.add("is-rendering");
    try {
      await coreRender();
    } finally {
      if (my === seq) {
        vp.classList.remove("is-rendering");
        if (state.lastResult) afterRender();
      }
    }
  };
  let firstFrame = true;
  function afterRender() {
    if (firstFrame) {
      firstFrame = false;
      if (store.get("zoom", null) === null) fit(true);
    }
    pushHistory();
    persist();
    syncPan();
    compare.refresh();
    deck.maybeRebuild();
    deck.markActive();
  }

  // ---------- viewport: pan + fit ----------
  const vp = el("art-viewport");
  function syncPan() {
    vp.classList.toggle("can-pan", vp.scrollWidth > vp.clientWidth + 2 || vp.scrollHeight > vp.clientHeight + 2);
  }
  let pan = null;
  vp.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || ev.target.closest(".cmp-handle") || !vp.classList.contains("can-pan")) return;
    pan = { x: ev.clientX, y: ev.clientY, l: vp.scrollLeft, t: vp.scrollTop, id: ev.pointerId };
    vp.setPointerCapture(ev.pointerId);
    vp.classList.add("panning");
  });
  vp.addEventListener("pointermove", (ev) => {
    if (!pan || ev.pointerId !== pan.id) return;
    vp.scrollLeft = pan.l - (ev.clientX - pan.x);
    vp.scrollTop = pan.t - (ev.clientY - pan.y);
  });
  const endPan = () => { pan = null; vp.classList.remove("panning"); };
  vp.addEventListener("pointerup", endPan);
  vp.addEventListener("pointercancel", endPan);

  function fit(quiet) {
    const pre = vp.querySelector("pre");
    if (!pre) return;
    const zr = el("zoom-range");
    const cur = parseFloat(zr.value) || 8;
    const cs = getComputedStyle(vp);
    const availW = vp.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const availH = vp.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    const ratio = Math.min(availW / pre.scrollWidth, availH / pre.scrollHeight);
    const next = Math.max(parseFloat(zr.min), Math.min(parseFloat(zr.max), Math.floor(cur * ratio)));
    zr.value = String(next);
    fire(zr, "input");
    vp.scrollTo(0, 0);
    if (quiet !== true) toast("Fit to screen: " + next + "px");
  }
  el("zoom-range").addEventListener("input", () => { syncPan(); compare.refresh(); persist(); });
  window.addEventListener("resize", () => { syncPan(); compare.refresh(); });

  // ---------- compare slider ----------
  const compare = (() => {
    let on = false, pos = 50, srcKey = "", cropUrl = null, follow = null;
    function sourceUrl() {
      if (state.uploadedFile) return state.uploadedUrl;
      return "/api/sample/" + encodeURIComponent(state.sampleName);
    }
    async function croppedUrl(url, box) {
      const key = url + "|" + box.join(",");
      if (key === srcKey && cropUrl) return cropUrl;
      const img = new Image();
      img.src = url;
      await img.decode();
      const c = document.createElement("canvas");
      c.width = box[2]; c.height = box[3];
      c.getContext("2d").drawImage(img, box[0], box[1], box[2], box[3], 0, 0, box[2], box[3]);
      srcKey = key;
      cropUrl = c.toDataURL("image/png");
      return cropUrl;
    }
    function apply(layer, handle) {
      layer.style.clipPath = "inset(0 " + (100 - pos) + "% 0 0)";
      handle.style.left = pos + "%";
    }
    async function refresh() {
      vp.querySelectorAll(".cmp-layer, .cmp-wrap").forEach((n) => n.remove());
      if (follow) { follow.disconnect(); follow = null; }
      const btn = el("compare-btn");
      if (btn) { btn.classList.toggle("on", on); btn.setAttribute("aria-pressed", String(on)); }
      if (!on || state.animated || vp.classList.contains("is-live")) return;
      const pre = vp.querySelector("pre");
      let url = sourceUrl();
      if (!pre || !url) return;
      const cfg = getCurrentConfigDict();
      const box = state.lastResult && state.lastResult.face_box;
      if (cfg.crop_to_face && Array.isArray(box) && box.length === 4) {
        try { url = await croppedUrl(url, box); } catch (_) { /* fall back to the full frame */ }
      }
      const layer = h("div", { class: "cmp-layer", "aria-hidden": "true" }, h("img", { src: url, alt: "" }));
      const wrap = h("div", { class: "cmp-wrap cmp-layer" });
      // keep the overlay on the art when Fit, zoom or a resize changes the art's size
      const place = () => {
        const rect = { left: pre.offsetLeft + "px", top: pre.offsetTop + "px", width: pre.offsetWidth + "px", height: pre.offsetHeight + "px" };
        Object.assign(layer.style, rect);
        Object.assign(wrap.style, rect);
      };
      place();
      if (window.ResizeObserver) { follow = new ResizeObserver(place); follow.observe(pre); follow.observe(vp); }
      const handle = h("div", { class: "cmp-handle", role: "slider", tabindex: "0", "aria-label": "Compare source and art",
        "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round(pos)) });
      wrap.append(handle, h("span", { class: "cmp-tag", style: "left:4px" }, "SOURCE"),
        h("span", { class: "cmp-tag", style: "right:4px" }, "ASCII"));
      vp.append(layer, wrap);
      apply(layer, handle);
      const setPos = (p) => { pos = Math.max(0, Math.min(100, p)); apply(layer, handle); handle.setAttribute("aria-valuenow", String(Math.round(pos))); };
      handle.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        handle.setPointerCapture(ev.pointerId);
        const move = (e) => { const r = wrap.getBoundingClientRect(); setPos(((e.clientX - r.left) / r.width) * 100); };
        const up = () => { handle.removeEventListener("pointermove", move); handle.removeEventListener("pointerup", up); };
        handle.addEventListener("pointermove", move);
        handle.addEventListener("pointerup", up);
      });
      handle.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowLeft") { setPos(pos - 5); ev.preventDefault(); }
        else if (ev.key === "ArrowRight") { setPos(pos + 5); ev.preventDefault(); }
      });
    }
    function toggle() {
      if (!on && state.animated) { toast("Compare works on still images; this source is animated", "warn"); return; }
      const f = state.uploadedFile;
      if (!on && f && f.type && !f.type.startsWith("image/")) { toast("Compare needs an image source", "warn"); return; }
      on = !on;
      refresh();
    }
    return { refresh, toggle, enable() { on = true; }, get on() { return on; } };
  })();

  // ---------- preset deck (live thumbnails of every preset on the current source) ----------
  const deck = (() => {
    const section = h("div", { class: "section" }, h("h2", {}, "// PRESET DECK"));
    const grid = h("div", { class: "deck", role: "list" });
    const note = h("div", { class: "deck-note" });
    section.append(grid, note);
    const panel = el("tab-studio");
    panel.insertBefore(section, panel.firstChild);
    let builtFor = "", token = 0;
    const describe = (p) => [p.render_mode, p.color_mode && p.color_mode !== "none" ? p.color_mode.replace(/_/g, " ") : "mono"]
      .filter(Boolean).join(" · ");
    function fitThumb(thumb) {
      const pre = thumb.querySelector("pre");
      if (!pre) return;
      pre.style.fontSize = "4px";
      pre.style.lineHeight = "1";
      const s = Math.min((thumb.clientWidth - 8) / pre.scrollWidth, (thumb.clientHeight - 8) / pre.scrollHeight);
      if (s > 0 && isFinite(s)) pre.style.fontSize = (4 * s).toFixed(2) + "px";
    }
    const key = () => state.uploadedFile ? "f:" + state.uploadedFile.name + ":" + state.uploadedFile.size : "s:" + state.sampleName;
    function markActive() {
      const cur = el("preset-select").value;
      grid.querySelectorAll(".deck-card").forEach((c) => {
        const a = c.dataset.preset === cur;
        c.classList.toggle("active", a);
        c.setAttribute("aria-current", a ? "true" : "false");
      });
    }
    async function build() {
      if (!state.meta) return;
      const my = ++token;
      builtFor = key();
      grid.textContent = "";
      const f = state.uploadedFile;
      if (f && f.type && !f.type.startsWith("image/")) {
        note.textContent = "Thumbnails are skipped for video sources; pick a preset to preview it.";
      } else {
        note.textContent = "Live previews of each preset on your current image.";
      }
      const names = Object.keys(state.meta.presets);
      const cards = names.map((name) => {
        const thumb = h("div", { class: "deck-thumb loading" });
        const card = h("button", { class: "deck-card", type: "button", role: "listitem", title: "Apply preset: " + name,
          "data-preset": name, onclick: () => { el("preset-select").value = name; fire(el("preset-select"), "change"); } },
          thumb, h("span", { class: "deck-name" }, name.replace(/_/g, " ")),
          h("span", { class: "deck-meta" }, describe(state.meta.presets[name])));
        grid.append(card);
        return { name, thumb };
      });
      markActive();
      if (f && f.type && !f.type.startsWith("image/")) { cards.forEach((c) => c.thumb.classList.remove("loading")); return; }
      for (const c of cards) {
        if (my !== token) return;
        try {
          const fd = buildFormData();
          const cfg = { ...state.meta.defaults, ...state.meta.presets[c.name], custom_chars: "" };
          for (const [k, v] of Object.entries(cfg)) {
            if (v === null || v === undefined) fd.delete(k); else fd.set(k, String(v));
          }
          fd.set("width", "60");
          fd.set("max_frames", "1");
          const resp = await fetch("/api/render", { method: "POST", body: fd });
          if (!resp.ok) throw new Error(String(resp.status));
          const data = await resp.json();
          if (my !== token) return;
          const frag = data.animated && data.frames && data.frames.length ? data.frames[0].html_fragment : data.html_fragment;
          c.thumb.innerHTML = String(frag || "").replace(/\sid="[^"]*"/g, "");
          fitThumb(c.thumb);
        } catch (_) {
          c.thumb.textContent = "n/a";
        }
        c.thumb.classList.remove("loading");
      }
    }
    let timer = null;
    function maybeRebuild() {
      if (key() === builtFor) return;
      builtFor = key();
      clearTimeout(timer);
      timer = setTimeout(build, 350);
    }
    el("preset-select").addEventListener("change", markActive);
    const refit = () => grid.querySelectorAll(".deck-thumb").forEach(fitThumb);
    return { maybeRebuild, markActive, build, section, grid, refit };
  })();

  // ---------- toolbar additions ----------
  const tools = el("zoom-in-btn").parentElement;
  const tb = (id, label, title, onclick) => h("button", { id, class: "tool-btn", type: "button", title, onclick }, label);
  tools.append(
    tb("fit-btn", "Fit", "Fit art to screen (F)", fit),
    tb("compare-btn", "Compare", "Before/after compare slider (C)", () => compare.toggle()),
    tb("undo-btn", "Undo", "Undo (Ctrl+Z)", () => go(-1)),
    tb("redo-btn", "Redo", "Redo (Ctrl+Shift+Z)", () => go(1)),
    h("span", { id: "hist-pill", class: "badge", title: "Settings history" }, "HIST 0/0")
  );
  el("compare-btn").setAttribute("aria-pressed", "false");
  updHist();

  // ---------- modal shell ----------
  let lastFocus = null;
  function modal(title) {
    const box = h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title },
      h("div", { class: "modal-head" }, h("span", {}, "// " + title.toUpperCase()), h("kbd", {}, "Esc")));
    const scrim = h("div", { class: "modal-scrim", onmousedown: (e) => { if (e.target === scrim) close(scrim); } }, box);
    scrim.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.preventDefault(); close(scrim); } });
    document.body.append(scrim);
    return { scrim, box };
  }
  function open(m, focusEl) { lastFocus = document.activeElement; m.scrim.classList.add("open"); (focusEl || m.box).focus(); }
  function close(scrim) { scrim.classList.remove("open"); if (lastFocus && lastFocus.focus) lastFocus.focus(); }
  const anyOpen = () => !!document.querySelector(".modal-scrim.open");

  // ---------- command palette ----------
  const pal = modal("Command palette");
  const input = h("input", { class: "cmd-input", type: "text", placeholder: "Type a command, preset, mode, palette, export...",
    "aria-label": "Search commands", role: "combobox", "aria-expanded": "true", "aria-controls": "cmd-list", autocomplete: "off", spellcheck: "false" });
  const list = h("ul", { class: "cmd-list", id: "cmd-list", role: "listbox" });
  pal.box.append(h("div", { class: "cmd-input-row" }, input), list);
  let items = [], sel = 0;

  function actions() {
    const m = state.meta || {};
    const out = [];
    const cfg = getCurrentConfigDict();
    const add = (group, label, run, hint, current) => out.push({ group, label, run, hint: hint || "", current: !!current });
    const setSel = (id, v) => { el(id).value = v; fire(el(id), "change"); };
    add("File", "Open image, GIF or video...", () => el("file-input").click(), "O");
    (m.samples || []).forEach((v) => add("Sample", v, () => { el("sample-select").value = v; el("use-sample-btn").click(); }, "", !state.uploadedFile && state.sampleName === v));
    Object.keys(m.presets || {}).forEach((v) => add("Preset", v, () => setSel("preset-select", v), "", el("preset-select").value === v));
    (m.render_modes || []).forEach((v) => add("Mode", v, () => setSel("mode-select", v), "", cfg.render_mode === v));
    (m.artistic_styles || []).forEach((v) => add("Style", v, () => setSel("style-select", v), "", cfg.artistic_style === v));
    (m.color_modes || []).forEach((v) => add("Color", v, () => setSel("color-mode-select", v), "", cfg.color_mode === v));
    Object.keys(m.color_palettes || {}).forEach((v) => add("Palette", v, () => setSel("palette-select", v), "", cfg.color_palette === v));
    Object.keys(m.character_sets || {}).forEach((v) => add("Charset", v, () => setSel("charset-select", v), "", cfg.character_set === v));
    document.querySelectorAll(".exp-btn").forEach((b) => { if (!b.disabled) add("Export", "Export " + b.textContent.trim(), () => b.click()); });
    add("Toggle", "Dither", () => el("dither-cb").click(), "D", cfg.dither);
    add("Toggle", "Invert", () => el("invert-cb").click(), "I", cfg.invert);
    add("Toggle", "Face crop", () => el("face-crop-cb").click(), "", cfg.crop_to_face);
    add("Toggle", "Compare with source", () => compare.toggle(), "C", compare.on);
    add("View", "Fit art to screen", fit, "F");
    add("View", "Cycle phosphor colour", () => el("phosphor-btn").click(), "P");
    add("View", "CRT scanlines", () => el("crt-btn").click());
    add("View", "Light / dark theme", () => el("theme-btn").click(), "T");
    add("Edit", "Undo", () => go(-1), "Ctrl+Z");
    add("Edit", "Redo", () => go(1), "Ctrl+Shift+Z");
    add("Edit", "Copy art as text", () => el("copy-btn").click());
    add("Edit", "Reset settings to defaults", resetDefaults);
    add("Help", "Keyboard shortcuts", () => open(keys), "?");
    return out;
  }
  function score(q, text) {
    if (!q) return 1;
    let ti = 0, s = 0, streak = 0;
    for (const ch of q) {
      const at = text.indexOf(ch, ti);
      if (at < 0) return 0;
      streak = at === ti ? streak + 1 : 0;
      s += 1 + streak * 2 + (at === 0 || text[at - 1] === " " ? 3 : 0);
      ti = at + 1;
    }
    return s;
  }
  function highlight(label, q) {
    const frag = document.createDocumentFragment();
    let qi = 0;
    for (const ch of label) {
      if (qi < q.length && ch.toLowerCase() === q[qi]) { frag.append(h("mark", {}, ch)); qi++; }
      else frag.append(ch);
    }
    return frag;
  }
  function renderList() {
    const q = input.value.trim().toLowerCase();
    items = actions()
      .map((a) => ({ a, s: Math.max(score(q, a.label.toLowerCase()), score(q, (a.group + " " + a.label).toLowerCase()) * 0.8) }))
      .filter((x) => x.s > 0)
      .sort((x, y) => (q ? y.s - x.s : 0))
      .map((x) => x.a);
    if (q) items = items.slice(0, 40);
    sel = Math.min(sel, Math.max(0, items.length - 1));
    list.textContent = "";
    if (!items.length) { list.append(h("li", { class: "cmd-empty" }, "No matching command")); return; }
    let lastGroup = null;
    items.forEach((a, i) => {
      if (!q && a.group !== lastGroup) { list.append(h("li", { class: "cmd-group", role: "presentation" }, a.group.toUpperCase())); lastGroup = a.group; }
      const li = h("li", { class: "cmd-item", role: "option", id: "cmd-" + i, "aria-selected": i === sel ? "true" : "false",
        onmousemove: () => { if (sel !== i) { sel = i; mark(); } }, onclick: () => run(i) },
        h("span", {}, q ? h("span", { style: "color:var(--muted)" }, a.group + ": ") : null, highlight(a.label, q)),
        h("span", {}, a.current ? h("span", { class: "cur" }, "● current ") : null, a.hint ? h("kbd", {}, a.hint) : null));
      list.append(li);
    });
    mark();
  }
  function mark() {
    list.querySelectorAll(".cmd-item").forEach((li) => li.setAttribute("aria-selected", li.id === "cmd-" + sel ? "true" : "false"));
    const cur = el("cmd-" + sel);
    if (cur) { cur.scrollIntoView({ block: "nearest" }); input.setAttribute("aria-activedescendant", cur.id); }
  }
  function run(i) {
    const a = items[i];
    if (!a) return;
    close(pal.scrim);
    setTimeout(a.run, 0);
  }
  input.addEventListener("input", () => { sel = 0; renderList(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { sel = Math.min(items.length - 1, sel + 1); mark(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { sel = Math.max(0, sel - 1); mark(); e.preventDefault(); }
    else if (e.key === "Enter") { run(sel); e.preventDefault(); }
  });
  function openPalette() { input.value = ""; sel = 0; renderList(); open(pal, input); }

  // ---------- shortcut sheet ----------
  const keys = modal("Keyboard shortcuts");
  const rows = [
    ["Ctrl / Cmd + K", "Command palette"], ["Ctrl + Z / Ctrl + Shift + Z", "Undo / redo settings"],
    ["[  ]", "Previous / next preset"], ["+  -", "Zoom the art"], ["F", "Fit art to screen"],
    ["C", "Compare with source"], ["D / I", "Toggle dither / invert"], ["P", "Cycle phosphor colour"],
    ["T", "Light / dark theme"], ["O", "Open a file"], ["Space", "Play / pause animation"],
    ["Drag", "Pan large art"], ["?", "This sheet"]
  ];
  const grid = h("div", { class: "keys-grid", tabindex: "-1" });
  rows.forEach(([k, d]) => grid.append(h("kbd", {}, k), h("span", {}, d)));
  keys.box.append(grid);

  // ---------- header buttons ----------
  const actionsBar = document.querySelector(".header-actions");
  actionsBar.insertBefore(h("button", { type: "button", class: "primary", title: "Command palette (Ctrl+K)", onclick: openPalette }, "Commands  Ctrl+K"), actionsBar.firstChild);
  actionsBar.append(h("button", { type: "button", title: "Keyboard shortcuts (?)", "aria-label": "Keyboard shortcuts", onclick: () => open(keys, grid) }, "?"));

  // ---------- global keys ----------
  document.addEventListener("keydown", (ev) => {
    const mod = ev.ctrlKey || ev.metaKey;
    if (mod && (ev.key === "k" || ev.key === "K")) { ev.preventDefault(); if (anyOpen()) close(pal.scrim); else openPalette(); return; }
    if (anyOpen() || isTyping(ev.target)) return;
    if (mod && (ev.key === "z" || ev.key === "Z")) { ev.preventDefault(); go(ev.shiftKey ? 1 : -1); return; }
    if (mod && (ev.key === "y" || ev.key === "Y")) { ev.preventDefault(); go(1); return; }
    if (mod || ev.altKey) return;
    const k = ev.key.toLowerCase();
    if (ev.key === "?") open(keys, grid);
    else if (k === "c") compare.toggle();
    else if (k === "f") fit();
    else if (k === "p") el("phosphor-btn").click();
    else if (k === "t") el("theme-btn").click();
    else if (k === "o") el("file-input").click();
  }, true);

  // ---------- editor layout: Styles | Canvas | Settings + floating dock ----------
  const workspace = document.querySelector(".workspace");
  const settings = workspace.querySelector("aside");
  settings.classList.add("settings-panel");
  settings.setAttribute("aria-label", "Settings");
  settings.querySelectorAll(".section h2").forEach((t) => { t.textContent = "/ " + t.textContent.replace(/^\/+\s*/, ""); });

  const search = h("input", { type: "text", class: "style-search", placeholder: "Search styles", "aria-label": "Search styles" });
  const filters = h("div", { class: "seg", role: "group", "aria-label": "Filter styles" });
  let filter = "all";
  const isHiRes = (p) => /half_block|braille|quadrant/.test(p.render_mode || "");
  const matchesFilter = (p) => {
    if (!p || filter === "all") return true;
    if (filter === "color") return p.color_mode && p.color_mode !== "none";
    if (filter === "mono") return !p.color_mode || p.color_mode === "none";
    return isHiRes(p);
  };
  function applyFilter() {
    const q = search.value.trim().toLowerCase();
    deck.grid.querySelectorAll(".deck-card").forEach((c) => {
      const p = state.meta && state.meta.presets[c.dataset.preset];
      const okQ = !q || c.textContent.toLowerCase().includes(q) || c.dataset.preset.includes(q);
      c.hidden = !(okQ && matchesFilter(p));
    });
  }
  [["all", "All"], ["color", "Colour"], ["mono", "Mono"], ["hires", "Hi-res"]].forEach(([id, label]) => {
    filters.append(h("button", { type: "button", class: id === "all" ? "on" : "", "aria-pressed": id === "all" ? "true" : "false",
      onclick: (e) => {
        filter = id;
        filters.querySelectorAll("button").forEach((b) => { const on = b === e.currentTarget; b.classList.toggle("on", on); b.setAttribute("aria-pressed", String(on)); });
        applyFilter();
      } }, label));
  });
  search.addEventListener("input", applyFilter);
  deck.section.querySelector("h2").remove();
  const stylesPanel = h("section", { id: "styles-panel", "aria-label": "Styles" },
    h("div", { class: "pane-head" }, h("h1", {}, "Styles"), h("span", { id: "style-count" }, "")),
    search, filters, deck.grid, deck.section.querySelector(".deck-note"));
  deck.section.remove();
  workspace.insertBefore(stylesPanel, workspace.firstChild);
  new MutationObserver(() => {
    const n = deck.grid.querySelectorAll(".deck-card").length;
    el("style-count").textContent = n ? n + " styles" : "";
    applyFilter();
  }).observe(deck.grid, { childList: true });
  new ResizeObserver(() => deck.refit()).observe(stylesPanel);

  // header: concise search trigger, phosphor recolours only the art (UI keeps one signal colour)
  const cmdBtn = document.querySelector(".header-actions button.primary");
  cmdBtn.textContent = "Search commands";
  cmdBtn.append(h("kbd", {}, "Ctrl K"));
  el("phosphor-btn").addEventListener("click", () => document.documentElement.style.removeProperty("--accent"));
  el("phosphor-btn").title = "Art colour";

  // floating dock
  const dockBtn = (ico, label, title, onclick, id) => h("button", { type: "button", title, onclick, id: id || null },
    h("span", { class: "ico", "aria-hidden": "true" }, ico), h("span", { class: "lbl" }, label));
  const pickRandom = (arr) => arr[Math.floor(Math.random() * arr.length)];
  const dock = h("div", { class: "dock", role: "toolbar", "aria-label": "Quick actions" },
    dockBtn("↑", "Upload", "Open an image, GIF or video (O)", () => el("file-input").click()),
    dockBtn("⇄", "Shuffle", "Apply a random style", () => {
      const names = Object.keys(state.meta.presets).filter((n) => n !== el("preset-select").value);
      const n = pickRandom(names);
      el("preset-select").value = n; fire(el("preset-select"), "change");
      toast("Style: " + n.replace(/_/g, " "));
    }),
    dockBtn("◐", "Restyle", "Randomise colour, palette and character set", () => {
      const m = state.meta;
      const cfg = { ...getCurrentConfigDict(),
        color_mode: pickRandom(m.color_modes.filter((c) => c !== "none")),
        color_palette: pickRandom(Object.keys(m.color_palettes)),
        character_set: pickRandom(Object.keys(m.character_sets)), custom_chars: "" };
      el("preset-select").value = "(custom)";
      applyAndRender(cfg);
      toast("Restyled: " + cfg.color_palette + " · " + cfg.character_set);
    }),
    h("span", { class: "sep", "aria-hidden": "true" }),
    dockBtn("│", "Compare", "Before / after (C)", () => compare.toggle(), "dock-compare"),
    dockBtn("⤢", "Fit", "Fit to screen (F)", fit),
    h("span", { class: "sep", "aria-hidden": "true" }),
    dockBtn("↓", "Export PNG", "Download as PNG", () => document.querySelector('.exp-btn[data-fmt="png"]').click())
  );
  document.querySelector("main").append(dock);
  const syncDock = () => {
    const b = el("dock-compare");
    b.classList.toggle("on", compare.on);
    b.setAttribute("aria-pressed", String(compare.on));
  };
  const coreRefresh = compare.refresh;
  compare.refresh = async function () { syncDock(); return coreRefresh(); };
  const coreToggle = compare.toggle;
  compare.toggle = function () { coreToggle(); syncDock(); store.set("compare-off", !compare.on); };
  // the before/after split is the studio's default view for still images
  if (!store.get("compare-off", false)) compare.enable();
  syncDock();
})();
"""
