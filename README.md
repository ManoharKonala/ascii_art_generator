<div align="center">

<img src="docs/readme/banner.svg" alt="ASCII Studio: turn images and video into ASCII, LEGO bricks, pixel art, Braille, mosaic, halftone, 1-bit dither and cross-stitch" width="100%">

<br>

<a href="#-01--quick-start"><img alt="01 quick start" src="https://img.shields.io/badge/%2F%2001-quick%20start-ff5a1f?style=flat-square&labelColor=0a0a0a"></a>
<a href="#-02--the-studio"><img alt="02 the studio" src="https://img.shields.io/badge/%2F%2002-the%20studio-ff5a1f?style=flat-square&labelColor=0a0a0a"></a>
<a href="#-03--31-styles"><img alt="03 31 styles" src="https://img.shields.io/badge/%2F%2003-31%20styles-ff5a1f?style=flat-square&labelColor=0a0a0a"></a>
<a href="#-04--live-effects"><img alt="04 live effects" src="https://img.shields.io/badge/%2F%2004-live%20effects-ff5a1f?style=flat-square&labelColor=0a0a0a"></a>
<a href="#-06--command-line"><img alt="06 command line" src="https://img.shields.io/badge/%2F%2006-cli-ff5a1f?style=flat-square&labelColor=0a0a0a"></a>
<a href="#-07--rest-api"><img alt="07 REST API" src="https://img.shields.io/badge/%2F%2007-rest%20api-ff5a1f?style=flat-square&labelColor=0a0a0a"></a>

<img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-ededed?style=flat-square&labelColor=0a0a0a">
<img alt="FastAPI" src="https://img.shields.io/badge/web-fastapi-ededed?style=flat-square&labelColor=0a0a0a">
<img alt="Zero uploads to the cloud" src="https://img.shields.io/badge/uploads%20to%20the%20cloud-0-ededed?style=flat-square&labelColor=0a0a0a">
<img alt="MIT license" src="https://img.shields.io/badge/license-MIT-ededed?style=flat-square&labelColor=0a0a0a">

</div>

**ASCII Studio** turns photos, GIFs and videos into text art. It doesn't just map brightness to a character: it
measures how much ink each glyph in your font actually covers, finds edges and their direction, and picks
characters that follow the shape. You get sixteen render modes, from classic ASCII and Braille to LEGO studs and
1-bit dither, in a browser studio, a desktop app or the command line. Everything runs on your machine.

<p align="center">
  <img src="docs/readme/studio.png" alt="The ASCII Studio web app: style library on the left, the synthwave glow style with the before/after compare slider in the middle, settings with plain-language help on the right" width="100%">
  <br><sub><code>synthwave_glow</code> on the built-in portrait, with the before/after slider pulled left. Drag it, or focus it and use the arrow keys.</sub>
</p>

<br>

## / 01 — Quick start

```bash
git clone https://github.com/ManoharKonala/ascii_art_generator.git
cd ascii_art_generator
pip install -r requirements.txt
python art_generator.py --web          # opens the studio at http://127.0.0.1:8000
```

| You want | Run |
| --- | --- |
| The browser studio (recommended) | `python art_generator.py --web` |
| The desktop app (Tkinter) | `python art_generator.py` |
| A one-off render in the terminal | `python art_generator.py --cli -i photo.jpg --preset portrait` |
| The `ascii-studio` commands on your PATH | `pip install -e ".[dev]"`, then `ascii-studio-web` or `ascii-studio --help` |

<details>
<summary><b>More ways to start the web server</b></summary>

```bash
ascii-studio-web
ascii-studio --web --host 127.0.0.1 --port 8000 --no-browser
python -m ascii_studio.web --host 0.0.0.0 --port 8080
```

The page is one self-contained file served by FastAPI: no CDN, no tracking, no account.
</details>

<br>

## / 02 — The studio

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/readme/intro.png" alt="The intro screen: Turn images and video into LEGO bricks, over an animated field of ASCII glyphs">
<p><b>Open, drop, done.</b> Press <kbd>Enter</kbd> to start with a built-in sample, or drop an image, GIF or
video anywhere on the page.</p>
</td>
<td width="50%" valign="top">
<img src="docs/readme/palette.png" alt="The command palette, filtered to 'pix', listing the pixel_art preset and the pixel mode">
<p><b>Everything is one search away.</b> <kbd>Ctrl</kbd> + <kbd>K</kbd> opens the command palette: every style, mode,
palette and action, fuzzy-matched as you type.</p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/readme/help.png" alt="The settings panel with a plain-language explanation under each control">
<p><b>No jargon required.</b> Every control says what it does in plain words, and the <kbd>i</kbd> buttons go
further. Settings that don't apply right now tell you why.</p>
</td>
<td width="50%" valign="top">
<img src="docs/readme/mobile.png" alt="The studio on a 390 px wide phone screen showing the pixel art style" width="62%">
<p><b>Works on a phone.</b> The layout folds to one column, the toolbars scroll sideways, and the art fits the
screen.</p>
</td>
</tr>
</table>

<details>
<summary><b>What else is in there</b></summary>

| | |
| --- | --- |
| **Before / after** | A slider over the art shows the source underneath. <kbd>C</kbd> toggles it. |
| **Undo / redo** | Every settings change is recorded. <kbd>Ctrl</kbd> + <kbd>Z</kbd>, <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>Z</kbd>. |
| **Webcam** | <kbd>W</kbd> renders your camera live, in any style. |
| **Living ASCII** | <kbd>L</kbd> plays the art as a moving scene with the effects on top, and records it. |
| **Animation** | GIFs and videos play frame by frame in the browser and export as GIF, MP4, AVI or a standalone HTML player. |
| **Saved styles** | Star a style (or press <kbd>S</kbd> on its card) and the ★ filter shows only your favourites. |
| **Config files** | Save and load every setting as JSON. |
| **Phosphor and CRT** | Tint mono art green, amber, cyan or white (<kbd>P</kbd>), and switch the screen curvature on or off. |
</details>

<br>

## / 03 — 31 styles

Every style is a preset over the same engine, and every one is one click in the library. The tiles below are real
PNG exports of the built-in portrait at 80 columns.

<p align="center">
  <img src="docs/readme/tour.gif" alt="Fourteen styles in turn: portrait, pixel art, LEGO bricks, Braille HD, risograph zine, synthwave glow, matrix code, mosaic tiles, diamond dust, Commodore dither, thermal vision, cross-stitch, comic pop and barcode rain" width="720">
</p>

<details open>
<summary><b>Pixel &amp; blocks</b> · half blocks, quadrants, pixel art, mosaic, LEGO</summary>
<br>
<img src="docs/readme/styles-pixel_blocks.png" alt="Ten pixel and block styles: terminal halfblock, cyberpunk neon, quadrant hd, synthwave glow, vaporwave dream, gameboy pocket, thermal vision, lego bricks, pixel art, mosaic tiles">
</details>

<details>
<summary><b>ASCII &amp; text</b> · characters, edge strokes, mixed glyphs</summary>
<br>
<img src="docs/readme/styles-ascii_text.png" alt="ASCII and text styles including portrait, vibrant painting, comic pop, light print, woodcut print, matrix code, amber terminal and cyanotype print">
</details>

<details>
<summary><b>Print &amp; dither</b> · halftone, 1-bit dither, Braille</summary>
<br>
<img src="docs/readme/styles-print_dither.png" alt="Print and dither styles including braille hd, halftone noir, commodore dither, risograph zine and infrared scan">
</details>

<details>
<summary><b>Geometric</b> · cross-stitch, diamonds, lines, diagonals, box drawing</summary>
<br>
<img src="docs/readme/styles-geometric.png" alt="Geometric styles: blueprint box, cross stitch, diamond dust, barcode rain, engraved hatch">
</details>

<details>
<summary><b>The sixteen render modes</b></summary>

| Mode | What it draws |
| --- | --- |
| `ascii` | Characters chosen by measured ink coverage, with contrast, denoise and tone shaping |
| `directional` | Edge strokes (`\|`, `-`, `/`, `\`) that follow the direction of each edge |
| `mixed` | Edge strokes on outlines, tone characters inside |
| `half_block` | `▀` with separate top and bottom colours: twice the vertical detail |
| `quadrant` | 2×2 quarter blocks with the best two-colour split per cell |
| `braille` | 2×4 dots per character: eight times the detail of plain ASCII |
| `box_edge` | Connected box-drawing lines, like a schematic |
| `halftone` | Dot sizes like a printed newspaper photo |
| `dither` | 1-bit error-diffusion dither in two palette colours |
| `pixel` | Chunky square pixels with a reduced colour count |
| `mosaic` | Square tiles with grout lines |
| `lego` | One brick per cell, with a stud on top |
| `cross` | Cross-stitch marks on a fabric grid |
| `diamond` | Diamond shapes sized by brightness |
| `lines` | Horizontal bars, like a barcode or scanlines |
| `diagonal` | Diagonal hatching, like an engraving |

On top of the mode: 4 colour modes, 19 palettes, 13 artistic styles, 14 character sets (or your own), dither,
invert, face crop, brightness, contrast and gamma.
</details>

<br>

## / 04 — Live effects

<p align="center">
  <img src="docs/readme/effects.png" alt="The FX tab with the Retro CRT look applied to the matrix code style: glow, scanlines, vignette and CRT screen switched on" width="100%">
</p>

The **FX** tab layers screen effects over the art without re-rendering it: **glow**, **chromatic split**,
**scanlines**, **vignette**, **CRT screen**, **film grain** and **glitch**, each with its own strength. Two
one-click looks (*Retro CRT*, *VHS glitch*) set several at once, and a **backdrop** can put the source photo behind
the glyphs.

The effects come with you: PNG export, snapshots and Living ASCII recordings include them.

<br>

## / 05 — Keyboard

| Keys | Action | | Keys | Action |
| --- | --- | --- | --- | --- |
| <kbd>Ctrl</kbd> + <kbd>K</kbd> | Command palette | | <kbd>C</kbd> | Compare with source |
| <kbd>Ctrl</kbd> + <kbd>Z</kbd> | Undo settings | | <kbd>D</kbd> / <kbd>I</kbd> | Toggle dither / invert |
| <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>Z</kbd> | Redo settings | | <kbd>P</kbd> | Cycle phosphor colour |
| <kbd>[</kbd> <kbd>]</kbd> | Previous / next style | | <kbd>T</kbd> | Light / dark theme |
| <kbd>+</kbd> <kbd>-</kbd> | Zoom the art | | <kbd>O</kbd> | Open a file |
| <kbd>F</kbd> | Fit art to screen | | <kbd>W</kbd> | Webcam on / off |
| <kbd>Space</kbd> | Play / pause animation | | <kbd>L</kbd> | Living ASCII |
| <kbd>?</kbd> | Shortcut sheet | | <kbd>S</kbd> | Save the focused style |

<br>

## / 06 — Command line

The CLI covers the same engine, plus batch jobs and playback in the terminal.
Run it as `python art_generator.py --cli ...`, or `ascii-studio ...` after `pip install -e .`.

```bash
python art_generator.py --list-presets
python art_generator.py --cli -i portrait.jpg -o portrait.txt --preset portrait --width 140
python art_generator.py --cli -i photo.jpg --mode half_block --color --fit-terminal
```

<details>
<summary><b>More examples</b></summary>

```bash
# Braille with dither, as a scalable SVG
python art_generator.py --cli -i landscape.jpg -o landscape.svg --mode braille --dither --color

# One of the 31 styles as a standalone HTML page
python art_generator.py --cli -i city.jpg -o city.html --preset cyberpunk_neon

# Printable, inverted line art
python art_generator.py --cli -i photo.jpg -o sketch.png --preset light_print

# Video: play it in the terminal and export an animated GIF
python art_generator.py --cli -i clip.mp4 --mode half_block --color --fps 12 --max-frames 90 --play -o ascii_clip.gif

# GIF to a self-contained HTML player
python art_generator.py --cli -i anim.gif --mode ascii --color --palette neon -o anim_player.html

# A whole folder to PNGs
python art_generator.py --cli --batch -i ./photos -o ./ascii_out --format png --preset terminal_halfblock
```
</details>

<details>
<summary><b>Export formats</b></summary>

| Still | Animated |
| --- | --- |
| `txt` plain text | `gif` animated GIF |
| `ansi` 24-bit colour for terminals | `mp4`, `avi` video |
| `html` standalone page with a copy button | `html-anim` self-contained player with play/pause and speed |
| `svg` crisp at any zoom | |
| `png`, `jpg`, `webp` with full colour | |

Every renderer produces the same grid of characters, foreground and background colours, so the preview and every
export match.
</details>

<br>

## / 07 — REST API

The studio is a thin page over a small API you can call yourself.

| Endpoint | Does |
| --- | --- |
| `GET /api/health` | Health check |
| `GET /api/metadata` | Modes, styles, colour modes, palettes, character sets, presets, samples and defaults |
| `GET /api/sample/{name}` | PNG of a built-in sample image |
| `POST /api/render` | Render an upload or a sample: text, HTML fragment, colours, animation frames |
| `POST /api/export` | Download any still or animated format |

```bash
curl -s -X POST http://127.0.0.1:8000/api/export \
  -F sample=portrait_demo -F render_mode=lego -F color_mode=true_color -F width=80 -F format=png \
  -o lego.png
```

<br>

## / 08 — How it's built

```text
ascii_art_generator/
├── art_generator.py        launcher: GUI by default, --web, --cli
├── src/ascii_studio/
│   ├── config.py           RenderConfig, 31 presets, palettes, the render result type
│   ├── calibration.py      measures each glyph's ink coverage in your font
│   ├── pipeline.py         orientation, luminance, styles, contrast, edges, dithering
│   ├── renderers.py        the sixteen render modes (vectorised NumPy)
│   ├── exporters.py        TXT, ANSI, HTML, SVG, PNG/JPG/WEBP (with glyph fallback fonts)
│   ├── media.py            GIF/video decoding, terminal playback, GIF/MP4/HTML export
│   ├── web.py              FastAPI app and the studio page
│   ├── _ui_plus.py         compare, command palette, undo, zoom, shortcuts
│   ├── _ui_fx.py           intro screen, decode reveal, mode chips
│   ├── _ui_live.py         webcam, Living ASCII, effects in exports
│   ├── _ui_help.py         plain-language help for every control
│   ├── _ui_pro.py          style library, FX tab, backdrop
│   ├── cli.py              command line and batch mode
│   └── gui.py              Tkinter desktop app
├── benchmarks/             performance suite
└── tests/                  unit, CLI, GUI, web and end-to-end tests
```

<details>
<summary><b>Develop and test</b></summary>

```bash
pip install -e ".[dev]"
pytest
ruff check .
python benchmarks/run_benchmarks.py --quick
```
</details>

<br>

<div align="center">
<sub><code>/ MIT licensed</code> · see <a href="LICENSE">LICENSE</a></sub>
</div>
