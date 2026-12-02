"""ASCII Studio core configuration, presets, and canonical render result types."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

RenderMode = Literal[
    "ascii",
    "directional",
    "half_block",
    "braille",
    "quadrant",
    "box_edge",
    "halftone",
]
ColorMode = Literal["none", "true_color", "palette", "palette_density"]
ArtisticStyle = Literal[
    "photorealistic",
    "sketch",
    "painting",
    "comic",
    "vintage",
    "cyberpunk",
    "minimalist",
    "abstract",
    "woodcut",
    "synthwave",
    "watercolor",
    "noir",
    "thermal",
]

CHARACTER_SETS: Dict[str, str] = {
    "professional": (
        "$@B%8&#WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. "
    ),
    "ultra_sharp": "@#S%?*+;:,. ",
    "blocks_pro": "█▓▒░▄▀ ",
    "classic_pro": "@%#*+=-:. ",
    "artistic_blocks": "█▓▒░▄▀▐▌▊▋ ",
    "double_width": "█▉▊▋▌▍▎▏ ",
    "shaded_blocks": "█▓▒░ ",
    "fine_blocks": "█▉▊▋▌▍▎▏▁▂▃▄▅▆▇ ",
    "mixed_symbols": "█▓▒░■□▪▫●○◐◑◒◓ ",
    "halftone_dots": "●•·. ",
    "code_glyphs": "#{}[]<>=+-/;:,. ",
    "binary": "0O1l:. ",
    "hatching": "▓▒#%=+-·. ",
    "custom": "",
}

ARTISTIC_STYLES: Tuple[str, ...] = (
    "photorealistic",
    "sketch",
    "painting",
    "comic",
    "vintage",
    "cyberpunk",
    "minimalist",
    "abstract",
    "woodcut",
    "synthwave",
    "watercolor",
    "noir",
    "thermal",
)

RENDER_MODES: Tuple[str, ...] = (
    "ascii",
    "directional",
    "half_block",
    "braille",
    "quadrant",
    "box_edge",
    "halftone",
    "mosaic",
    "lego",
    "pixel",
    "dither",
    "cross",
    "diamond",
    "lines",
    "diagonal",
    "mixed",
)
COLOR_MODES: Tuple[str, ...] = ("none", "true_color", "palette", "palette_density")

# Ordered dark-to-light (or low-intensity to high-intensity) RGB stops.
COLOR_PALETTES: Dict[str, List[Tuple[int, int, int]]] = {
    "grayscale": [(0, 0, 0), (64, 64, 64), (128, 128, 128), (192, 192, 192), (255, 255, 255)],
    "rainbow": [
        (75, 0, 130),
        (0, 0, 255),
        (0, 255, 0),
        (255, 255, 0),
        (255, 165, 0),
        (255, 0, 0),
        (238, 130, 238),
    ],
    "fire": [(30, 0, 0), (139, 0, 0), (255, 0, 0), (255, 165, 0), (255, 255, 0), (255, 255, 255)],
    "ocean": [(0, 0, 0), (0, 0, 139), (70, 130, 180), (135, 206, 235), (255, 255, 255)],
    "forest": [(0, 0, 0), (0, 100, 0), (34, 139, 34), (144, 238, 144), (255, 255, 255)],
    "sunset": [
        (15, 10, 30),
        (140, 20, 70),
        (220, 20, 60),
        (255, 165, 0),
        (255, 218, 185),
        (255, 255, 255),
    ],
    "neon": [(10, 5, 35), (120, 0, 255), (255, 0, 180), (0, 230, 255), (235, 255, 255)],
    "matrix": [(0, 8, 2), (0, 70, 20), (0, 160, 50), (60, 255, 110), (220, 255, 225)],
    "amber_crt": [(12, 6, 0), (90, 45, 0), (190, 110, 10), (255, 176, 40), (255, 236, 190)],
    "vaporwave": [(20, 8, 45), (110, 40, 160), (255, 95, 190), (95, 230, 255), (255, 250, 255)],
    "ice": [(2, 10, 25), (20, 60, 110), (70, 150, 210), (170, 225, 250), (255, 255, 255)],
    "gameboy": [(15, 56, 15), (48, 98, 48), (139, 172, 15), (155, 188, 15)],
    "blood": [(10, 0, 0), (80, 0, 10), (170, 10, 25), (235, 60, 60), (255, 220, 210)],
    "gold": [(12, 8, 2), (90, 60, 15), (180, 130, 40), (240, 200, 100), (255, 248, 220)],
    "cyanotype": [(5, 20, 60), (16, 52, 120), (60, 110, 170), (170, 200, 225), (245, 248, 250)],
    "commodore": [(24, 18, 76), (64, 50, 133), (108, 94, 181), (160, 150, 230), (236, 234, 255)],
    "risograph": [(26, 22, 58), (0, 120, 191), (255, 72, 176), (255, 214, 0), (255, 250, 236)],
    "infrared": [(8, 0, 20), (90, 0, 90), (230, 30, 90), (255, 150, 120), (255, 245, 235)],
    "toxic": [(4, 12, 4), (30, 70, 10), (110, 190, 20), (210, 255, 60), (250, 255, 220)],
}

PRESETS: Dict[str, Dict[str, Any]] = {
    "portrait": {
        "render_mode": "directional",
        "character_set": "professional",
        "artistic_style": "photorealistic",
        "color_mode": "none",
        "width": 120,
        "clahe_clip_limit": 3.0,
        "edge_enhancement": 0.15,
        "use_s_curve": True,
        "crop_to_face": True,
        "dither": False,
        "invert": False,
    },
    "terminal_halfblock": {
        "render_mode": "half_block",
        "character_set": "blocks_pro",
        "artistic_style": "photorealistic",
        "color_mode": "true_color",
        "width": 100,
        "clahe_clip_limit": 2.0,
        "edge_enhancement": 0.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "braille_hd": {
        "render_mode": "braille",
        "character_set": "professional",
        "artistic_style": "photorealistic",
        "color_mode": "true_color",
        "width": 100,
        "clahe_clip_limit": 2.5,
        "edge_enhancement": 0.1,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": True,
        "invert": False,
    },
    "vibrant_painting": {
        "render_mode": "ascii",
        "character_set": "artistic_blocks",
        "artistic_style": "painting",
        "color_mode": "palette",
        "color_palette": "rainbow",
        "width": 110,
        "clahe_clip_limit": 3.5,
        "edge_enhancement": 0.2,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": True,
        "invert": False,
    },
    "comic_pop": {
        "render_mode": "directional",
        "character_set": "mixed_symbols",
        "artistic_style": "comic",
        "color_mode": "palette",
        "color_palette": "fire",
        "width": 100,
        "clahe_clip_limit": 4.0,
        "edge_enhancement": 0.3,
        "use_s_curve": False,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "light_print": {
        "render_mode": "directional",
        "character_set": "professional",
        "artistic_style": "sketch",
        "color_mode": "none",
        "width": 120,
        "clahe_clip_limit": 2.5,
        "edge_enhancement": 0.2,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": True,
    },
    "cyberpunk_neon": {
        "render_mode": "half_block",
        "character_set": "fine_blocks",
        "artistic_style": "cyberpunk",
        "color_mode": "palette",
        "color_palette": "neon",
        "width": 110,
        "clahe_clip_limit": 3.0,
        "edge_enhancement": 0.15,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "quadrant_hd": {
        "render_mode": "quadrant",
        "character_set": "blocks_pro",
        "artistic_style": "photorealistic",
        "color_mode": "true_color",
        "width": 100,
        "clahe_clip_limit": 2.5,
        "edge_enhancement": 0.1,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "blueprint_box": {
        "render_mode": "box_edge",
        "character_set": "professional",
        "artistic_style": "photorealistic",
        "color_mode": "palette",
        "color_palette": "ice",
        "width": 110,
        "clahe_clip_limit": 2.5,
        "edge_enhancement": 0.25,
        "directional_threshold": 0.25,
        "use_s_curve": False,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
        "brightness": 0.15,
        "gamma": 0.7,
    },
    "woodcut_print": {
        "render_mode": "directional",
        "character_set": "classic_pro",
        "artistic_style": "woodcut",
        "color_mode": "none",
        "width": 110,
        "clahe_clip_limit": 3.0,
        "edge_enhancement": 0.25,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": True,
        "invert": False,
    },
    "synthwave_glow": {
        "render_mode": "quadrant",
        "character_set": "fine_blocks",
        "artistic_style": "synthwave",
        "color_mode": "true_color",
        "color_palette": "neon",
        "width": 100,
        "clahe_clip_limit": 2.5,
        "edge_enhancement": 0.15,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "halftone_noir": {
        "render_mode": "halftone",
        "character_set": "halftone_dots",
        "artistic_style": "noir",
        "color_mode": "none",
        "width": 100,
        "clahe_clip_limit": 2.5,
        "edge_enhancement": 0.1,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "matrix_code": {
        "render_mode": "ascii",
        "character_set": "code_glyphs",
        "artistic_style": "cyberpunk",
        "color_mode": "palette_density",
        "color_palette": "matrix",
        "width": 120,
        "clahe_clip_limit": 3.5,
        "edge_enhancement": 0.2,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "amber_terminal": {
        "render_mode": "directional",
        "character_set": "classic_pro",
        "artistic_style": "vintage",
        "color_mode": "palette",
        "color_palette": "amber_crt",
        "width": 110,
        "clahe_clip_limit": 3.0,
        "edge_enhancement": 0.2,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "vaporwave_dream": {
        "render_mode": "quadrant",
        "character_set": "blocks_pro",
        "artistic_style": "synthwave",
        "color_mode": "palette",
        "color_palette": "vaporwave",
        "width": 100,
        "clahe_clip_limit": 2.5,
        "edge_enhancement": 0.05,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": True,
        "invert": False,
    },
    "gameboy_pocket": {
        "render_mode": "half_block",
        "character_set": "shaded_blocks",
        "artistic_style": "minimalist",
        "color_mode": "palette",
        "color_palette": "gameboy",
        "width": 80,
        "clahe_clip_limit": 2.0,
        "edge_enhancement": 0.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "dither": True,
        "invert": False,
    },
    "cyanotype_print": {
        "render_mode": "ascii",
        "character_set": "hatching",
        "artistic_style": "woodcut",
        "color_mode": "palette",
        "color_palette": "cyanotype",
        "width": 120,
        "clahe_clip_limit": 3.0,
        "edge_enhancement": 0.25,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
        "brightness": 0.05,
        "gamma": 0.85,
    },
    "thermal_vision": {
        "render_mode": "half_block",
        "character_set": "blocks_pro",
        "artistic_style": "thermal",
        "color_mode": "true_color",
        "width": 100,
        "clahe_clip_limit": 2.0,
        "edge_enhancement": 0.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
    },
    "gilded_engraving": {
        "render_mode": "directional",
        "character_set": "professional",
        "artistic_style": "noir",
        "color_mode": "palette",
        "color_palette": "gold",
        "width": 130,
        "clahe_clip_limit": 3.5,
        "edge_enhancement": 0.3,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
        "brightness": 0.1,
        "gamma": 0.75,
    },
    "binary_ice": {
        "render_mode": "ascii",
        "character_set": "binary",
        "artistic_style": "photorealistic",
        "color_mode": "palette",
        "color_palette": "ice",
        "width": 110,
        "clahe_clip_limit": 2.5,
        "edge_enhancement": 0.1,
        "use_s_curve": True,
        "crop_to_face": False,
        "dither": False,
        "invert": False,
        "brightness": 0.1,
        "gamma": 0.8,
    },
    "lego_bricks": {
        "render_mode": "lego",
        "color_mode": "true_color",
        "artistic_style": "photorealistic",
        "width": 72,
        "dither": False,
        "character_set": "professional",
        "clahe_clip_limit": 2.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.0,
        "contrast": 1.15,
        "gamma": 1.0,
        "edge_enhancement": 0.2,
    },
    "pixel_art": {
        "render_mode": "pixel",
        "color_mode": "true_color",
        "artistic_style": "photorealistic",
        "width": 96,
        "dither": True,
        "character_set": "professional",
        "clahe_clip_limit": 2.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.0,
        "contrast": 1.25,
        "gamma": 1.0,
        "edge_enhancement": 0.2,
    },
    "mosaic_tiles": {
        "render_mode": "mosaic",
        "color_mode": "true_color",
        "artistic_style": "painting",
        "width": 88,
        "dither": False,
        "character_set": "professional",
        "clahe_clip_limit": 2.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.0,
        "contrast": 1.2,
        "gamma": 1.0,
        "edge_enhancement": 0.2,
    },
    "commodore_dither": {
        "render_mode": "dither",
        "color_mode": "palette",
        "color_palette": "commodore",
        "artistic_style": "photorealistic",
        "width": 120,
        "dither": False,
        "character_set": "professional",
        "clahe_clip_limit": 2.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.0,
        "contrast": 1.3,
        "gamma": 1.0,
        "edge_enhancement": 0.2,
    },
    "risograph_zine": {
        "render_mode": "dither",
        "color_mode": "palette",
        "color_palette": "risograph",
        "artistic_style": "photorealistic",
        "width": 120,
        "dither": True,
        "character_set": "professional",
        "clahe_clip_limit": 2.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.0,
        "contrast": 1.35,
        "gamma": 0.9,
        "edge_enhancement": 0.2,
    },
    "cross_stitch": {
        "render_mode": "cross",
        "color_mode": "true_color",
        "artistic_style": "painting",
        "width": 110,
        "dither": False,
        "character_set": "professional",
        "clahe_clip_limit": 3.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.2,
        "contrast": 1.15,
        "gamma": 0.65,
        "edge_enhancement": 0.2,
    },
    "diamond_dust": {
        "render_mode": "diamond",
        "color_mode": "palette",
        "color_palette": "ice",
        "artistic_style": "photorealistic",
        "width": 120,
        "dither": False,
        "character_set": "professional",
        "clahe_clip_limit": 3.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.2,
        "contrast": 1.15,
        "gamma": 0.6,
        "edge_enhancement": 0.2,
    },
    "barcode_rain": {
        "render_mode": "lines",
        "color_mode": "palette",
        "color_palette": "toxic",
        "artistic_style": "noir",
        "width": 140,
        "dither": False,
        "character_set": "professional",
        "clahe_clip_limit": 2.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.0,
        "contrast": 1.3,
        "gamma": 1.0,
        "edge_enhancement": 0.2,
    },
    "engraved_hatch": {
        "render_mode": "diagonal",
        "color_mode": "palette",
        "color_palette": "gold",
        "artistic_style": "photorealistic",
        "width": 130,
        "dither": False,
        "character_set": "professional",
        "clahe_clip_limit": 2.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.15,
        "contrast": 1.15,
        "gamma": 0.7,
        "edge_enhancement": 0.2,
    },
    "mixed_media": {
        "render_mode": "mixed",
        "color_mode": "true_color",
        "artistic_style": "photorealistic",
        "width": 130,
        "dither": False,
        "character_set": "professional",
        "clahe_clip_limit": 2.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.0,
        "contrast": 1.15,
        "gamma": 1.0,
        "edge_enhancement": 0.35,
    },
    "infrared_scan": {
        "render_mode": "halftone",
        "color_mode": "palette",
        "color_palette": "infrared",
        "artistic_style": "photorealistic",
        "width": 130,
        "dither": True,
        "character_set": "professional",
        "clahe_clip_limit": 3.0,
        "use_s_curve": False,
        "crop_to_face": False,
        "invert": False,
        "brightness": 0.18,
        "contrast": 1.3,
        "gamma": 0.65,
        "edge_enhancement": 0.2,
    },
}


@dataclass(frozen=True)
class RenderConfig:
    """Validated configuration for image/frame ASCII rendering."""

    width: int = 120
    character_set: str = "professional"
    custom_chars: str = ""
    render_mode: str = "ascii"
    artistic_style: str = "photorealistic"
    color_mode: str = "none"
    color_palette: str = "rainbow"
    clahe_clip_limit: float = 3.0
    bilateral_d: int = 9
    unsharp_strength: float = 1.5
    edge_enhancement: float = 0.15
    directional_threshold: float = 0.32
    use_s_curve: bool = True
    dither: bool = False
    crop_to_face: bool = False
    invert: bool = False
    brightness: float = 0.0
    contrast: float = 1.0
    gamma: float = 1.0
    aspect_ratio: Optional[float] = None
    auto_calibrate_font: bool = True
    font_path: Optional[str] = None
    smooth_palette: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.width, bool)
            or not isinstance(self.width, (int, np.integer))
            or self.width < 8
            or self.width > 600
        ):
            raise ValueError(f"width must be an integer between 8 and 600, got {self.width!r}")
        if not isinstance(self.custom_chars, str):
            raise ValueError(
                f"custom_chars must be a string, got {type(self.custom_chars).__name__}"
            )
        if self.render_mode not in RENDER_MODES:
            raise ValueError(f"Unknown render_mode '{self.render_mode}'. Valid: {RENDER_MODES}")
        if self.color_mode not in COLOR_MODES:
            raise ValueError(f"Unknown color_mode '{self.color_mode}'. Valid: {COLOR_MODES}")
        if self.artistic_style not in ARTISTIC_STYLES:
            raise ValueError(
                f"Unknown artistic_style '{self.artistic_style}'. Valid: {ARTISTIC_STYLES}"
            )
        if self.character_set not in CHARACTER_SETS:
            raise ValueError(f"Unknown character_set '{self.character_set}'")
        if self.color_palette not in COLOR_PALETTES:
            raise ValueError(f"Unknown color_palette '{self.color_palette}'")
        if (
            isinstance(self.bilateral_d, bool)
            or not isinstance(self.bilateral_d, (int, np.integer))
            or self.bilateral_d < 0
        ):
            raise ValueError(
                f"bilateral_d must be a non-negative integer, got {self.bilateral_d!r}"
            )
        for name, val in (
            ("clahe_clip_limit", self.clahe_clip_limit),
            ("unsharp_strength", self.unsharp_strength),
            ("edge_enhancement", self.edge_enhancement),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
        if (
            isinstance(self.directional_threshold, bool)
            or not isinstance(self.directional_threshold, (int, float, np.number))
            or not math.isfinite(float(self.directional_threshold))
            or not (0.0 <= float(self.directional_threshold) <= 1.0)
        ):
            raise ValueError(
                "directional_threshold must be a finite number in [0.0, 1.0], "
                f"got {self.directional_threshold!r}"
            )
        if (
            isinstance(self.brightness, bool)
            or not isinstance(self.brightness, (int, float, np.number))
            or not math.isfinite(float(self.brightness))
            or not (-1.0 <= float(self.brightness) <= 1.0)
        ):
            raise ValueError(
                f"brightness must be a finite number in [-1.0, 1.0], got {self.brightness!r}"
            )
        if (
            isinstance(self.contrast, bool)
            or not isinstance(self.contrast, (int, float, np.number))
            or not math.isfinite(float(self.contrast))
            or float(self.contrast) <= 0.0
        ):
            raise ValueError(f"contrast must be a finite number > 0, got {self.contrast!r}")
        if (
            isinstance(self.gamma, bool)
            or not isinstance(self.gamma, (int, float, np.number))
            or not math.isfinite(float(self.gamma))
            or float(self.gamma) <= 0.0
        ):
            raise ValueError(f"gamma must be a finite number > 0, got {self.gamma!r}")
        if self.aspect_ratio is not None and (
            isinstance(self.aspect_ratio, bool)
            or not isinstance(self.aspect_ratio, (int, float, np.number))
            or not math.isfinite(float(self.aspect_ratio))
            or not (0.2 <= float(self.aspect_ratio) <= 2.0)
        ):
            raise ValueError(
                f"aspect_ratio must be a finite number in [0.2, 2.0], got {self.aspect_ratio!r}"
            )

    def resolve_charset(self) -> str:
        """Return the active character string, handling custom charset cleanly."""
        if self.character_set == "custom":
            chars = self.custom_chars
            return chars if chars else CHARACTER_SETS["professional"]
        return CHARACTER_SETS[self.character_set]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RenderConfig":
        if not isinstance(data, Mapping):
            raise ValueError(f"Config data must be a mapping, got {type(data).__name__}")
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "custom_chars" in filtered and filtered["custom_chars"] is None:
            filtered["custom_chars"] = ""
        return cls(**filtered)

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "RenderConfig":
        if preset_name not in PRESETS:
            raise ValueError(f"Unknown preset '{preset_name}'. Valid: {tuple(PRESETS)}")
        merged = {**PRESETS[preset_name], **overrides}
        return cls(**merged)


@dataclass
class ASCIIRenderResult:
    """Canonical output of every renderer; all exporters serialize from this."""

    lines: Tuple[str, ...]
    fg_rgb: Optional[np.ndarray] = None  # (H, W, 3) uint8
    bg_rgb: Optional[np.ndarray] = None  # (H, W, 3) uint8
    mode: str = "ascii"
    aspect_ratio: float = 0.55
    elapsed_ms: float = 0.0
    face_box: Optional[Tuple[int, int, int, int]] = None

    @property
    def height(self) -> int:
        return len(self.lines)

    @property
    def width(self) -> int:
        return len(self.lines[0]) if self.lines else 0

    @property
    def text(self) -> str:
        return "\n".join(self.lines)
