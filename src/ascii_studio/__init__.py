"""ASCII Studio: Structure-aware ASCII, Half-Block, Braille, and Video/GIF renderer."""

from .calibration import calibrate_characters, measure_font_metrics
from .config import (
    ARTISTIC_STYLES,
    CHARACTER_SETS,
    COLOR_MODES,
    COLOR_PALETTES,
    PRESETS,
    RENDER_MODES,
    ASCIIRenderResult,
    RenderConfig,
)
from .exporters import (
    export_ansi,
    export_html,
    export_image,
    export_static_bytes,
    export_svg,
    export_text,
    render_html_fragment,
    render_to_pil_image,
)
from .media import (
    export_ascii_gif,
    export_ascii_html_animation,
    export_ascii_video,
    is_animated_media,
    load_media_frames,
    play_ascii_in_terminal,
    render_media_frames,
)
from .pipeline import SAMPLE_IMAGE_NAMES, make_sample_image
from .renderers import render_image

__all__ = [
    "ARTISTIC_STYLES",
    "ASCIIRenderResult",
    "CHARACTER_SETS",
    "COLOR_MODES",
    "COLOR_PALETTES",
    "PRESETS",
    "RENDER_MODES",
    "RenderConfig",
    "SAMPLE_IMAGE_NAMES",
    "calibrate_characters",
    "export_ansi",
    "export_ascii_gif",
    "export_ascii_html_animation",
    "export_ascii_video",
    "export_html",
    "export_image",
    "export_static_bytes",
    "export_svg",
    "export_text",
    "is_animated_media",
    "load_media_frames",
    "make_sample_image",
    "measure_font_metrics",
    "play_ascii_in_terminal",
    "render_html_fragment",
    "render_image",
    "render_media_frames",
    "render_to_pil_image",
]
