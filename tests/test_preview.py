import os
import random

import numpy as np
import pytest

from synthetic_handwriting import markup, preview, render

FONTS = os.path.join(os.path.dirname(__file__), "..", "fonts")
needs_fonts = pytest.mark.skipif(not os.path.exists(os.path.join(FONTS, "coverage.json")),
                                 reason="run: python -m synthetic_handwriting.fonts fetch")

TEXT = "Dear Grandma,\nI want a bike.\nLeo"


@needs_fonts
def test_flat_render_skips_the_camera():
    image, meta = render.render_letter(markup.parse(TEXT), FONTS, random.Random(1), camera=False)
    assert meta["camera"] is None
    assert image.mode == "RGB"
    assert image.size == (1700, 2200)
    assert all("photo_quad" not in line for line in meta["lines"])


@needs_fonts
def test_sheet_is_a_grid_of_profiles_by_seeds():
    sheet = preview.sheet(TEXT, FONTS, [None, "random"], ["preview:0", "preview:1", "preview:2"], tile_width=200)
    tile_height = sheet.height // 2
    assert sheet.width == 3 * 200
    assert sheet.height == 2 * tile_height
    assert tile_height > 200


@needs_fonts
def test_same_command_same_sheet():
    args = (TEXT, FONTS, [None], ["preview:0", "preview:1"])
    a = preview.sheet(*args, tile_width=200)
    b = preview.sheet(*args, tile_width=200)
    assert np.array_equal(np.array(a), np.array(b))
