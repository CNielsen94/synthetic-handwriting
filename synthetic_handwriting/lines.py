"""Line crops for training a line reader: each rendered line cut out with its text.

Two kinds per line: from the flat page (before the camera stage) and from the
final photo (perspective, shadow, blur), straightened from its quad. The
second kind is what a page stage will hand a reader.
"""
import math

from PIL import Image


def crop_flat(page, box, height=64):
    """Grey crop of a page box (x0, y0, x1, y1), scaled to a fixed height."""
    x0, y0, x1, y1 = box
    crop = page.convert("RGB").crop((x0, y0, x1, y1)).convert("L")
    width = max(1, round((x1 - x0) * height / max(1, y1 - y0)))
    return crop.resize((width, height), Image.Resampling.LANCZOS)


def crop_photo(photo, quad, height=64):
    """Grey crop of a quad (tl, tr, br, bl) in the photo, straightened to a fixed height."""
    tl, tr, br, bl = quad
    top, bottom = math.dist(tl, tr), math.dist(bl, br)
    left, right = math.dist(tl, bl), math.dist(tr, br)
    width = max(1, round((top + bottom) / 2 * height / max(1.0, (left + right) / 2)))
    # PIL's QUAD maps the output rectangle onto the source corners: tl, bl, br, tr
    return photo.convert("L").transform((width, height), Image.Transform.QUAD,
                                        (*tl, *bl, *br, *tr), Image.Resampling.BICUBIC)
