"""The catalogue of everything a writer, pen, page and photo can vary, and how a
run turns specs of it into one set of values.

A spec is {"fixed": v}, {"range": [lo, hi]} or {"options": [...], "weights": [...]},
optionally with "variation". Every setting draws from its own stream, so fixing
one setting never changes another's value for the same seed.
"""
import difflib
import hashlib
import random
from dataclasses import dataclass
from typing import Callable

from .scene import SURFACES
from .wear import EDGE_FEATURES, WRINKLE_LEVELS
from .writing import PEN_KINDS

# Paper tints as drawn in render.make_paper; listed here once so profiles can offer them.
PAPER_TINTS = [(246, 241, 228), (250, 249, 244), (240, 236, 222), (236, 240, 246)]

COLOUR_SETTINGS = ("pen.colour", "page.paper.tint")


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class Setting:
    name: str
    kind: str  # "range" | "options"
    default: object  # dict, or a callable taking the values resolved so far
    hard: tuple = None
    allowed: tuple = None
    integer: bool = False
    doc: str = ""


def _fixed(value):
    return {"fixed": value}


def _range(lo, hi):
    return {"range": [lo, hi]}


def _options(pairs):
    return {"options": [p[0] for p in pairs], "weights": [p[1] for p in pairs]}


def _equal(*values):
    return {"options": list(values), "weights": [1] * len(values)}


def _chance(p):
    return {"options": [True, False], "weights": [p, 1 - p]}


def _from_table(table):
    return {"options": list(table), "weights": list(table.values())}


def _pen_colours(values):
    return _equal(*[list(c) for c in PEN_KINDS[values["pen.kind"]]["colours"]])


def _child_range(lo_slope, hi_base, hi_slope, lo_base=0.0, cap=1.0):
    def derive(values):
        c = values["pen_hand.child_like"]
        return _range(lo_base + lo_slope * c, min(cap, hi_base + hi_slope * c))
    return derive


def _s(name, kind, default, hard=None, allowed=None, integer=False, doc=""):
    return name, Setting(name, kind, default, hard, allowed, integer, doc)


_BOOL = (True, False)
_UNIT = (0, 1)

CATALOGUE = dict([
    _s("font.name", "options", _fixed("auto"),
       doc="Which font file writes the glyph hand; auto picks one that covers the script."),
    _s("hand.hand", "options", _options([("pen", 7), ("glyph", 3)]), allowed=("pen", "glyph"),
       doc="Whether the writing is drawn stroke by stroke with a pen model or set from font glyphs."),
    _s("hand.mess", "range", _range(0.2, 1.0), hard=_UNIT,
       doc="How untidy the hand is; higher values give shakier, less regular letters."),
    _s("hand.slant", "range", _range(-4, 4), hard=(-25, 25),
       doc="The lean of the letters in degrees; positive values lean right."),
    _s("hand.sx", "range", _range(0.85, 1.2), hard=(0.5, 1.8),
       doc="Horizontal stretch of the letters; higher values make them wider."),
    _s("hand.sy", "range", _range(0.9, 1.1), hard=(0.6, 1.5),
       doc="Vertical stretch of the letters; higher values make them taller."),
    _s("hand.weight", "range", _range(-0.8, 1.5), hard=(-2, 3),
       doc="Stroke thickness added to the hand; higher values write heavier."),
    _s("hand.spacing", "range", _range(0.92, 1.12), hard=(0.7, 1.5),
       doc="Spacing between letters; higher values spread them apart."),
    _s("hand.mirror_p", "options", _options([(0, 3), (0.04, 1), (0.1, 1)]), hard=(0, 0.5),
       doc="Chance that a letter such as a child's b, d or s is written mirrored."),
    _s("hand.retrace_p", "range", _range(0, 0.06), hard=(0, 0.5),
       doc="Chance that a stroke is drawn over a second time; higher values retrace more often."),
    _s("hand.blob_p", "range", _range(0, 0.04), hard=(0, 0.3),
       doc="Chance of an ink blob at the start of a stroke; higher values blot more often."),
    _s("pen_hand.child_like", "range", _range(0, 1), hard=_UNIT,
       doc="How much the pen hand looks like a child's; it sets the defaults for wobble, tremor, nib and rounding."),
    _s("pen_hand.wobble", "range", _child_range(0.3, 0.6, 0.3), hard=_UNIT,
       doc="Slow drift of the line away from the intended path; higher values wander more."),
    _s("pen_hand.tremor", "range", _child_range(0.4, 0.5, 0.4), hard=_UNIT,
       doc="Fast small shaking along the stroke; higher values give a shakier line."),
    _s("pen_hand.overshoot", "range", _range(0, 1), hard=_UNIT,
       doc="How far strokes run past their endpoints; higher values overshoot more."),
    _s("pen_hand.nib", "range", _child_range(0, 10, 2, lo_base=3, cap=30), hard=(1, 30),
       doc="Width of the pen line in pixels; higher values write thicker."),
    _s("pen_hand.speed_width", "range", _range(0, 1), hard=_UNIT,
       doc="How much fast strokes thin the line; higher values vary the width more with speed."),
    _s("pen_hand.pressure", "range", _range(0.6, 1.2), hard=(0.2, 2),
       doc="Overall pen pressure; higher values press harder and darken the line."),
    _s("pen_hand.rounding", "range", _child_range(0.4, 0.6, 0.4), hard=_UNIT,
       doc="How much corners are rounded off; higher values give rounder letters."),
    _s("pen_hand.attack", "range", _range(0, 1), hard=_UNIT,
       doc="How sharply a stroke starts; higher values begin with a heavier press."),
    _s("pen_hand.release", "range", _range(0, 1), hard=_UNIT,
       doc="How a stroke tapers at its end; higher values lift off more gradually."),
    _s("letterforms.mix", "options", _options([(0, 3), (0.15, 1), (0.3, 1), (0.45, 1)]), hard=_UNIT,
       doc="Share of letters taken from other handwriting fonts; higher values mix more styles."),
    _s("letterforms.slip", "options", _equal(0, 0.02, 0.05), hard=(0, 0.5),
       doc="Chance that a letter is written as a similar-looking wrong one."),
    _s("letterforms.cross_7", "options", _chance(0.3), allowed=_BOOL,
       doc="Whether the 7 gets a crossbar."),
    _s("letterforms.cross_z", "options", _chance(0.12), allowed=_BOOL,
       doc="Whether the lowercase z gets a crossbar."),
    _s("letterforms.cross_Z", "options", _chance(0.15), allowed=_BOOL,
       doc="Whether the capital Z gets a crossbar."),
    _s("letterforms.cross_0", "options", _chance(0.1), allowed=_BOOL,
       doc="Whether the zero gets a slash."),
    _s("letterforms.big_lower_p", "options", _options([(0, 4), (0.03, 1), (0.08, 1)]), hard=(0, 0.5),
       doc="Chance that a lowercase letter is written capital-sized."),
    _s("spacing.gap_mean", "range", _range(1.0, 2.0), hard=(0.3, 4),
       doc="Average gap between words; higher values space words further apart."),
    _s("spacing.gap_sd", "range", _range(0.08, 0.4), hard=_UNIT,
       doc="How much word gaps vary; higher values make them more uneven."),
    _s("spacing.size", "range", _range(0.6, 0.85), hard=(0.4, 1.0),
       doc="Height of the writing as a share of the line gap; higher values write bigger letters."),
    _s("spacing.size_drift", "options", _equal(0, 0.03, 0.06, 0.09), hard=(0, 0.2),
       doc="Random change in letter size from word to word; higher values make sizes jump more."),
    _s("spacing.size_trend", "range", _range(-0.12, 0.12), hard=(-0.3, 0.3),
       doc="Steady change in letter size along a line; positive values grow, negative values shrink."),
    _s("spacing.cap_scale", "range", _range(0.85, 1.2), hard=(0.6, 1.6),
       doc="Size of capital letters relative to lowercase; higher values write larger capitals."),
    _s("spacing.bounce", "range", _range(0.5, 1.6), hard=(0, 4),
       doc="Vertical jitter of letters off the baseline; higher values bounce more."),
    _s("spacing.squeeze", "options", _options([(0, 2), (0.06, 1), (0.12, 1)]), hard=(0, 0.3),
       doc="How much a line is compressed toward its end as the writer runs out of room."),
    _s("habits.fix_p", "options", _options([(0, 2), (0.01, 1), (0.025, 1), (0.05, 1)]), hard=(0, 0.5),
       doc="Chance that a word is crossed out and rewritten; higher values correct more often."),
    _s("habits.cross_style", "options", _equal("strike", "double", "loops", "fill"),
       allowed=("strike", "double", "loops", "fill"),
       doc="How a crossed-out word is struck through."),
    _s("habits.underline_p", "options", _options([(0, 3), (0.015, 1), (0.04, 1)]), hard=(0, 0.5),
       doc="Chance that a word is underlined; higher values underline more."),
    _s("habits.doodles", "options", _options([(0, 50), (1, 22), (2, 14), (3, 9), (5, 5)]), hard=(0, 12),
       integer=True, doc="Number of margin doodles on the page."),
    _s("habits.signoff_p", "options", _options([(0, 2), (0.3, 1)]), hard=_UNIT,
       doc="Chance that the page ends with a sign-off flourish."),
    _s("pen.kind", "options", _from_table({k: v["share"] for k, v in PEN_KINDS.items()}),
       allowed=tuple(PEN_KINDS),
       doc="The kind of pen or pencil, which sets line width, opacity, grain and the colours on offer."),
    _s("pen.colour", "options", _pen_colours,
       doc="The ink colour as an RGB triple; by default one of the colours that suit the pen kind."),
    _s("pen.dry_rate", "options", _options([(0, 1), (0.5, 1), (1, 2), (2, 1), (4, 1)]), hard=(0, 10),
       doc="How often the ink skips as if running dry; higher values skip more."),
    _s("pen.dry_floor", "options", _options([(0.7, 5), (0.5, 3), (0.3, 1)]), hard=(0.1, 1),
       doc="How faint the line gets when the ink runs dry; lower values fade further."),
    _s("page.paper.kind", "options", _options([("lined", 5), ("squared", 3), ("plain", 2)]),
       allowed=("lined", "squared", "plain"),
       doc="The ruling of the sheet."),
    _s("page.paper.tint", "options", _equal(*[list(t) for t in PAPER_TINTS]),
       doc="The colour of the paper as an RGB triple."),
    _s("page.paper.line_gap", "range", _range(84, 100), hard=(50, 160), integer=True,
       doc="Distance between ruled lines in pixels; higher values leave more room per line."),
    _s("page.stains.count", "options", _options([(0, 3), (1, 3), (2, 1)]), hard=(0, 6), integer=True,
       doc="Number of stains on the page."),
    _s("page.stains.strength", "range", _fixed(1.0), hard=(0, 2),
       doc="How dark the stains are; higher values stain more heavily."),
    _s("page.edges.torn_edge_p", "range", _fixed(EDGE_FEATURES["torn_edge"]), hard=_UNIT,
       doc="Chance that the left edge is torn from a spiral notebook."),
    _s("page.edges.holes_p", "range", _fixed(EDGE_FEATURES["holes"]), hard=_UNIT,
       doc="Chance that the sheet has punched binder holes."),
    _s("page.edges.corner_p", "range", _fixed(EDGE_FEATURES["corner"]), hard=_UNIT,
       doc="Chance that a corner is cut or worn off."),
    _s("page.edges.dog_ear_p", "range", _fixed(EDGE_FEATURES["dog_ear"]), hard=_UNIT,
       doc="Chance that a corner is folded over."),
    _s("page.edges.tear_p", "range", _fixed(EDGE_FEATURES["tear"]), hard=_UNIT,
       doc="Chance that the sheet has a tear in its edge."),
    _s("page.texture.aged_p", "range", _fixed(0.6), hard=_UNIT,
       doc="Chance that the paper is aged and yellowed at all."),
    _s("page.texture.age", "range", _range(0.03, 1.0), hard=_UNIT,
       doc="How aged the paper is when it is aged; higher values yellow and stain it more."),
    _s("page.wrinkles.level", "options", _from_table(WRINKLE_LEVELS), allowed=tuple(WRINKLE_LEVELS),
       doc="How crumpled the sheet is."),
    _s("page.folds.horizontal_p", "range", _fixed(0.75), hard=_UNIT,
       doc="Chance of a horizontal fold line across the sheet."),
    _s("page.folds.vertical_p", "range", _fixed(0.3), hard=_UNIT,
       doc="Chance of a vertical fold line across the sheet."),
    _s("page.bleed.p", "range", lambda values: _fixed(1.0) if values["pen.kind"] == "felt" else _fixed(0.5),
       hard=_UNIT, doc="Chance that ink shows through from the back of the sheet; always, by default, for felt tips."),
    _s("page.bleed.amount", "range", lambda values: _range(0.6, 1.0) if values["pen.kind"] == "felt" else _range(0.2, 1.0),
       hard=(0, 1.5), doc="How strongly the back of the sheet shows through; higher values show more (felt tips soak "
                          "into the paper more than a ballpoint does)."),
    _s("photo.surface", "options", _from_table(SURFACES), allowed=tuple(SURFACES),
       doc="The surface the sheet is photographed on."),
    _s("photo.clutter", "options", _fixed(False), allowed=_BOOL,
       doc="Whether loose objects such as pens and crumbs lie around the sheet."),
    _s("photo.scale", "range", _range(0.74, 0.88), hard=(0.4, 0.98),
       doc="How much of the photo the sheet fills; higher values bring the camera closer."),
    _s("photo.rotation", "range", _range(-6, 6), hard=(-30, 30),
       doc="Tilt of the sheet in degrees within the photo."),
    _s("photo.keystone", "range", _range(0, 0.1), hard=(0, 0.3),
       doc="Perspective distortion from the camera not being square on; higher values skew more."),
    _s("photo.phone_shadow_p", "range", _fixed(0.35), hard=_UNIT,
       doc="Chance that the phone casts a shadow across the sheet."),
    _s("photo.white_balance", "options", _equal("warm", "cool", "neutral"),
       allowed=("warm", "cool", "neutral"),
       doc="The colour cast of the photo."),
    _s("photo.blur", "range", _range(0.4, 1.1), hard=(0, 3),
       doc="Softness of the photo in pixels; higher values blur more."),
    _s("photo.noise", "range", _range(2, 6), hard=(0, 15),
       doc="Sensor noise in the photo; higher values are grainier."),
    _s("photo.jpeg_quality", "range", _range(55, 85), hard=(20, 100), integer=True,
       doc="JPEG quality of the photo; lower values show more compression artefacts."),
])


# ---------------------------------------------------------------- parsing

def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _plain(v):
    """Tuples to lists, numpy scalars to Python, recursively."""
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        return v.item()
    return v


def _check_value(setting, value):
    """Raise unless the value is a legal single value of this setting."""
    name = setting.name
    if name in COLOUR_SETTINGS:
        ok = (isinstance(value, (list, tuple)) and len(value) == 3
              and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in value))
        if not ok:
            raise SettingsError(f"{name}: expected an RGB list of 3 integers from 0 to 255, got {value!r}")
    elif setting.allowed is not None:
        if not any(type(value) is type(a) and value == a for a in setting.allowed):
            raise SettingsError(f"{name}: {value!r} is not allowed; choose from {list(setting.allowed)}")
    elif setting.hard is not None:
        lo, hi = setting.hard
        if not _is_number(value) or not lo <= value <= hi:
            raise SettingsError(f"{name}: {value!r} is outside the allowed range {lo} to {hi}")
    elif not isinstance(value, str):
        raise SettingsError(f"{name}: expected text, got {value!r}")


def _lookup(name):
    if name not in CATALOGUE:
        close = difflib.get_close_matches(name, list(CATALOGUE), n=1)
        hint = f"; did you mean {close[0]}?" if close else ""
        raise SettingsError(f"unknown setting {name!r}{hint}")
    return CATALOGUE[name]


def parse_spec(name, value):
    """Normalise a JSON value for one setting to a validated spec dict."""
    setting = _lookup(name)
    if isinstance(value, dict):
        keys = set(value) - {"variation"}
        shapes = [k for k in ("fixed", "range", "options") if k in keys]
        extra = keys - {"fixed", "range", "options", "weights"}
        if len(shapes) != 1 or extra or ("weights" in keys and shapes != ["options"]):
            raise SettingsError(f"{name}: a spec needs exactly one of fixed, range or options "
                                f"(with optional weights and variation), got keys {sorted(value)}")
        spec = {shapes[0]: _plain(value[shapes[0]])}
        if "weights" in value:
            spec["weights"] = list(value["weights"])
        if "variation" in value:
            variation = value["variation"]
            if not _is_number(variation) or variation < 0:
                raise SettingsError(f"{name}: variation must be a number of at least 0, got {variation!r}")
            spec["variation"] = variation
    else:
        spec = {"fixed": _plain(value)}
    if "fixed" in spec:
        _check_value(setting, spec["fixed"])
    elif "range" in spec:
        if setting.kind != "range":
            raise SettingsError(f"{name} takes options or a fixed value, not a range")
        bounds = spec["range"]
        if not isinstance(bounds, list) or len(bounds) != 2 or not all(_is_number(b) for b in bounds):
            raise SettingsError(f"{name}: range must be [lo, hi] with two numbers, got {bounds!r}")
        if bounds[0] > bounds[1]:
            raise SettingsError(f"{name}: range lo {bounds[0]} is above hi {bounds[1]}")
        for b in bounds:
            _check_value(setting, b)
    else:
        if setting.kind != "options":
            raise SettingsError(f"{name} takes a range or a fixed value, not options")
        options = spec["options"]
        if not isinstance(options, list) or not options:
            raise SettingsError(f"{name}: options must be a non-empty list")
        for option in options:
            _check_value(setting, option)
        weights = spec.setdefault("weights", [1] * len(options))
        if (len(weights) != len(options) or not all(_is_number(w) and w >= 0 for w in weights)
                or sum(weights) <= 0):
            raise SettingsError(f"{name}: weights must be one non-negative number per option, not all zero")
    return spec


# ---------------------------------------------------------------- resolution

def stream(seed, *names):
    """A random generator private to one seed and one named purpose."""
    key = repr(seed) + "|" + "|".join(names)
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))


def centre(spec):
    """The value at variation 0: the fixed value, the middle of a range, the likeliest option."""
    if "fixed" in spec:
        return spec["fixed"]
    if "range" in spec:
        lo, hi = spec["range"]
        return (lo + hi) / 2
    weights = spec["weights"]
    return spec["options"][weights.index(max(weights))]


def _draw(setting, spec, variation, rng):
    variation = spec.get("variation", variation)
    if "fixed" in spec:
        return spec["fixed"]
    if "range" in spec:
        lo, hi = spec["range"]
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * variation
        value = rng.uniform(mid - half, mid + half)
        if setting.hard is not None:
            value = min(max(value, setting.hard[0]), setting.hard[1])
        return value
    if variation == 0:
        return centre(spec)
    top = max(spec["weights"])
    weights = [(w / top) ** (1 / variation) for w in spec["weights"]]
    return rng.choices(spec["options"], weights=weights)[0]


def resolve(specs, variation, seed):
    """Every catalogue setting's value for this seed, as plain JSON-safe data."""
    values = {}
    for name, setting in CATALOGUE.items():
        spec = specs.get(name)
        if spec is None:
            spec = setting.default(values) if callable(setting.default) else setting.default
        value = _draw(setting, spec, variation, stream(seed, "setting", name))
        if setting.integer:
            value = int(round(value))
        values[name] = _plain(value)
    return values
