"""Contact sheets for tuning writer profiles by eye: profiles as rows, seeds as columns.

    python -m synthetic_handwriting.preview --profile neat --profile scrawl --seeds 6 [--set k=v] [--photo] [--out preview.jpg]

Every row uses the same seeds ("preview:0", "preview:1", ...), so rows compare like for like,
and the same command gives the same sheet. Pages are flat by default (fast); --photo adds the camera.
"""
import argparse
import random
import sys

from PIL import Image, ImageDraw, ImageFont

from .markup import parse
from .profiles import load_profiles, parse_settings, profile_specs
from .render import render_letter
from .settings import SettingsError, parse_spec

LABEL_HEIGHT = 18

DEFAULT_TEXT = (
    "Dear Grandma,\n"
    "Thank you so much for the lovely jumper you sent me for my birthday. It fits perfectly and "
    "I have worn it every day since it arrived.\n"
    "School is going well. We have a new teacher this term and I am learning to play the recorder. "
    "I hope to see you at Christmas.\n"
    "Love from Leo"
)


def sheet(text, font_dir, profiles, seeds, settings=None, variation=None, camera=False, profiles_dict=None,
          tile_width=600):
    """profiles: names (None or "random" draws everything at random); seeds: anything random.Random takes."""
    letter = parse(text)
    profiles_dict = load_profiles() if profiles_dict is None else profiles_dict
    font = ImageFont.load_default()
    tiles = []
    for name in profiles:
        row = []
        for seed in seeds:
            image, _ = render_letter(letter, font_dir, random.Random(seed), profile=None if name == "random" else name,
                                     settings=settings, variation=variation, profiles=profiles_dict, camera=camera)
            image = image.convert("RGB")
            height = round(image.height * tile_width / image.width)
            image = image.resize((tile_width, height), Image.LANCZOS)
            tile = Image.new("RGB", (tile_width, height + LABEL_HEIGHT), (255, 255, 255))
            tile.paste(image, (0, LABEL_HEIGHT))
            ImageDraw.Draw(tile).text((4, 3), f"{name or 'random'} · {seed}", fill=(0, 0, 0), font=font)
            row.append(tile)
        tiles.append(row)
    tile_height = max(t.height for row in tiles for t in row)
    out = Image.new("RGB", (tile_width * len(seeds), tile_height * len(profiles)), (255, 255, 255))
    for r, row in enumerate(tiles):
        for c, tile in enumerate(row):
            out.paste(tile, (c * tile_width, r * tile_height))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", action="append", default=[], help="a row of the sheet (repeatable; default: random)")
    ap.add_argument("--seeds", type=int, default=6, help="number of columns")
    ap.add_argument("--seed", action="append", default=[], help="use these seeds instead of --seeds (repeatable)")
    ap.add_argument("--text", help="the letter, in markup")
    ap.add_argument("--text-file", help="read the letter from this file")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="fix a setting for every tile (repeatable)")
    ap.add_argument("--variation", type=float, help="how far each page strays from its profile")
    ap.add_argument("--photo", action="store_true", help="full photos instead of flat pages")
    ap.add_argument("--profiles-dir", action="append", default=[], help="extra folder of profile files (repeatable)")
    ap.add_argument("--out", default="preview.jpg")
    ap.add_argument("--font-dir", default="fonts")
    ap.add_argument("--tile-width", type=int, default=600)
    a = ap.parse_args(argv)
    try:
        profiles_dict = load_profiles(a.profiles_dir)
        names = a.profile or ["random"]
        for name in names:
            if name != "random":
                profile_specs(name, profiles_dict)
        settings = parse_settings(a.set)
        for key, value in settings.items():
            parse_spec(key, value)
        if a.text_file:
            with open(a.text_file, encoding="utf-8") as fh:
                text = fh.read()
        else:
            text = a.text if a.text is not None else DEFAULT_TEXT
        seeds = [str(s) for s in a.seed] or [f"preview:{n}" for n in range(a.seeds)]
        image = sheet(text, a.font_dir, names, seeds, settings, a.variation, a.photo, profiles_dict, a.tile_width)
    except SettingsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    image.save(a.out, quality=90)
    print(f"{a.out}: {len(names)} profile(s) x {len(seeds)} seed(s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
