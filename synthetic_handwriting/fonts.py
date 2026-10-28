"""Handwriting fonts: download, script coverage, and choosing one for a text.

    python -m synthetic_handwriting.fonts fetch [--dir fonts]
"""
import argparse
import json
import os
import unicodedata
import urllib.request
from functools import lru_cache

from fontTools.ttLib import TTFont

# (path in github.com/google/fonts, local file name, scripts it is made for, handwriting?)
# All OFL or Apache licensed. Fonts with handwriting=False are fallbacks for
# scripts that have no handwriting font on Google Fonts; they are used only
# when no handwriting font covers the text.
FONT_SOURCES = [
    ("ofl/gochihand/GochiHand-Regular.ttf", "GochiHand-Regular.ttf", ["latin"], True),
    ("ofl/indieflower/IndieFlower-Regular.ttf", "IndieFlower-Regular.ttf", ["latin"], True),
    ("ofl/patrickhand/PatrickHand-Regular.ttf", "PatrickHand-Regular.ttf", ["latin"], True),
    ("apache/schoolbell/Schoolbell-Regular.ttf", "Schoolbell-Regular.ttf", ["latin"], True),
    ("ofl/shadowsintolight/ShadowsIntoLight.ttf", "ShadowsIntoLight.ttf", ["latin"], True),
    ("ofl/reeniebeanie/ReenieBeanie.ttf", "ReenieBeanie.ttf", ["latin"], True),
    ("ofl/coveredbyyourgrace/CoveredByYourGrace.ttf", "CoveredByYourGrace.ttf", ["latin"], True),
    ("ofl/thegirlnextdoor/TheGirlNextDoor.ttf", "TheGirlNextDoor.ttf", ["latin"], True),
    ("ofl/kalam/Kalam-Regular.ttf", "Kalam-Regular.ttf", ["latin", "devanagari"], True),
    ("ofl/gloriahallelujah/GloriaHallelujah.ttf", "GloriaHallelujah.ttf", ["latin"], True),
    ("ofl/architectsdaughter/ArchitectsDaughter-Regular.ttf", "ArchitectsDaughter-Regular.ttf", ["latin"], True),
    ("ofl/shortstack/ShortStack-Regular.ttf", "ShortStack-Regular.ttf", ["latin"], True),
    ("ofl/waitingforthesunrise/WaitingfortheSunrise.ttf", "WaitingfortheSunrise.ttf", ["latin"], True),
    ("ofl/caveat/Caveat%5Bwght%5D.ttf", "Caveat.ttf", ["latin", "cyrillic"], True),
    ("ofl/neucha/Neucha.ttf", "Neucha.ttf", ["latin", "cyrillic"], True),
    ("ofl/mynerve/Mynerve-Regular.ttf", "Mynerve-Regular.ttf", ["latin", "greek"], True),
    ("ofl/playpensans/PlaypenSans%5Bwght%5D.ttf", "PlaypenSans.ttf", ["latin", "greek"], True),
    ("ofl/gaegu/Gaegu-Regular.ttf", "Gaegu-Regular.ttf", ["latin", "hangul"], True),
    ("ofl/nanumpenscript/NanumPenScript-Regular.ttf", "NanumPenScript-Regular.ttf", ["latin", "hangul"], True),
    ("ofl/mashanzheng/MaShanZheng-Regular.ttf", "MaShanZheng-Regular.ttf", ["han"], True),
    ("ofl/zhimangxing/ZhiMangXing-Regular.ttf", "ZhiMangXing-Regular.ttf", ["han"], True),
    ("ofl/longcang/LongCang-Regular.ttf", "LongCang-Regular.ttf", ["han"], True),
    ("ofl/yomogi/Yomogi-Regular.ttf", "Yomogi-Regular.ttf", ["latin", "japanese"], True),
    ("ofl/kleeone/KleeOne-Regular.ttf", "KleeOne-Regular.ttf", ["latin", "japanese"], True),
    ("ofl/arefruqaa/ArefRuqaa-Regular.ttf", "ArefRuqaa-Regular.ttf", ["arabic"], True),
    ("ofl/marhey/Marhey%5Bwght%5D.ttf", "Marhey.ttf", ["arabic"], True),
    ("ofl/playpensansarabic/PlaypenSansArabic%5Bwght%5D.ttf", "PlaypenSansArabic.ttf", ["arabic"], True),
    ("ofl/amaticsc/AmaticSC-Regular.ttf", "AmaticSC-Regular.ttf", ["hebrew"], True),
    ("ofl/solitreo/Solitreo-Regular.ttf", "Solitreo-Regular.ttf", ["hebrew"], True),
    ("ofl/playpensanshebrew/PlaypenSansHebrew%5Bwght%5D.ttf", "PlaypenSansHebrew.ttf", ["hebrew"], True),
    ("ofl/amita/Amita-Regular.ttf", "Amita-Regular.ttf", ["devanagari"], True),
    ("ofl/playpensansdeva/PlaypenSansDeva%5Bwght%5D.ttf", "PlaypenSansDeva.ttf", ["devanagari"], True),
    ("ofl/atma/Atma-Regular.ttf", "Atma-Regular.ttf", ["bengali"], True),
    ("ofl/kavivanar/Kavivanar-Regular.ttf", "Kavivanar-Regular.ttf", ["tamil"], True),
    ("ofl/farsan/Farsan-Regular.ttf", "Farsan-Regular.ttf", ["gujarati"], True),
    ("ofl/gidugu/Gidugu-Regular.ttf", "Gidugu-Regular.ttf", ["telugu"], True),
    ("ofl/gurajada/Gurajada-Regular.ttf", "Gurajada-Regular.ttf", ["telugu"], True),
    ("ofl/mallanna/Mallanna-Regular.ttf", "Mallanna-Regular.ttf", ["telugu"], True),
    ("ofl/itim/Itim-Regular.ttf", "Itim-Regular.ttf", ["thai"], True),
    ("ofl/mali/Mali-Regular.ttf", "Mali-Regular.ttf", ["thai"], True),
    ("ofl/sriracha/Sriracha-Regular.ttf", "Sriracha-Regular.ttf", ["thai"], True),
    ("ofl/playpensansthai/PlaypenSansThai%5Bwght%5D.ttf", "PlaypenSansThai.ttf", ["thai"], True),
    ("ofl/akayakanadaka/AkayaKanadaka-Regular.ttf", "AkayaKanadaka-Regular.ttf", ["kannada"], False),
    ("ofl/baloopaaji2/BalooPaaji2%5Bwght%5D.ttf", "BalooPaaji2.ttf", ["gurmukhi"], False),
    ("ofl/manjari/Manjari-Regular.ttf", "Manjari-Regular.ttf", ["malayalam"], False),
    ("ofl/notosansgeorgian/NotoSansGeorgian%5Bwdth,wght%5D.ttf", "NotoSansGeorgian.ttf", ["georgian"], False),
    ("ofl/notosansarmenian/NotoSansArmenian%5Bwdth,wght%5D.ttf", "NotoSansArmenian.ttf", ["armenian"], False),
    ("ofl/notosansethiopic/NotoSansEthiopic%5Bwdth,wght%5D.ttf", "NotoSansEthiopic.ttf", ["ethiopic"], False),
]
RAW = "https://github.com/google/fonts/raw/main/"
COVERAGE_FILE = "coverage.json"

# Unicode blocks per script (first match wins)
SCRIPT_RANGES = [
    ("hangul", [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)]),
    ("kana", [(0x3040, 0x30FF)]),
    ("han", [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)]),
    ("cyrillic", [(0x0400, 0x04FF)]),
    ("greek", [(0x0370, 0x03FF), (0x1F00, 0x1FFF)]),
    ("hebrew", [(0x0590, 0x05FF), (0xFB1D, 0xFB4F)]),
    ("arabic", [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    ("devanagari", [(0x0900, 0x097F)]),
    ("bengali", [(0x0980, 0x09FF)]),
    ("gurmukhi", [(0x0A00, 0x0A7F)]),
    ("gujarati", [(0x0A80, 0x0AFF)]),
    ("tamil", [(0x0B80, 0x0BFF)]),
    ("telugu", [(0x0C00, 0x0C7F)]),
    ("kannada", [(0x0C80, 0x0CFF)]),
    ("malayalam", [(0x0D00, 0x0D7F)]),
    ("thai", [(0x0E00, 0x0E7F)]),
    ("georgian", [(0x10A0, 0x10FF)]),
    ("armenian", [(0x0530, 0x058F)]),
    ("ethiopic", [(0x1200, 0x137F)]),
]
RTL = {"hebrew", "arabic"}
# scripts drawn a whole word at a time, because letters join or reshape
WORD_LEVEL = RTL | {"devanagari", "bengali", "gurmukhi", "gujarati", "tamil", "telugu",
                    "kannada", "malayalam", "thai"}

# text used to measure a font's writing height, and a character with no
# ascender or descender (sets mid-height), per script
SIZE_PROBES = {
    "latin": "Hdxgy", "cyrillic": "Дфуб", "greek": "Δφγβ", "han": "永国家",
    "japanese": "永あの", "hangul": "한글을", "arabic": "مرحبا", "hebrew": "לקש",
    "devanagari": "कृषि", "bengali": "কৃষি", "gurmukhi": "ਕੁਝ", "gujarati": "કૃષિ",
    "tamil": "கூடு", "telugu": "కృష్ణ", "kannada": "ಕೃಷ್ಣ", "malayalam": "കൃഷ്ണ",
    "thai": "ปู่ทิ้ง", "georgian": "ბფქ", "armenian": "Աբգփ", "ethiopic": "ሰላም",
}
MID_CHAR = {
    "latin": "x", "cyrillic": "н", "greek": "ο", "han": "中", "japanese": "の", "hangul": "한",
    "arabic": "م", "hebrew": "מ", "devanagari": "क", "bengali": "ক", "gurmukhi": "ਕ",
    "gujarati": "ક", "tamil": "க", "telugu": "క", "kannada": "ಕ", "malayalam": "ക",
    "thai": "ก", "georgian": "ა", "armenian": "ա", "ethiopic": "ሀ",
}


MAX_FALLBACK_CHARS = 3     # distinct characters a letter's font may lack and borrow elsewhere


class UnsupportedText(ValueError):
    pass


def char_script(ch):
    cp = ord(ch)
    for name, ranges in SCRIPT_RANGES:
        if any(lo <= cp <= hi for lo, hi in ranges):
            return name
    if ch.isalpha():
        return "latin"
    return None


def dominant_script(text):
    counts = {}
    for ch in text:
        s = char_script(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return "latin"
    if counts.get("kana"):
        return "japanese"
    return max(counts, key=lambda s: counts[s])


def _ranges(codepoints):
    out = []
    for cp in sorted(codepoints):
        if out and cp == out[-1][1] + 1:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def build_coverage(font_dir):
    coverage = {}
    for _, name, scripts, handwriting in FONT_SOURCES:
        path = os.path.join(font_dir, name)
        if not os.path.exists(path):
            continue
        cmap = TTFont(path, lazy=True).getBestCmap()
        coverage[name] = {"scripts": scripts, "handwriting": handwriting, "ranges": _ranges(cmap)}
    with open(os.path.join(font_dir, COVERAGE_FILE), "w") as fh:
        json.dump(coverage, fh)
    return coverage


def fetch(font_dir):
    os.makedirs(font_dir, exist_ok=True)
    for src, name, _, _ in FONT_SOURCES:
        path = os.path.join(font_dir, name)
        if os.path.exists(path):
            continue
        try:
            with urllib.request.urlopen(RAW + src, timeout=60) as r:
                data = r.read()
        except Exception as e:
            print(f"MISSING {name}: {e}")
            continue
        if data[:4] not in (b"\x00\x01\x00\x00", b"true", b"OTTO"):
            print(f"MISSING {name}: not a font file")
            continue
        with open(path, "wb") as fh:
            fh.write(data)
        print(f"got {name} ({len(data) // 1024} KB)")
    cov = build_coverage(font_dir)
    print(f"{len(cov)} fonts ready in {font_dir}")


@lru_cache(maxsize=None)
def load_registry(font_dir):
    path = os.path.join(font_dir, COVERAGE_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no {COVERAGE_FILE} in {font_dir}; run: python -m synthetic_handwriting.fonts fetch")
    with open(path) as fh:
        return json.load(fh)


def _covers(ranges, cp):
    lo, hi = 0, len(ranges) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        a, b = ranges[mid]
        if cp < a:
            hi = mid - 1
        elif cp > b:
            lo = mid + 1
        else:
            return True
    return False


def _needed(text):
    # joiners (ZWJ/ZWNJ) are invisible controls handled by shaping; fonts need not map them
    return {ord(c) for c in set(text) if not c.isspace() and unicodedata.category(c) != "Cf"}


def _preference(info, script):
    """Lower is better: handwriting made for the script, any handwriting, then the rest."""
    return 0 if info["handwriting"] and script in info["scripts"] else 1 if info["handwriting"] else 2


def covers(font_path, text):
    info = load_registry(os.path.dirname(font_path))[os.path.basename(font_path)]
    return all(_covers(info["ranges"], cp) for cp in _needed(text))


def fallback_font(text, font_dir, script):
    """The best font that has every character of text, for drawing the few
    characters the letter's own font lacks (a traditional character in a
    simplified-Chinese font, a middle dot). None if no font has them."""
    registry = load_registry(font_dir)
    needed = _needed(text)
    ok = [n for n, info in registry.items() if all(_covers(info["ranges"], cp) for cp in needed)]
    if not ok:
        return None
    return os.path.join(font_dir, min(sorted(ok), key=lambda n: _preference(registry[n], script)))


def choose_font(text, font_dir, rng):
    """Pick the letter's font. Preference: a handwriting font made for the text's
    script, then any handwriting font, then a fallback. If no font has every
    character, the best-preferred fonts with the fewest missing characters
    compete; the writer draws those characters from fallback_font().
    Returns (path, script, handwriting)."""
    script = dominant_script(text)
    needed = _needed(text)
    registry = load_registry(font_dir)
    unknown = sorted(chr(cp) for cp in needed if not any(_covers(i["ranges"], cp) for i in registry.values()))
    if unknown:
        raise UnsupportedText(f"no font covers this text (missing: {''.join(unknown[:20])})")
    missing = {n: sum(not _covers(i["ranges"], cp) for cp in needed) for n, i in registry.items()}
    # fonts missing a few characters still qualify; those characters fall back
    cands = [n for n in registry if missing[n] <= MAX_FALLBACK_CHARS] or \
            [n for n in registry if missing[n] == min(missing.values())]
    cls = min(_preference(registry[n], script) for n in cands)
    cands = [n for n in cands if _preference(registry[n], script) == cls]
    least = min(missing[n] for n in cands)
    name = rng.choice(sorted(n for n in cands if missing[n] == least))
    return os.path.join(font_dir, name), script, registry[name]["handwriting"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch"])
    ap.add_argument("--dir", default="fonts")
    fetch(ap.parse_args().dir)
