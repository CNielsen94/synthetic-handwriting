"""Letter markup, which is what the text generator emits.

    ~~ship~~          written, then scribbled out
    {exept|except}    written as "exept", meant as "except"
    newline           line break; an empty line is a paragraph gap

parse() returns what the renderer draws (lines of words of (char, crossed))
and the ground-truth texts.
"""
import re
from dataclasses import dataclass, field

TOKEN = re.compile(r"~~(?P<cross>.+?)~~|\{(?P<written>[^{}|]*)\|(?P<intended>[^{}]*)\}|(?P<plain>[^~{]+|[~{])")


def glued(ch):
    """Characters written without spaces between them (Chinese, Japanese, full-width punctuation)."""
    cp = ord(ch)
    return (0x3000 <= cp <= 0x30FF or 0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF
            or 0xFF00 <= cp <= 0xFFEF)


@dataclass
class Letter:
    lines: list = field(default_factory=list)   # [[{"chars": [(ch, crossed)], "space_after": bool}]]
    transcription: str = ""                     # what is legible on the page
    transcription_with_deletions: str = ""      # same, crossed-out words kept as ~~word~~
    intended_text: str = ""                     # what the child meant
    spelling_errors: list = field(default_factory=list)


def _tidy(s):
    return re.sub(r"[ \t]+", " ", s).strip()


def _words(chars):
    words = []
    for ch, crossed in chars:
        if ch.isspace():
            if words:
                words[-1]["space_after"] = True
            continue
        last = words[-1] if words else None
        if last is None or last["space_after"] or glued(ch) or glued(last["chars"][-1][0]):
            words.append({"chars": [], "space_after": False})
        words[-1]["chars"].append((ch, crossed))
    return words


def parse(text):
    letter = Letter()
    visible, deletions, intended = [], [], []
    for raw in text.strip("\n").split("\n"):
        chars = []
        v = d = i = ""
        for m in TOKEN.finditer(raw):
            if m.group("cross") is not None:
                s = m.group("cross")
                chars += [(c, True) for c in s]
                d += f"~~{s}~~"
            elif m.group("written") is not None:
                w, want = m.group("written"), m.group("intended")
                chars += [(c, False) for c in w]
                v += w; d += w; i += want
                letter.spelling_errors.append({"written": w, "intended": want})
            else:
                s = m.group("plain")
                chars += [(c, False) for c in s]
                v += s; d += s; i += s
        letter.lines.append(_words(chars))
        visible.append(_tidy(v)); deletions.append(_tidy(d)); intended.append(_tidy(i))
    letter.transcription = "\n".join(visible)
    letter.transcription_with_deletions = "\n".join(deletions)
    letter.intended_text = "\n".join(intended)
    return letter
