# santa-letters

Turns letter text into phone photos of handwritten letters, with ground truth.
The text generator (an LLM) is not part of this repo; it writes JSONL that the
batch renderer reads.

```bash
uv sync
uv run python -m santa_letters.fonts fetch          # 48 OFL/Apache fonts, ~50 MB, into fonts/
uv run python -m santa_letters.batch examples/letters.jsonl out/demo --variants 2
uv run pytest
```

## Input (one JSON object per line)

```json
{"id": "en-0001", "language": "en", "text": "Dear Santa,\n...", "child": {"name": "Emma", "age": 7}, "wishes": ["bike"]}
```

`text` is required. `id` defaults to the line number. Every field other than
`id`, `text`, `language` is copied unchanged into the label under `labels`, so
the generator decides what structured ground truth exists.

Markup inside `text`:

| markup | drawn as | ground truth |
|---|---|---|
| `~~ship~~` | written, then scribbled out | dropped from `transcription`, kept in `transcription_with_deletions` |
| `{exept\|except}` | "exept" | `transcription` has "exept", `intended_text` has "except", pair listed in `spelling_errors` |
| newline / empty line | line break / paragraph gap | kept |

## Output

- `images/<id>_<variant>.jpg`
- `labels/<id>_<variant>.json`: the texts above, `labels`, and `render`
  (seed, font, paper, pen, writer profile, mirrored characters, stains, folds,
  camera settings, page corners in the photo)
- `manifest.jsonl`: one row per render, including failures and their reason

Renders are deterministic in `(--seed, id, variant)`. Finished renders are
skipped on a rerun, so an interrupted batch resumes with the same command.

## Scripts

Text is shaped with harfbuzz and drawn with freetype (both pip wheels), so
joining and reshaping scripts render correctly. Scripts whose letters stand
alone are drawn a character at a time; Arabic, Hebrew, the Indic scripts and
Thai are drawn a word at a time. Arabic and Hebrew rows run right to left
(margin on the right), with embedded Latin words and numbers ordered as in bidi.

| script | fonts (handwriting unless noted) |
|---|---|
| Latin (incl. æøå, ü, Vietnamese) | 13 Latin handwriting fonts, plus the multi-script ones |
| Cyrillic | Caveat, Neucha (+ Playpen Sans, Amatic SC, Klee One, Yomogi) |
| Greek | Mynerve, Playpen Sans |
| Chinese / Japanese / Korean | Ma Shan Zheng, Zhi Mang Xing, Long Cang / Yomogi, Klee One / Gaegu, Nanum Pen |
| Arabic | Aref Ruqaa, Marhey, Playpen Sans Arabic |
| Hebrew | Amatic SC, Solitreo, Playpen Sans Hebrew |
| Devanagari | Kalam, Amita, Playpen Sans Deva |
| Thai | Itim, Mali, Sriracha, Playpen Sans Thai |
| Bengali, Tamil, Gujarati, Telugu | Atma, Kavivanar, Farsan, Gidugu/Gurajada/Mallanna |
| Kannada, Gurmukhi, Malayalam, Georgian, Armenian, Ethiopic | one plain (not handwriting) font each; `render.font_is_handwriting` is false |

The font is picked among those covering every character in the letter:
handwriting fonts made for the letter's script first. A character no font
has (emoji, for instance) fails the render with the missing characters listed
in the manifest.
