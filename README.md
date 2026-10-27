# santa-letters

Synthetic letters to Santa that look like phone photos of real children's
handwriting, each with machine-readable ground truth. Made as a teaching
dataset: students get the images and have to get the content back out.

An LLM writes the letter text; this repo turns it into images and labels.

```
LLM ──> letters.jsonl ──> santa_letters.batch ──> images/*.jpg + labels/*.json
        (text + markup)                           (photo)        (ground truth)
```

## Quickstart

```bash
uv sync
uv run python -m santa_letters.fonts fetch          # 48 OFL/Apache fonts, ~46 MB, into fonts/
uv run python -m santa_letters.batch examples/letters.jsonl out/demo --variants 2
uv run pytest
```

`examples/letters.jsonl` has hand-written letters in 18 languages to try without an LLM.

## Plugging in an LLM

`santa_letters.generate` talks to any OpenAI-compatible chat endpoint and
writes the JSONL the renderer reads. It uses only the standard library.

```bash
# local Ollama (default --base-url http://localhost:11434/v1)
ollama pull qwen3:4b-instruct
uv run python -m santa_letters.generate --n 500 --out letters.jsonl --model qwen3:4b-instruct

# any other OpenAI-compatible server or hosted API
uv run python -m santa_letters.generate --n 500 --out letters.jsonl \
    --base-url https://api.example.com/v1 --api-key $KEY --model some-model \
    --languages en:0.7,da:0.1,de:0.1,zh:0.1

uv run python -m santa_letters.batch letters.jsonl out/run1 --variants 2
```

What it does per letter:

- draws a child profile so a small model does not write the same letter every
  time: language, age 4 to 12, personality, family, topic, layout (list,
  run-on paragraph, ...), number and style of wishes, writing quirks, extras
  (a P.S., doubting Santa, bargaining, ...), misspellings and crossings-out,
  and a word target scaled by age (characters for Chinese and Japanese).
  The profile is saved with the record
- asks for one JSON object (see the system prompt in `santa_letters/generate.py`)
- validates it (JSON shape, balanced markup) and retries up to `--retries` times
- appends to `--out`; rerunning the same command resumes where it stopped

To use your own generator instead, write JSONL in the format below. The prompt
and the profile fields in `generate.py` are the parts worth tuning.

## Input format

One JSON object per line:

```json
{"id": "en-0001", "language": "en", "text": "Dear Santa,\n...", "child": {"name": "Emma", "age": 7}, "wishes": ["bike"]}
```

`text` is required. `id` defaults to the line number. Every field other than
`id`, `text` and `language` is copied unchanged into the label under `labels`,
so the generator decides what structured ground truth exists.

Markup inside `text`:

| markup | drawn as | ground truth |
|---|---|---|
| `~~ship~~` | written, then scribbled out | dropped from `transcription`, kept in `transcription_with_deletions` |
| `{exept\|except}` | "exept" | `transcription` has "exept", `intended_text` has "except", pair listed in `spelling_errors` |
| newline / empty line | line break / paragraph gap | kept |

## Output

- `images/<id>_<variant>.jpg`: 1500x2000 phone photo
- `labels/<id>_<variant>.json`: `transcription`, `transcription_with_deletions`,
  `intended_text`, `spelling_errors`, `labels` (your fields), and `render`
  (seed, font, paper, pen, writer profile, mirrored letters, stains, folds,
  camera settings, page corners in the photo)
- `manifest.jsonl`: one row per render, including failures and their reason

`--variants N` renders each letter N times with different hand, paper and
camera. Renders are deterministic in `(--seed, id, variant)`; finished renders
are skipped on a rerun, so an interrupted batch resumes with the same command.
About 10,000 renders per hour on a 12-core laptop.

## What makes it look real

Each letter gets one child's hand (messiness, slant, letter width, pen
pressure, spacing, how often letters are mirrored), and every character is
deformed separately within it, so no two copies of a letter match. Writing
gets messier down the page. Then: lined, squared or plain paper, sometimes
torn from a spiral pad; pen or pencil; coffee rings; fold creases; and a
phone photo with perspective, a curling sheet, shadows, uneven light, white
balance, noise and JPEG compression.

## Scripts

Text is shaped with harfbuzz and drawn with freetype (both pip wheels), so
joining and reshaping scripts render correctly. Arabic and Hebrew rows run
right to left, with embedded Latin words and numbers in bidi order.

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

A letter is written in one font that covers all of its characters. A
character no font has (emoji, for instance) fails the render, with the
missing characters listed in the manifest.

## Layout

```
santa_letters/
  generate.py   LLM -> JSONL
  batch.py      JSONL -> images + labels (parallel, resumable)
  markup.py     ~~ ~~ and {|} markup, ground-truth texts
  render.py     paper, stains, folds, phone photo
  writing.py    the child's hand: row layout (incl. RTL), per-glyph deformation
  shaping.py    harfbuzz + freetype text rendering
  fonts.py      font list, download, script coverage, font choice
```
