# synthetic-handwriting

Turns text into phone photos of handwritten pages, in 16+ languages, each
with exact ground truth: the transcription, crossed-out words, misspellings,
any structured fields you supply, line boxes, and every render setting.
Handwriting comes from a simulated pen redrawing font skeletons, so the
number of distinct hands is effectively unlimited, from a careful adult to a
very young child.

Any text source works: notes, forms, diaries, exam answers, letters. The repo
ships one complete worked example, children's letters to Santa, in
[`synthetic_handwriting/examples/santa`](#worked-example-letters-to-santa),
which shows how to generate varied text with an LLM and keep its facts as
ground truth.

```
text source ──> pages.jsonl ──> synthetic_handwriting.batch ──> images/*.jpg + labels/*.json
                (text + markup)                                 (photo)        (ground truth)
                                        └── --lines ──> line crops + lines.jsonl
```

## Examples

Pages in Danish, Japanese, Korean, Spanish, English and French, each a
different hand, paper, pen and phone photo (text from the worked example):

![Eight rendered pages](docs/images/examples.jpg)

A close-up: the pen's pressure fades along each letter, words are crossed
out, and the sheet carries folds, a coffee ring and uneven light.

![Close-up of one page](docs/images/closeup.jpg)

The simulated pen: the same text in six writers, from adult (top) to very
young (bottom), in Latin, Arabic, Chinese and Devanagari script.

![The same text in six simulated hands](docs/images/pen_hands.png)

Line crops cut from the photos (`--lines`), each with its exact label:

![Line crops with their labels](docs/images/lines.png)

## Quickstart

```bash
uv sync
uv run python -m synthetic_handwriting.fonts fetch          # 48 OFL/Apache fonts, ~46 MB, into fonts/
uv run python -m synthetic_handwriting.batch examples/santa_letters.jsonl out/demo --variants 2
uv run pytest
```

`examples/santa_letters.jsonl` has ready-written pages in 18 languages, so
you can render something before writing any text of your own.

## Input format

One JSON object per line:

```json
{"id": "note-0001", "language": "en", "text": "Shopping:\n- milk\n- {bred|bread}", "writer": {"name": "Ana", "age": 34}}
```

`text` is required. `id` defaults to the line number. Every field other than
`id`, `text` and `language` is copied unchanged into the label under `labels`,
so the text source decides what structured ground truth exists.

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
  (seed, font, paper, pen, the writer's hand, mirrored letters, stains,
  edges, texture, wrinkles, folds, camera settings, page corners in the photo,
  the writer profile and every setting it resolved to). Each line in
  `render.lines` has its text (also with deletions as `~~...~~`), a page box,
  a photo quad, and the same for every word and every character.
  `render.corrections` lists the writer's own corrections (false starts,
  overwritten letters, words squeezed in above the line, rubbed-out ghosts)
  and `render.marks` the doodles and underlines, each with its box.
- `manifest.jsonl`: one row per render, including failures and their reason

`--lines DIR` also cuts every line out twice (from the flat page and from the
photo, straightened), 64 px high, with its visible text in `DIR/lines.jsonl`;
lines made only of crossed-out words are not exported. Resumable like the rest.

`--clutter` also lays a few objects on the table around the sheet (pencils,
pens, a mug, crumbs, a book, an eraser), never on it. They are flavour and
off by default; `render.camera.clutter` lists what was placed.

`--variants N` renders each page N times with different hand, paper and
camera. Renders are deterministic in `(--seed, id, variant)`; finished renders
are skipped on a rerun, so an interrupted batch resumes with the same command.

## Writer profiles

A writer profile is a JSON file that fixes some of the settings a page draws
from (how messy the hand is, its size and slant, the font, the pen, the
paper) and leaves the rest random. Seven ship with the package: `young_child`,
`child`, `teenager`, `neat_adult`, `hurried_adult`, `elderly` and
`disguised_child`, an adult imitating a child. Here the first six write the
same letter; each column is one seed, so the paper and stains match and only
the writer changes:

![The six starter profiles writing the same letter](docs/images/profiles.jpg)

A profile only names what makes that writer distinct, and can build on
another one:

```json
{
  "description": "A tired adult: bigger, heavier, a little untidy.",
  "extends": "neat_adult",
  "settings": {
    "hand.mess": {"range": [0.4, 0.7]},
    "hand.weight": 1.0,
    "spacing.size": {"range": [0.7, 0.85]},
    "pen.kind": {"options": ["felt", "ballpoint"], "weights": [2, 1]}
  }
}
```

```bash
uv run python -m synthetic_handwriting.preview --profile child --profile elderly --seeds 4 --out sheet.jpg
uv run python -m synthetic_handwriting.batch examples/santa_letters.jsonl out/demo --mix neat_adult:70,teenager:30
uv run python -m synthetic_handwriting.tuner        # sliders in the browser, saves profiles
```

`preview` draws a contact sheet (profiles by seeds) for tuning by eye;
`tuner` is a local page with a slider for every setting that redraws a page
as you change them and saves what you settle on as a profile.

Batch flags for profiles:

| flag | meaning |
|---|---|
| `--profile NAME` | write every page with this profile |
| `--mix SPEC` | pick a profile per page by weight: `a:30,b:70`, or a JSON file (not with `--profile`) |
| `--random-share X` | share of pages (0 to 1) drawn with no profile, with `--mix` |
| `--variation X` | how far each page strays from its profile (1 is the profile as written, 0 its midpoint) |
| `--profiles-dir DIR` | extra folder of profile files (repeatable) |
| `--set NAME=VALUE` | fix a setting on every page (repeatable) |

A record in the input can also carry its own `"profile"` and `"settings"`.
The profile used, and every resolved setting, is in each label under
`render.profile`. The guide, with mixes, variation, tuning, reproducing a page
and the full settings reference, is in [docs/profiles.md](docs/profiles.md).

## What makes it look real

Each page gets one writer's hand (messiness, slant, letter width, pen
pressure, spacing, how often letters are mirrored), and every character is
deformed separately within it, so no two copies of a letter match. Writing
gets messier down the page. A writer settles on their own letterforms (some
borrowed from a second font, a crossed 7, a capital-sized s), spaces words
their own way, lets letters grow and shrink along a row, and crams the last
word in rather than start a new line. They correct themselves: a false start
crossed out in their own style, a wrong letter written over, a forgotten word
squeezed in above the line with a caret, a pencil word rubbed out and
rewritten over its ghost. The pen is a ballpoint (which can run dry for a few
letters), gel, felt tip, marker, pencil or crayon, and some writers add
doodles, underlines or a heart after their name. Then: lined, squared or plain paper with fibres
and grain, sometimes yellowed from the edges with foxing spots; pen or
pencil, which may bleed into cheap paper; coffee rings, splashes, water
marks, fingerprints and eraser smears, all built from noise so none comes
out round; a spiral-torn edge, punched holes, a torn-off or dog-eared corner,
small rips (all kept clear of the writing); crumpling that the writing bends
with; uneven fold creases; and a phone photo with perspective, a curling
sheet, shadows, uneven light, white balance, noise and JPEG compression. The
sheet lies on wood, laminate, a stone counter, a tablecloth, carpet or
painted wood, built in the page's own plane so it shares the perspective.

![Before and after the paper wear layer](docs/images/realism_before_after.jpg)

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

A page is written in one font. If that font lacks a few characters (up to
three, e.g. a traditional Chinese character in a simplified-Chinese font, or
a middle dot), those are drawn from the best font that has them, and
`render.fallback_fonts` records which. A character no font has (emoji, for
instance) fails the render, with the missing characters in the manifest.

## Worked example: letters to Santa

`synthetic_handwriting/examples/santa` builds a dataset of children's
letters to Santa, where the content (who wrote it, what they asked for) has
to be read back out of the photos. It is a template for any text source that
needs varied content and checkable facts.

### Writer profiles and diversity

Small models collapse onto the same names, gifts and pets. So everything
concrete is drawn into a writer profile before the LLM sees anything, and
the LLM only writes the letter around it:

```bash
uv run python -m synthetic_handwriting.examples.santa.profiles --n 5000 --out profiles.jsonl --languages en:0.7,da:0.1,ar:0.1,zh:0.1
uv run python -m synthetic_handwriting.examples.santa.diversity profiles.jsonl           # per-field spread, duplicates
uv run python -m synthetic_handwriting.examples.santa.generate --profiles profiles.jsonl --out letters.jsonl --model ...
uv run python -m synthetic_handwriting.examples.santa.diversity letters.jsonl --text      # also the LLM's own choices
```

A profile holds: language, age 4 to 12, gender and name; 0 to 4 siblings (a
fifth have none; each older/younger/baby/twin, with an age and a name from
the same country); a pet for 45% of writers (species weighted, a pet name
or a human name); home situation; 1 to 8 wishes drawn from the gift
catalogue by age (at most two per category, some asked for by brand);
personality, topic, layout, writing quirks and extras; misspelling and
crossing-out counts; and a word target scaled by age (characters for Chinese
and Japanese). Profile i depends only on (seed, i).

Data in `synthetic_handwriting/examples/santa/data/`:

- `names.csv`: given names per language from Wikidata (CC0), weighted by how
  many people born from 1985 on carry the name in that language's countries,
  with gender from the name item. Rebuild with `scripts/fetch_names.py`
  (about 45 minutes). Names held by one person are dropped where enough
  others remain.
- `names_curated.csv`: Chinese, Thai and Vietnamese children's names and
  nicknames, compiled with an LLM (source `curated-llm`, not checked by a
  speaker), because Wikidata hardly models given names in these languages.
  It replaces the Wikidata names for those languages.
- `gifts.csv`: 390 hand-built wish items with category, age range, kind
  (material, for others, non-material, magical), weight and optional brand.
  No open dataset of children's wishes was found, so it is curated, not sourced.

### Plugging in an LLM

`generate` talks to any OpenAI-compatible chat endpoint and writes the JSONL
the renderer reads. It uses only the standard library.

```bash
# local Ollama (default --base-url http://localhost:11434/v1)
ollama pull qwen3:4b-instruct
uv run python -m synthetic_handwriting.examples.santa.generate --n 500 --out letters.jsonl --model qwen3:4b-instruct

# any other OpenAI-compatible server or hosted API
uv run python -m synthetic_handwriting.examples.santa.generate --n 500 --out letters.jsonl \
    --base-url https://api.example.com/v1 --api-key $KEY --model some-model \
    --languages en:0.7,da:0.1,de:0.1,zh:0.1

uv run python -m synthetic_handwriting.batch letters.jsonl out/run1 --variants 2
```

Free models on OpenRouter work too (IDs ending in `:free`). They are capped
at 20 requests per minute and 50 per day, or 1,000 per day once an account
has bought at least $10 of credits
([limits](https://openrouter.ai/docs/api-reference/limits), checked 2026-10-27):

```bash
export OPENROUTER_API_KEY=...        # in your shell, not in the repo
uv run python -m synthetic_handwriting.examples.santa.generate --profiles profiles.jsonl --out letters.jsonl \
    --base-url https://openrouter.ai/api/v1 --model nvidia/nemotron-3.5-super-vl:free --rpm 15 --workers 20
```

Free reasoning models are slow (Nemotron 3.5 Super took about 85 s per
letter on 2026-10-27), so `--workers` keeps several letters in flight; the
`--rpm` pacing is shared between them. With 20 workers at 15 per minute,
1,000 letters take a little over an hour. Free models are often overloaded
upstream (that day both free Gemma 4 models answered every request with a
429): a few one-letter runs with `--n 2` show quickly which models work.

With `--rpm` the generator paces its requests; on a 429 it waits as long as
the rate-limit headers say, and when the daily cap is reached it stops and
tells you to rerun the same command later, which resumes where it stopped.
Models that reject JSON mode are asked without it. Which models are free
changes often: `curl -s https://openrouter.ai/api/v1/models` lists them.

What it does per letter:

- takes a writer profile and asks for the letter as one JSON object
  (see the system prompt in `synthetic_handwriting/examples/santa/generate.py`)
- validates it (JSON shape, balanced markup, the writer's name signed, one
  written wish per profile wish, at least 70% of the letter in the
  language's script) and retries up to `--retries` times
- writes the record with `writer` and `wishes` taken from the profile, so they
  are ground truth; the LLM's own phrasing of the wishes is in `wishes_written`
- appends to `--out`; rerunning the same command resumes where it stopped

### Without an API key: Claude Code sub-agents

`jobqueue` splits profiles into small jobs (one letter each by default), so
a small model never juggles many different letters at once. A Claude Code
session acts as the orchestrator and runs a few Haiku sub-agents at a time,
each writing only its job's reply file:

```bash
uv run python -m synthetic_handwriting.examples.santa.jobqueue prepare --profiles profiles.jsonl --dir run1   # [--per-job 1]
uv run python -m synthetic_handwriting.examples.santa.jobqueue pending --dir run1          # jobs still to do
uv run python -m synthetic_handwriting.examples.santa.jobqueue agent-prompt --dir run1 --job job_0003   # text for one sub-agent
uv run python -m synthetic_handwriting.examples.santa.jobqueue collect --dir run1 --out letters.jsonl
```

Loop until `pending` is empty: dispatch one sub-agent per pending job with
the `agent-prompt` text (e.g. four at a time), then `collect`, which
validates every reply with the same checks as `generate` and appends the
valid letters. A rejected reply stays pending, and its job file gets the
validation problems as feedback for the next attempt. About 16k sub-agent
tokens and 20-30 s per letter with Haiku.

### Fake letters

`fakes` mixes letters that aren't from children into a real set: adults trying
to trick Santa, the Grinch sabotaging his operations, and Lord of the Rings
elves making wishes. The amount and split are drawn at random and written only
to the plan file, so whoever runs it can stay blind to them:

```bash
uv run python -m synthetic_handwriting.examples.santa.fakes plan --out plan.json --min MIN --max MAX
uv run python -m synthetic_handwriting.examples.santa.fakes generate --plan plan.json --out fakes.jsonl \
  --model nvidia/nemotron-3.5-super-vl:free --languages en:0.5,da:0.25,ar:0.25
uv run python -m synthetic_handwriting.examples.santa.fakes merge --real letters.jsonl --fake fakes.jsonl \
  --out mixed.jsonl --key answer_key.jsonl
uv run python -m synthetic_handwriting.examples.santa.fakes hands --letters mixed.jsonl --key answer_key.jsonl \
  --out mixed_hands.jsonl --key-out answer_key_hands.jsonl
```

- `merge` shuffles everything under opaque ids; only the answer key says which
  letter is which
- `hands` stops the handwriting giving the fakes away: some real letters get a
  parent's or an older child's hand, and some adult fakes get `disguised_child`
- to hand out a blind set, share the rendered `images/` folder only, since
  `labels/` and `manifest.jsonl` describe the writer

### Difficulty baseline

`evaluate` reads a stratified sample of rendered letters with a vision model
or Tesseract and scores transcription (character and word error rate), the
writer's name and the wishes against the ground truth, broken down by
language, pen, messiness, paper and camera.

## Layout

```
synthetic_handwriting/
  batch.py      JSONL -> images + labels (parallel, resumable; --profile, --mix)
  markup.py     ~~ ~~ and {|} markup, ground-truth texts
  settings.py   every variation setting: default, valid range, per-setting random stream
  profiles.py   writer profiles and mixes (JSON), which setting wins
  profile_data/ the starter profiles
  preview.py    contact sheets of profiles x seeds
  tuner.py      local slider page (tuner.html) for tuning and saving profiles
  writing.py    the writer's hand: row layout (incl. RTL), per-glyph deformation,
                spacing, corrections, pen kinds
  letterforms.py the writer's own letter shapes (borrowed glyphs, crossed 7s)
  marks.py      doodles, underlines, insertion carets
  pen/          the simulated pen: font skeletons, strokes, pressure
  render.py     paper, phone photo
  wear.py       stains, edges, texture, wrinkles, folds
  scene.py      table surfaces and optional clutter
  lines.py      line crops
  shaping.py    harfbuzz + freetype text rendering
  fonts.py      font list, download, script coverage, font choice
  examples/santa/
    profiles.py   writer profiles: names, siblings, pet, wishes, style
    diversity.py  how varied a set of profiles or letters is
    generate.py   LLM -> JSONL
    jobqueue.py   the same, through Claude Code sub-agents (no API key)
    fakes.py      letters not from children, blind merge, mixed hands
    evaluate.py   difficulty baseline with a vision model or Tesseract
    data/         names.csv, names_curated.csv, gifts.csv
scripts/
  fetch_names.py  rebuild the example's names.csv from Wikidata
  pen_sheet.py    the six-hands figure
```
