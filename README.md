# synthetic-handwriting

Renders text as phone photos of handwritten pages, with exact ground truth for
every image: the transcription, crossed-out words, misspellings, line, word and
character boxes, and every setting used to draw it. The handwriting comes from a
simulated pen tracing font skeletons, so no two pages share a hand.

![Rendered pages in six languages](images/examples.jpg)

![Close-up of one page](images/closeup.jpg)

## Quickstart

```bash
uv sync
uv run python -m synthetic_handwriting.fonts fetch     # 48 OFL/Apache fonts (~46 MB) into fonts/
uv run python -m synthetic_handwriting.batch examples/santa_letters.jsonl out/demo --variants 2
uv run pytest
```

`examples/santa_letters.jsonl` holds ready-written pages in 18 languages to try it on.

## Input

One JSON object per line. Only `text` is required:

```json
{"id": "note-0001", "language": "en", "text": "Shopping:\n- milk\n- {bred|bread}\n- ~~eggs~~", "writer": {"name": "Ana"}}
```

`~~word~~` is written and then scribbled out. `{bred|bread}` is written as "bred"
and recorded as a misspelling of "bread". Any field other than `id`, `text` and
`language` is copied into the label unchanged, so you decide what structured
ground truth travels with each page.

## Output

For each page and variant, `out/images/<id>_<n>.jpg` (a 1500x2000 photo) and
`out/labels/<id>_<n>.json`. The label holds the transcription with and without
the crossed-out words, the intended text, the spelling errors, your own fields,
and a `render` block with the seed, font, pen, paper, writer settings, camera,
page corners and the boxes of every line, word and character.

Useful flags:

| flag | effect |
|---|---|
| `--variants N` | draw each page N times with a different hand, paper and camera |
| `--lines DIR` | also cut out every line as a 64 px crop, with its text in `DIR/lines.jsonl` |
| `--profile NAME` / `--mix a:30,b:70` | write with one writer profile, or a weighted mix |
| `--seed S` | renders are deterministic in seed, id and variant |
| `--clutter` | put pens, a mug or crumbs on the table around the sheet |

A rerun skips finished renders, so an interrupted batch resumes with the same
command. `manifest.jsonl` lists every render, including failures and why.

## Writer profiles

A profile fixes part of a writer's settings (how messy, how big, which pens and
paper) and leaves the rest random. Seven come with the package: `young_child`,
`child`, `teenager`, `neat_adult`, `hurried_adult`, `elderly` and
`disguised_child` (an adult imitating a child).

![Six profiles writing the same letter](images/profiles.jpg)

```bash
uv run python -m synthetic_handwriting.preview --profile child --profile elderly --seeds 4 --out sheet.jpg
uv run python -m synthetic_handwriting.tuner    # a slider page in the browser that saves profiles
```

Writing your own profiles, and the full list of settings, is covered in
[PROFILES.md](PROFILES.md).

## Scripts

Text is shaped with HarfBuzz, so Arabic, Hebrew, Devanagari, Thai and the other
joining scripts render correctly, and right-to-left rows keep embedded numbers
and Latin words in order. There are handwriting fonts for Latin, Cyrillic,
Greek, Chinese, Japanese, Korean, Arabic, Hebrew, Devanagari, Thai, Bengali,
Tamil, Gujarati and Telugu. A few more scripts (Kannada, Gurmukhi, Malayalam,
Georgian, Armenian, Ethiopic) get a plain font, and the label says so in
`render.font_is_handwriting`.

![The same text in six simulated hands](images/pen_hands.png)

## Example: letters to Santa

`synthetic_handwriting/examples/santa` shows one way to produce text worth
rendering. It builds varied writer profiles (age, name, siblings, pets, wishes),
has a language model write a children's letter around each profile, and keeps
the profile as ground truth, so who wrote the letter and what they asked for can
be checked against what a reader gets out of the photo.

```bash
uv run python -m synthetic_handwriting.examples.santa.profiles --n 500 --out profiles.jsonl
uv run python -m synthetic_handwriting.examples.santa.generate --profiles profiles.jsonl --out letters.jsonl \
    --model qwen3:4b-instruct          # any OpenAI-compatible endpoint; Ollama by default
uv run python -m synthetic_handwriting.batch letters.jsonl out/letters --variants 2
```

Other pieces of the example: `diversity` reports how varied a set of profiles
or letters is, `fakes` mixes in letters that were not written by children,
`evaluate` measures how hard the photos are to read with Tesseract or a vision
model, and `jobqueue` writes the letters through Claude Code sub-agents when you
have no API key. Each module's `--help` has the details. The name list comes
from Wikidata (CC0); the gift catalogue was built by hand.

## License

MIT, see [LICENSE](LICENSE). The fonts that `fonts fetch` downloads keep their own OFL or Apache licences.
