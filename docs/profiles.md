# Writer profiles

All commands below run from the repository root. The examples assume
`uv run python`; use `.venv/bin/python` if you work in the virtual
environment directly. Fonts must be fetched first (see the README quickstart).

## 1. What a profile is

A page is drawn from 72 settings: how messy the hand is, its slant, the
pen and its colour, the paper, the stains, the camera. The full list is in
[section 12](#12-settings-reference). Left alone, each setting is drawn at
random from a wide default.

A profile is a named set of choices for some of those settings, saved as JSON.
It says "this writer is tidy, leans slightly right, uses a ballpoint", and
leaves every other setting at its default. Each page still draws its own
values inside the profile, so one profile gives many different pages of the
same kind of writer.

A mix is a list of profiles with weights. In a batch, each page picks one
profile from the mix.

## 2. Your first profile

Make a folder and put a four-line profile in it:

```bash
mkdir -p my_profiles
cat > my_profiles/my_hand.json <<'JSON'
{
  "extends": "neat_adult",
  "settings": {"hand.slant": {"range": [6, 12]}}
}
JSON
```

The file name is the profile name. This one starts from the built-in
`neat_adult` and replaces one setting: the slant is now 6 to 12 degrees to the
right instead of -2 to 3.

Look at it next to the profile it extends:

```bash
uv run python -m synthetic_handwriting.preview --profile neat_adult --profile my_hand --profiles-dir my_profiles --seeds 3 --out my_sheet.jpg
```

This writes `my_sheet.jpg`: one row per profile, three pages per row, flat
pages without the camera (fast). Both rows use the same seeds, so they differ
only where the profiles differ. Use the profile in a batch with
`--profile my_hand --profiles-dir my_profiles` (section 6 and the README).

To see what a profile resolves to, with `extends` applied:

```bash
uv run python -m synthetic_handwriting.profiles show my_hand --profiles-dir my_profiles
```

## 3. Profile files and folders

The built-in profiles live in `synthetic_handwriting/profile_data/`. Your own
folders are added with `--profiles-dir` (repeatable, available on `batch`,
`preview` and `profiles`). Folders are read in order and a later profile with
the same name replaces an earlier one, so you can override a built-in.

A `.json` file is read in one of two shapes.

**One profile per file.** The file name is the profile name. The file holds
any of the keys `settings`, `extends`, `description` and `variation`:

```json
{
  "description": "A careful adult with a pronounced lean.",
  "extends": "neat_adult",
  "variation": 0.7,
  "settings": {"hand.slant": {"range": [6, 12]}}
}
```

**Several profiles per file.** Use this shape when none of the four keys
above appears at the top level. The keys are the profile names:

```json
{
  "mean_hand": {"extends": "hurried_adult", "settings": {"hand.mess": 0.95}},
  "calm_hand": {"extends": "neat_adult", "variation": 0.5}
}
```

`extends` names another profile and is followed to the end of the chain, with
the child's settings replacing the parent's. A loop (a extends b extends a) or
an unknown parent is an error that names the files involved.

Keep mix files (section 6) out of profile folders: a mix has top-level keys
that are not profile keys, so a profile folder that holds one fails to load.

List every profile that is known:

```bash
uv run python -m synthetic_handwriting.profiles list --profiles-dir my_profiles
```

`default` is a profile with no settings: every setting at its catalogue
default, which is the same as passing no profile.

## 4. Setting values

Each setting in a profile takes one of three forms. Which forms a setting
accepts is in the `kind` column of the [reference](#12-settings-reference):
a `range` setting takes a fixed value or a range, an `options` setting takes a
fixed value or options.

**Fixed.** The same value on every page. A bare value is shorthand for it:

```json
{"hand.mess": 0.2}
{"hand.mess": {"fixed": 0.2}}
```

**Range.** A number drawn evenly between a low and a high bound:

```json
{"hand.slant": {"range": [6, 12]}}
```

**Options.** One of several values, optionally weighted (weights need not sum
to anything in particular; without them every option is equally likely):

```json
{"pen.kind": {"options": ["ballpoint", "gel", "felt"], "weights": [60, 30, 10]}}
```

Values are checked when the profile is loaded. A name that is not in the
catalogue, a value outside the valid range, or an option that is not allowed
fails with a message that names the file, and for a misspelt setting suggests
the closest real one. Colours are RGB lists such as `[20, 20, 120]`.

## 5. Variation

Variation says how far a page may stray from the middle of its profile. It is
a number from 0 up, and 1 is the profile as written.

- A range narrows toward its midpoint. At 0 the value is the midpoint, at 0.5
  the range is half as wide, at 2 it is twice as wide (still held inside the
  setting's valid limits).
- Options are drawn with their weights sharpened or flattened. At 0 the most
  likely option is always chosen, above 1 the less likely options come up
  more often.
- A fixed value never changes, at any variation.

Variation is set at several levels. When more than one applies, the first in
this list wins:

1. `"variation"` inside a setting's own spec.
2. `"variation"` on a mix entry.
3. `--variation` on the command line (or `variation=` in Python).
4. `"variation"` at the top of a mix file.
5. `"variation"` in the profile file.
6. 1.0.

A setting that should stay loose while the rest is pinned:

```json
{
  "extends": "neat_adult",
  "variation": 0,
  "settings": {"pen.colour": {"options": [[20, 20, 120], [30, 30, 30]], "variation": 1}}
}
```

Compare the same writer at three levels:

```bash
uv run python -m synthetic_handwriting.preview --profile elderly --seeds 3 --variation 0 --out v0.jpg
uv run python -m synthetic_handwriting.preview --profile elderly --seeds 3 --variation 1 --out v1.jpg
uv run python -m synthetic_handwriting.preview --profile elderly --seeds 3 --variation 2 --out v2.jpg
```

## 6. Mixes

A mix picks a profile for each page, by weight. In a batch, the choice for a
page depends only on the run seed and the record's id and variant, so reruns
give the same pages.

**Inline**, as `name:weight` pairs (weights are normalised, so 70 and 30 mean
70% and 30%):

```bash
uv run python -m synthetic_handwriting.batch examples/santa_letters.jsonl out/mixed --mix neat_adult:70,teenager:30
```

**From a file**, which can also set a variation for the whole mix, a
`random_share`, and per-entry settings and variation:

```json
{
  "variation": 0.8,
  "random_share": 0.1,
  "entries": [
    {"profile": "neat_adult", "weight": 60},
    {"profile": "elderly", "weight": 30, "settings": {"pen.kind": "pencil"}, "variation": 0.5},
    {"profile": "teenager", "weight": 10}
  ]
}
```

```bash
uv run python -m synthetic_handwriting.batch examples/santa_letters.jsonl out/mixed --mix mixes/mix.json
```

- `weight` must be above 0 and defaults to 1.
- An entry's `settings` are applied on top of its profile, for pages that pick
  that entry. Here every elderly page uses a pencil.
- An entry's `variation` applies to that entry's pages only.
- `random_share` is the share of pages (0 to 1) that use no profile at all and
  draw every setting from the catalogue defaults. The entry name `random`
  does the same inside the weights.
- `--random-share 0.2` on the command line replaces the file's value.

`--mix` and `--profile` cannot be used together.

## 7. Per-record profiles in JSONL

A record in the batch input can name its own profile and settings, which beat
the run's profile or mix:

```json
{"id": "a1", "text": "Dear Ana,\nSee you on Friday.\nBen"}
{"id": "a2", "text": "Dear Ben,\nBring the map.\nAna", "profile": "child", "settings": {"pen.kind": "pencil"}}
```

Save those two lines as `in.jsonl` and run:

```bash
uv run python -m synthetic_handwriting.batch in.jsonl out/rec --profile neat_adult --workers 1
```

`a1` is written by `neat_adult` (from `--profile`); `a2` by `child`, with a
pencil. `"profile": "random"` in a record draws every setting at random.

A record's `profile` and `settings` are removed from the label's `labels`
field, because they are in `render.profile` instead (section 10). A bad
record-level profile or setting fails that one row in `manifest.jsonl`, not the
whole run.

Precedence, lowest to highest:

1. the catalogue default,
2. the profile (with its `extends` chain),
3. the settings of the mix entry,
4. the record's `settings`,
5. `--set` (or `settings=` in Python).

A record's `profile` replaces the run's profile or mix choice before these
layers are applied.

## 8. Tuning by hand

A preview sheet puts profiles in rows and seeds in columns, so you can judge a
profile by eye:

```bash
uv run python -m synthetic_handwriting.preview --profile young_child --profile child --profile teenager --seeds 4 --out sheet.jpg
```

Options:

| flag | meaning |
|---|---|
| `--profile NAME` | a row; repeat for more rows. With none, one row of `random`. |
| `--seeds N` | number of columns (default 6). |
| `--seed S` | use this seed instead (repeatable; replaces `--seeds`). |
| `--set NAME=VALUE` | fix a setting in every tile (repeatable). |
| `--variation X` | variation for every tile. |
| `--text`, `--text-file` | the letter, in the batch markup. The default is a short letter to a grandmother. |
| `--photo` | render the full phone photo instead of the flat page. |
| `--profiles-dir DIR` | extra profile folder (repeatable). |
| `--out FILE` | output image (default `preview.jpg`). |
| `--tile-width N` | width of each tile in pixels (default 600). |

The same command gives the same sheet. Flat pages are fast, so tune on those
and switch on `--photo` last.

`--set` takes `NAME=VALUE`. The value is read as JSON when it can be, so
numbers, `true` and lists work, and a bare word is taken as text.
Quote anything the shell would otherwise expand:

```bash
uv run python -m synthetic_handwriting.preview --profile neat_adult --seeds 3 --set hand.mess=0.9 --set pen.kind=pencil --set 'pen.colour=[20,20,120]' --out messy.jpg
```

`--set` makes the value fixed, so it overrides the profile for every tile.
The same flag works on `batch`, where it applies to every page.

When a sheet looks right, copy the settings that matter into a profile file
and compare it with the one you started from, as in section 2.

## 9. The slider page

```bash
uv run python -m synthetic_handwriting.tuner
```

The slider page is a small local web page for tuning a profile. It lists the
settings with sliders, redraws a page as you change them, and saves
the result as a profile JSON file you can use with `--profiles-dir`.
Open http://127.0.0.1:8765/ (the server listens on 127.0.0.1 only). Options:
`--port`, `--font-dir` (default `fonts`) and `--profiles-dir` (default
`./profiles`, where saved profiles are written and read from).

Each setting has a tick. Ticking it fixes the setting at the slider or
dropdown value; unticked settings come from the profile chosen at the top,
and their controls show the value the last page was drawn with, so ticking
one keeps the page as it is until you move it. The page redraws when you
release a control, and a newer change replaces a render still running. Pages
are flat by default; the photo box adds the camera, and the `photo.*`
settings only show on the page when it is ticked. The resolved values of the
last render are listed under the image.

"Save as profile" writes the ticked settings to `<profiles-dir>/<name>.json`
with `extends` set to the chosen profile. A profile cannot be saved under the
name it extends. If the name is already taken, by a saved file or a starter
profile, the page asks before replacing it (a saved profile with a starter's
name replaces that starter wherever the folder is used).

## 10. Reproducing a page from its label

Every label records what was used: `render.profile` holds the profile `name`,
the mix `entry` (an index into the mix, or `null`), the `variation`, and
`settings`, the value of every setting as it was resolved for that page.
`render.seed` is the page's seed.

To draw the page again, pass the resolved settings back with variation 0, so
nothing is drawn a second time. Run this from the repository root, with the
label path and the original text filled in:

```bash
uv run python - <<'PY'
import json
import random

from synthetic_handwriting.markup import parse
from synthetic_handwriting.render import render_letter

label = json.load(open("out/rec/labels/a1_0.json"))
profile = label["render"]["profile"]
image, meta = render_letter(
    parse("Dear Ana,\nSee you on Friday.\nBen"),
    "fonts",
    random.Random(label["render"]["seed"]),
    settings=profile["settings"],
    variation=0,
)
image.save("again.jpg", quality=95)
PY
```

`again.jpg` is the same image as `out/rec/images/a1_0.jpg`. Changing one
value in `profile["settings"]` first gives the same page with only that
setting changed, because each setting draws from its own random stream.

## 11. The starter profiles

Seven profiles ship with the package, tuned on preview sheets. Each sheet below
shows one profile, with four seeds as columns.

| profile | extends | description |
|---|---|---|
| `young_child` | | A child of about 5 to 7: large, uneven letters, some written backwards, pencil or crayon. |
| `child` | | A child of about 8 to 10: round, fairly even letters, still a little uneven, pencil or pen. |
| `teenager` | | A teenager: quick, personal handwriting with some mess, gel or ballpoint pen. |
| `neat_adult` | | A careful adult: even, upright letters and steady lines, ballpoint or gel pen. |
| `hurried_adult` | `neat_adult` | An adult writing in a hurry: leaning, fast, joined-up letters with overshoots and a few corrections. |
| `elderly` | `neat_adult` | An elderly writer: shaky, wobbly lines and wide gaps, ballpoint on slightly aged paper. |
| `disguised_child` | `child` | An adult imitating a child: big, rounded print and childish letter shapes, but a steady line and suspiciously even spacing. |

`default` is the eighth built-in: no settings, every catalogue default.

**young_child**

![young_child](images/profiles/young_child.jpg)

**child**

![child](images/profiles/child.jpg)

**teenager**

![teenager](images/profiles/teenager.jpg)

**neat_adult**

![neat_adult](images/profiles/neat_adult.jpg)

**hurried_adult**

![hurried_adult](images/profiles/hurried_adult.jpg)

**elderly**

![elderly](images/profiles/elderly.jpg)

**disguised_child**

![disguised_child](images/profiles/disguised_child.jpg)

Print one with all its settings: `uv run python -m synthetic_handwriting.profiles show elderly`.

## 12. Settings reference

Generated from the code (`uv run python -m synthetic_handwriting.profiles catalogue`);
do not edit by hand, a test keeps it in step with the catalogue.
`kind` is the form the setting takes: `range` settings take a fixed number or a
range, `options` settings take a fixed value or a list of options. `valid` is
the allowed values or numeric limits.

<!-- catalogue:start -->
| setting | kind | default | valid | what it does |
|---|---|---|---|---|
| font.name | options | {"fixed": "auto"} | text | Which font file writes the glyph hand; auto picks one that covers the script. |
| hand.hand | options | {"options": ["pen", "glyph"], "weights": [7, 3]} | pen, glyph | Whether the writing is drawn stroke by stroke with a pen model or set from font glyphs. |
| hand.mess | range | {"range": [0.2, 1.0]} | 0 to 1 | How untidy the hand is; higher values give shakier, less regular letters. |
| hand.slant | range | {"range": [-4, 4]} | -25 to 25 | The lean of the letters in degrees; positive values lean right. |
| hand.sx | range | {"range": [0.85, 1.2]} | 0.5 to 1.8 | Horizontal stretch of the letters; higher values make them wider. |
| hand.sy | range | {"range": [0.9, 1.1]} | 0.6 to 1.5 | Vertical stretch of the letters; higher values make them taller. |
| hand.weight | range | {"range": [-0.8, 1.5]} | -2 to 3 | Stroke thickness added to the hand; higher values write heavier. |
| hand.spacing | range | {"range": [0.92, 1.12]} | 0.7 to 1.5 | Spacing between letters; higher values spread them apart. |
| hand.mirror_p | options | {"options": [0, 0.04, 0.1], "weights": [3, 1, 1]} | 0 to 0.5 | Chance that a letter such as a child's b, d or s is written mirrored. |
| hand.retrace_p | range | {"range": [0, 0.06]} | 0 to 0.5 | Chance that a stroke is drawn over a second time; higher values retrace more often. |
| hand.blob_p | range | {"range": [0, 0.04]} | 0 to 0.3 | Chance of an ink blob at the start of a stroke; higher values blot more often. |
| pen_hand.child_like | range | {"range": [0, 1]} | 0 to 1 | How much the pen hand looks like a child's; it sets the defaults for wobble, tremor, nib and rounding. |
| pen_hand.wobble | range | depends on other settings | 0 to 1 | Slow drift of the line away from the intended path; higher values wander more. |
| pen_hand.tremor | range | depends on other settings | 0 to 1 | Fast small shaking along the stroke; higher values give a shakier line. |
| pen_hand.overshoot | range | {"range": [0, 1]} | 0 to 1 | How far strokes run past their endpoints; higher values overshoot more. |
| pen_hand.nib | range | depends on other settings | 1 to 30 | Width of the pen line in pixels; higher values write thicker. |
| pen_hand.speed_width | range | {"range": [0, 1]} | 0 to 1 | How much fast strokes thin the line; higher values vary the width more with speed. |
| pen_hand.pressure | range | {"range": [0.6, 1.2]} | 0.2 to 2 | Overall pen pressure; higher values press harder and darken the line. |
| pen_hand.rounding | range | depends on other settings | 0 to 1 | How much corners are rounded off; higher values give rounder letters. |
| pen_hand.attack | range | {"range": [0, 1]} | 0 to 1 | How sharply a stroke starts; higher values begin with a heavier press. |
| pen_hand.release | range | {"range": [0, 1]} | 0 to 1 | How a stroke tapers at its end; higher values lift off more gradually. |
| letterforms.mix | options | {"options": [0, 0.15, 0.3, 0.45], "weights": [3, 1, 1, 1]} | 0 to 1 | Share of letters taken from other handwriting fonts; higher values mix more styles. |
| letterforms.slip | options | {"options": [0, 0.02, 0.05], "weights": [1, 1, 1]} | 0 to 0.5 | Chance that a letter is written as a similar-looking wrong one. |
| letterforms.cross_7 | options | {"options": [true, false], "weights": [0.3, 0.7]} | True, False | Whether the 7 gets a crossbar. |
| letterforms.cross_z | options | {"options": [true, false], "weights": [0.12, 0.88]} | True, False | Whether the lowercase z gets a crossbar. |
| letterforms.cross_Z | options | {"options": [true, false], "weights": [0.15, 0.85]} | True, False | Whether the capital Z gets a crossbar. |
| letterforms.cross_0 | options | {"options": [true, false], "weights": [0.1, 0.9]} | True, False | Whether the zero gets a slash. |
| letterforms.big_lower_p | options | {"options": [0, 0.03, 0.08], "weights": [4, 1, 1]} | 0 to 0.5 | Chance that a lowercase letter is written capital-sized. |
| spacing.gap_mean | range | {"range": [1.0, 2.0]} | 0.3 to 4 | Average gap between words; higher values space words further apart. |
| spacing.gap_sd | range | {"range": [0.08, 0.4]} | 0 to 1 | How much word gaps vary; higher values make them more uneven. |
| spacing.size | range | {"range": [0.6, 0.85]} | 0.4 to 1.0 | Height of the writing as a share of the line gap; higher values write bigger letters. |
| spacing.size_drift | options | {"options": [0, 0.03, 0.06, 0.09], "weights": [1, 1, 1, 1]} | 0 to 0.2 | Random change in letter size from word to word; higher values make sizes jump more. |
| spacing.size_trend | range | {"range": [-0.12, 0.12]} | -0.3 to 0.3 | Steady change in letter size along a line; positive values grow, negative values shrink. |
| spacing.cap_scale | range | {"range": [0.85, 1.2]} | 0.6 to 1.6 | Size of capital letters relative to lowercase; higher values write larger capitals. |
| spacing.bounce | range | {"range": [0.5, 1.6]} | 0 to 4 | Vertical jitter of letters off the baseline; higher values bounce more. |
| spacing.squeeze | options | {"options": [0, 0.06, 0.12], "weights": [2, 1, 1]} | 0 to 0.3 | How much a line is compressed toward its end as the writer runs out of room. |
| habits.fix_p | options | {"options": [0, 0.01, 0.025, 0.05], "weights": [2, 1, 1, 1]} | 0 to 0.5 | Chance that a word is crossed out and rewritten; higher values correct more often. |
| habits.cross_style | options | {"options": ["strike", "double", "loops", "fill"], "weights": [1, 1, 1, 1]} | strike, double, loops, fill | How a crossed-out word is struck through. |
| habits.underline_p | options | {"options": [0, 0.015, 0.04], "weights": [3, 1, 1]} | 0 to 0.5 | Chance that a word is underlined; higher values underline more. |
| habits.doodles | options | {"options": [0, 1, 2, 3, 5], "weights": [50, 22, 14, 9, 5]} | 0 to 12 | Number of margin doodles on the page. |
| habits.signoff_p | options | {"options": [0, 0.3], "weights": [2, 1]} | 0 to 1 | Chance that the page ends with a sign-off flourish. |
| pen.kind | options | {"options": ["ballpoint", "gel", "felt", "marker", "pencil", "crayon"], "weights": [34, 14, 12, 4, 28, 8]} | ballpoint, gel, felt, marker, pencil, crayon | The kind of pen or pencil, which sets line width, opacity, grain and the colours on offer. |
| pen.colour | options | depends on other settings | text | The ink colour as an RGB triple; by default one of the colours that suit the pen kind. |
| pen.dry_rate | options | {"options": [0, 0.5, 1, 2, 4], "weights": [1, 1, 2, 1, 1]} | 0 to 10 | How often the ink skips as if running dry; higher values skip more. |
| pen.dry_floor | options | {"options": [0.7, 0.5, 0.3], "weights": [5, 3, 1]} | 0.1 to 1 | How faint the line gets when the ink runs dry; lower values fade further. |
| page.paper.kind | options | {"options": ["lined", "squared", "plain"], "weights": [5, 3, 2]} | lined, squared, plain | The ruling of the sheet. |
| page.paper.tint | options | {"options": [[246, 241, 228], [250, 249, 244], [240, 236, 222], [236, 240, 246]], "weights": [1, 1, 1, 1]} | text | The colour of the paper as an RGB triple. |
| page.paper.line_gap | range | {"range": [84, 100]} | 50 to 160 | Distance between ruled lines in pixels; higher values leave more room per line. |
| page.stains.count | options | {"options": [0, 1, 2], "weights": [3, 3, 1]} | 0 to 6 | Number of stains on the page. |
| page.stains.strength | range | {"fixed": 1.0} | 0 to 2 | How dark the stains are; higher values stain more heavily. |
| page.edges.torn_edge_p | range | {"fixed": 0.3} | 0 to 1 | Chance that the left edge is torn from a spiral notebook. |
| page.edges.holes_p | range | {"fixed": 0.12} | 0 to 1 | Chance that the sheet has punched binder holes. |
| page.edges.corner_p | range | {"fixed": 0.1} | 0 to 1 | Chance that a corner is cut or worn off. |
| page.edges.dog_ear_p | range | {"fixed": 0.18} | 0 to 1 | Chance that a corner is folded over. |
| page.edges.tear_p | range | {"fixed": 0.12} | 0 to 1 | Chance that the sheet has a tear in its edge. |
| page.texture.aged_p | range | {"fixed": 0.6} | 0 to 1 | Chance that the paper is aged and yellowed at all. |
| page.texture.age | range | {"range": [0.03, 1.0]} | 0 to 1 | How aged the paper is when it is aged; higher values yellow and stain it more. |
| page.wrinkles.level | options | {"options": ["flat", "light", "crumpled"], "weights": [45, 35, 20]} | flat, light, crumpled | How crumpled the sheet is. |
| page.folds.horizontal_p | range | {"fixed": 0.75} | 0 to 1 | Chance of a horizontal fold line across the sheet. |
| page.folds.vertical_p | range | {"fixed": 0.3} | 0 to 1 | Chance of a vertical fold line across the sheet. |
| page.bleed.p | range | depends on other settings | 0 to 1 | Chance that ink shows through from the back of the sheet; always, by default, for felt tips. |
| page.bleed.amount | range | depends on other settings | 0 to 1.5 | How strongly the back of the sheet shows through; higher values show more (felt tips soak into the paper more than a ballpoint does). |
| photo.surface | options | {"options": ["wood", "laminate", "counter", "cloth", "carpet", "painted"], "weights": [30, 20, 12, 15, 10, 13]} | wood, laminate, counter, cloth, carpet, painted | The surface the sheet is photographed on. |
| photo.clutter | options | {"fixed": false} | True, False | Whether loose objects such as pens and crumbs lie around the sheet. |
| photo.scale | range | {"range": [0.74, 0.88]} | 0.4 to 0.98 | How much of the photo the sheet fills; higher values bring the camera closer. |
| photo.rotation | range | {"range": [-6, 6]} | -30 to 30 | Tilt of the sheet in degrees within the photo. |
| photo.keystone | range | {"range": [0, 0.1]} | 0 to 0.3 | Perspective distortion from the camera not being square on; higher values skew more. |
| photo.phone_shadow_p | range | {"fixed": 0.35} | 0 to 1 | Chance that the phone casts a shadow across the sheet. |
| photo.white_balance | options | {"options": ["warm", "cool", "neutral"], "weights": [1, 1, 1]} | warm, cool, neutral | The colour cast of the photo. |
| photo.blur | range | {"range": [0.4, 1.1]} | 0 to 3 | Softness of the photo in pixels; higher values blur more. |
| photo.noise | range | {"range": [2, 6]} | 0 to 15 | Sensor noise in the photo; higher values are grainier. |
| photo.jpeg_quality | range | {"range": [55, 85]} | 20 to 100 | JPEG quality of the photo; lower values show more compression artefacts. |
<!-- catalogue:end -->
