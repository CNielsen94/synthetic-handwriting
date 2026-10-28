"""Build synthetic_handwriting/examples/santa/data/names.csv from Wikidata (CC0).

    uv run python scripts/fetch_names.py

For each letter language: people with citizenship of that language's countries,
born from BORN_FROM on, grouped by their given name (P735). The count of people
is the name's weight, so common names are drawn more often; the name item's
class gives its gender. The name is the item's label in the letter's language,
kept only if it is written in that language's script. Queried through QLever
(qlever.dev), which runs these aggregations without the 60 s WDQS timeout.
"""
import csv
import os
import re
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from synthetic_handwriting.fonts import char_script  # noqa: E402

ENDPOINT = "https://qlever.dev/api/wikidata"
OUT = os.path.join(os.path.dirname(__file__), "..", "synthetic_handwriting", "examples", "santa", "data", "names.csv")
BORN_FROM = [1985, 1970, 1950]          # younger generation first; widen if a language is thin
MIN_NAMES = 150

# language: (label language(s), script, citizenship countries)
LANGS = {
    "en": (["en"], "latin", ["Q30", "Q145", "Q408", "Q16", "Q27", "Q664"]),
    "da": (["da"], "latin", ["Q756617", "Q35"]),
    "de": (["de"], "latin", ["Q183", "Q40", "Q39"]),
    "fr": (["fr"], "latin", ["Q142", "Q31"]),
    "es": (["es"], "latin", ["Q29", "Q96", "Q414", "Q739", "Q298"]),
    "sv": (["sv"], "latin", ["Q34"]),
    "nl": (["nl"], "latin", ["Q29999", "Q55"]),
    "pl": (["pl"], "latin", ["Q36"]),
    "ru": (["ru"], "cyrillic", ["Q159"]),
    "el": (["el"], "greek", ["Q41"]),
    "zh": (["zh-hans", "zh-cn", "zh"], "han", ["Q148"]),
    "ja": (["ja"], "japanese", ["Q17"]),
    "ko": (["ko"], "hangul", ["Q884"]),
    "ar": (["ar"], "arabic", ["Q851", "Q79", "Q1028", "Q810", "Q796", "Q878", "Q822", "Q858", "Q262", "Q948"]),
    "he": (["he"], "hebrew", ["Q801"]),
    "hi": (["hi"], "devanagari", ["Q668"]),
    "th": (["th"], "thai", ["Q869"]),
    "vi": (["vi"], "latin", ["Q881"]),
}
GENDER = {"Q12308941": "m", "Q11879590": "f", "Q3409032": "u"}

QUERY = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?label ?type (COUNT(DISTINCT ?p) AS ?n) WHERE {
  VALUES ?country { %s }
  ?p wdt:P27 ?country .
  ?p wdt:P569 ?born . FILTER(YEAR(?born) >= %d)
  ?p wdt:P735 ?name .
  ?name wdt:P31 ?type . VALUES ?type { wd:Q12308941 wd:Q11879590 wd:Q3409032 }
  ?name rdfs:label ?label . FILTER(LANG(?label) = "%s")
}
GROUP BY ?label ?type"""


def run(query):
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query})
    req = urllib.request.Request(url, headers={"Accept": "text/csv", "User-Agent": "synthetic-handwriting/0.1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return list(csv.DictReader(r.read().decode("utf-8").splitlines()))
        except Exception as e:
            print(f"  retry after {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("query failed")


def clean(label, script, lang):
    name = re.sub(r"\s*\(.*?\)\s*", "", label).split("/")[0].strip()
    if not name or any(ch.isdigit() for ch in name):
        return None
    letters = [ch for ch in name if ch.isalpha()]
    want = {"japanese": {"han", "kana"}}.get(script, {script})
    if not letters or any(char_script(ch) not in want for ch in letters):
        return None
    if lang == "zh" and len(name) > 2:      # longer ones are mostly transliterated foreign names
        return None
    if script == "latin" and (len(name) < 2 or not name[0].isupper()):
        return None
    return name


def fetch(lang):
    label_langs, script, countries = LANGS[lang]
    values = " ".join(f"wd:{c}" for c in countries)
    for born in BORN_FROM:
        weights = {}
        for ll in label_langs:
            for row in run(QUERY % (values, born, ll)):
                name = clean(row["label"], script, lang)
                gender = GENDER.get(row["type"].rsplit("/", 1)[-1])
                if name and gender:
                    key = (name, gender)
                    weights[key] = max(weights.get(key, 0), int(row["n"]))
            if weights:
                break                           # first label language that has data wins
        if len(weights) >= MIN_NAMES or born == BORN_FROM[-1]:
            return born, weights


def main():
    rows = []
    for lang in LANGS:
        born, weights = fetch(lang)
        genders = {g: sum(1 for (_, gg) in weights if gg == g) for g in "mfu"}
        print(f"{lang}: {len(weights)} names (born >= {born}) {genders}", file=sys.stderr)
        for (name, gender), n in sorted(weights.items(), key=lambda kv: -kv[1]):
            rows.append({"language": lang, "name": name, "gender": gender, "weight": n,
                         "source": f"wikidata:born>={born}"})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["language", "name", "gender", "weight", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
