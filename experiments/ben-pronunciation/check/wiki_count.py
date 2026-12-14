"""How many English Wikipedia articles carry a pronunciation template, and how many of those are people or places.

Lists every article (namespace 0) that transcludes {{IPAc-en}} (English reading) and {{IPA}} (reading in a
named language) through the MediaWiki API, then classifies a random sample per template through Wikidata:
person = instance of human (Q5); place = has a coordinate location (P625). Totals are exact; the person/place
shares are sample estimates with a 95% interval.

  python3 wiki_count.py --sample 1500 --out wiki_count.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.parse
import urllib.request

UA = "halo-pronunciation-check/0.1 (ben@benjuntilla.com)"
API = "https://en.wikipedia.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"


def _get(url: str, params: dict[str, str], accept: str = "application/json") -> dict:
    req = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers={"User-Agent": UA, "Accept": accept})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def transcluding_titles(template: str) -> list[str]:
    titles: list[str] = []
    params = {"action": "query", "list": "embeddedin", "eititle": template, "einamespace": "0",
              "eilimit": "500", "format": "json", "formatversion": "2"}
    while True:
        data = _get(API, params)
        titles += [p["title"] for p in data["query"]["embeddedin"]]
        if "continue" not in data:
            return titles
        params.update(data["continue"])


def wikidata_ids(titles: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for i in range(0, len(titles), 50):
        data = _get(API, {"action": "query", "titles": "|".join(titles[i : i + 50]), "prop": "pageprops",
                          "ppprop": "wikibase_item", "redirects": "1", "format": "json", "formatversion": "2"})
        for page in data["query"]["pages"]:
            qid = page.get("pageprops", {}).get("wikibase_item")
            if qid:
                out[page["title"]] = qid
    return out


def classify(qids: list[str]) -> dict[str, tuple[bool, bool]]:
    out: dict[str, tuple[bool, bool]] = {}
    for i in range(0, len(qids), 200):
        values = " ".join(f"wd:{q}" for q in qids[i : i + 200])
        query = (f"SELECT ?i ?human ?place WHERE {{ VALUES ?i {{ {values} }} "
                 f"BIND(EXISTS {{ ?i wdt:P31 wd:Q5 }} AS ?human) BIND(EXISTS {{ ?i wdt:P625 ?c }} AS ?place) }}")
        data = _get(SPARQL, {"query": query}, accept="application/sparql-results+json")
        for b in data["results"]["bindings"]:
            out[b["i"]["value"].rsplit("/", 1)[-1]] = (b["human"]["value"] == "true", b["place"]["value"] == "true")
    return out


def share(k: int, n: int) -> tuple[float, float, float]:
    p = k / n
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    return p, max(0.0, p - half), min(1.0, p + half)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="wiki_count.json")
    args = ap.parse_args()

    report: dict = {}
    sets: dict[str, set[str]] = {}
    for template in ("Template:IPAc-en", "Template:IPA"):
        titles = transcluding_titles(template)
        sets[template] = set(titles)
        sample = random.Random(args.seed).sample(titles, min(args.sample, len(titles)))
        qids = wikidata_ids(sample)
        cls = classify(list(qids.values()))
        n = len(qids)
        humans = sum(cls.get(q, (False, False))[0] for q in qids.values())
        places = sum(cls.get(q, (False, False))[1] for q in qids.values())
        ph, pl = share(humans, n), share(places, n)
        report[template] = {
            "articles": len(titles), "sampled_with_qid": n,
            "person_share": ph, "place_share": pl,
            "est_people": round(ph[0] * len(titles)), "est_places": round(pl[0] * len(titles)),
        }
        print(f"{template}: {len(titles)} articles | person {100*ph[0]:.1f}% [{100*ph[1]:.1f}, {100*ph[2]:.1f}] "
              f"≈ {report[template]['est_people']} | place {100*pl[0]:.1f}% [{100*pl[1]:.1f}, {100*pl[2]:.1f}] "
              f"≈ {report[template]['est_places']}")
    both = sets["Template:IPAc-en"] & sets["Template:IPA"]
    report["articles_with_both"] = len(both)
    print(f"articles with both templates (English + native reading): {len(both)}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
