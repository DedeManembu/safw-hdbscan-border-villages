"""Compare the DOI list of the article with the Crossref registry. Needs internet access.
Run: python tools/check_doi.py"""
import json, os, re, time, urllib.request, urllib.parse, difflib
L = json.load(open(os.path.join(os.path.dirname(__file__), "..", "references_doi.json"), encoding="utf8")); norm = lambda s: re.sub(r"[^a-z0-9]+", " ", re.sub(r"<[^>]+>", "", s).lower()).strip()
for n, doi, title in L:
    try:
        q = urllib.request.Request("https://api.crossref.org/works/" + urllib.parse.quote(doi), headers={"User-Agent": "reference-check/1.0"}); m = json.load(urllib.request.urlopen(q, timeout=30))["message"]
        t = " ".join([*(m.get("title") or [""]), *(m.get("subtitle") or [])]); r = difflib.SequenceMatcher(None, norm(t), norm(title)).ratio(); y = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        print(f"[{n}] {'OK   ' if r > .85 else 'CHECK'} {r:.2f} | {doi} | {t} | {(m.get('container-title') or [''])[0]} {y}, vol. {m.get('volume')}, no. {m.get('issue')}, pp. {m.get('page') or m.get('article-number')}")
    except Exception as e: print(f"[{n}] ERROR {doi}: {e}")
    time.sleep(.3)
