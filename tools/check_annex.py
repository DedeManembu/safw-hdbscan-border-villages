"""Compare the compiled village file with the annex of Decree No. 343 of 2025.
Needs pdftotext (Poppler). Run: python tools/check_annex.py decree.pdf data/Data_Desa_2025.csv"""
import re, subprocess, sys
import pandas as pd
pdf, csv = sys.argv[1:3]
text = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, check=True).stdout.decode("utf8", "replace")
ROW = re.compile(r"(?<!\d)(\d{10})(?!\d).*?\s" + r"(\d{1,3})\s+" * 6 + r"(\d{1,3}(?:[,.]\d{1,2})?)\s*(SANGAT TERTINGGAL|TERTINGGAL|BERKEMBANG|MAJU|MANDIRI)?")
annex = {m[1]: (*map(int, m.groups()[1:7]), float(m[8].replace(",", ".")), m[9]) for m in map(ROW.search, re.split(r"[\n\f]", text)) if m}
d = pd.read_csv(csv, skiprows=1, dtype=str).iloc[:, :18].dropna(subset=["KODE DESA"])
own = {r[7]: (*map(int, r[9:15]), float(r[15].replace(",", ".")), r[16]) for r in d.itertuples(index=False, name=None)}
districts = {c[:6] for c in own}
print("villages with scores in the annex:", len(annex)); print("villages in the compiled file:", len(own))
print("not found in the annex:", sum(c not in annex for c in own)); print("different score, total, or status:", sum(c in annex and annex[c] != v for c, v in own.items()))
print("annex villages of the same districts missing from the file:", sum(c[:6] in districts and c not in own for c in annex))
