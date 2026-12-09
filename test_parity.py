"""Pastikan klasifikator.py menghasilkan keluaran sama dengan sklearn (parity_cases.json dari Colab)."""
import json
from klasifikator import Klasifikator

k = Klasifikator("model.json")
cases = json.load(open("parity_cases.json", encoding="utf-8"))
salah = 0
for c in cases:
    r = k.predict(c["text"])
    if r["label"] != c["label"] or abs(r["confidence"] - c["prob"]) > 1e-4:
        salah += 1
        print("BEDA:", c["text"][:70], c["label"], round(c["prob"], 4), "->", r["label"], round(r["confidence"], 4))
print(f"Tidak cocok: {salah} dari {len(cases)}")
