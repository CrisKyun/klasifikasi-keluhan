"""Inferensi model klasifikasi keluhan dari model.json (tanpa scikit-learn)."""
import json
import math
import re
from pathlib import Path

MAX_CHARS = 500  # sama dengan batas keluhan_awal di sistem rekam medis


class Klasifikator:
    def __init__(self, path="model.json"):
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        self.classes = m["classes"]
        self.threshold = m["threshold"]
        self.vocab = m["vocabulary"]
        self.idf = m["idf"]
        self.coef = m["coef"]
        self.intercept = m["intercept"]
        self.slang = m["slang"]
        self.stop = set(m["stopwords"])
        self.version = m.get("version", "-")
        self.inv_vocab = None  # dibuat saat dibutuhkan

    def _tokens(self, text):
        t = re.sub(r"[^a-z0-9\s]", " ", str(text)[:MAX_CHARS].lower())
        toks = [self.slang.get(w, w) for w in t.split()]
        toks = [w for w in toks if w not in self.stop]
        return [w for w in toks if len(w) >= 2]

    def predict(self, text):
        toks = self._tokens(text)
        feats = toks + [toks[i] + " " + toks[i + 1] for i in range(len(toks) - 1)]
        counts = {}
        for f in feats:
            if f in self.vocab:
                counts[f] = counts.get(f, 0) + 1
        if not counts:  # tidak ada satu pun kata yang dikenal model
            return {"label": None, "confidence": 0.0, "probs": {}, "needs_review": True,
                    "reason": "unknown", "top_terms": []}

        vals = {self.vocab[f]: (1 + math.log(c)) * self.idf[self.vocab[f]] for f, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vals.values())) or 1.0
        logits = [self.intercept[k] + sum(self.coef[k][i] * v / norm for i, v in vals.items())
                  for k in range(len(self.classes))]
        mx = max(logits)
        ex = [math.exp(z - mx) for z in logits]
        s = sum(ex)
        probs = [e / s for e in ex]
        k = max(range(len(probs)), key=probs.__getitem__)

        # kata yang paling mendorong kategori terpilih
        contrib = sorted(((self.coef[k][i] * v / norm, i) for i, v in vals.items()), reverse=True)[:5]
        if self.inv_vocab is None:
            self.inv_vocab = {i: t for t, i in self.vocab.items()}
        top_terms = [(self.inv_vocab[i], round(c, 3)) for c, i in contrib if c > 0]

        return {
            "label": self.classes[k],
            "confidence": probs[k],
            "probs": dict(zip(self.classes, probs)),
            "needs_review": probs[k] < self.threshold,
            "reason": "low_confidence" if probs[k] < self.threshold else "ok",
            "top_terms": top_terms,
        }
