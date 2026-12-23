import json, re
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Patch PyTorch's torch.classes.__path__ so Streamlit's local source watcher doesn't raise RuntimeError
if hasattr(torch, "classes"):
    try:
        torch.classes.__path__ = []
    except Exception:
        pass


CRISIS_RE = re.compile(
    r"(kill(ing)? myself|end(ing)? my (own )?life|want(ed)? to die|wanna die|don'?t want to (be here|live|exist)|"
    r"suicid\w*|better off dead|no reason to live|take my own life|end it all|hurt(ing)? myself|self[- ]?harm|"
    r"can'?t go on|not worth living)", re.I)
NEGATED_RE = re.compile(r"\b(not|never|no longer|isn'?t|am not|i'?m not|wasn'?t)\s+(feeling\s+|really\s+)?suicid", re.I)

LEVELS = [(15, "LOW"), (40, "MILD"), (65, "MODERATE"), (101, "HIGH")]
HELPLINES = ("If you are in immediate danger, call your local emergency number. "
             "India: Tele-MANAS 14416 / 1800-891-4416. US: call or text 988. UK & ROI: Samaritans 116 123.")
ADVICE = {
    "LOW": "No strong signs of distress detected. Keep up healthy routines and check in with yourself regularly.",
    "MILD": "Some signs of stress or low mood. Try relaxation, sleep hygiene and talking to someone you trust.",
    "MODERATE": "Signs of significant distress. Consider speaking with a counsellor or doctor soon.",
    "HIGH": "You may be going through a very hard time. Please reach out to a mental health professional or someone you trust right now. " + HELPLINES,
}

class MentalHealthScreener:
    def __init__(self, model_dir="mh_model", device=None):
        self.cfg = json.load(open(f"{model_dir}/screener_config.json"))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        n = len(self.cfg["id2label"])
        self.labels = [self.cfg["id2label"][str(i)] for i in range(n)]
        self.sev = np.array([self.cfg["severity"][l] for l in self.labels], dtype=float)

    @torch.no_grad()
    def predict_proba(self, texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(list(texts[i:i + bs]), truncation=True, max_length=self.cfg["max_len"],
                           padding=True, return_tensors="pt").to(self.device)
            lg = self.model(**enc).logits / self.cfg["temperature"]
            out.append(torch.softmax(lg, -1).cpu().numpy())
        return np.vstack(out)

    def _risk_level(self, score):
        return next(name for cap, name in LEVELS if score < cap)

    def assess_from_probs(self, text, p):
        top = int(p.argmax()); conf = float(p[top])
        score = float(100 * (p * self.sev).sum() / self.sev.max())
        flags = []
        crisis = bool(CRISIS_RE.search(text)) and not NEGATED_RE.search(text)
        p_sui = float(p[self.labels.index("Suicidal")])
        if crisis: flags.append("crisis-language rule")
        if p_sui >= self.cfg["suicidal_threshold"]: flags.append("suicidal-probability threshold")
        level = self._risk_level(score)
        if flags:
            level, score = "HIGH", max(score, 65.0)
        uncertain = conf < self.cfg["confidence_threshold"] and not flags
        if len(text.split()) < 4:
            flags.append("very short text, low reliability")
        return {"text": text, "label": "Uncertain" if uncertain else self.labels[top],
                "top_guess": self.labels[top], "confidence": round(conf, 3),
                "risk_score": round(score, 1), "risk_level": level, "flags": flags,
                "advice": ADVICE[level] if not uncertain else
                          "Not enough signal to classify confidently. Sharing a bit more about how you feel may help.",
                "probs": {l: round(float(x), 3) for l, x in zip(self.labels, p)}}

    def assess(self, text):
        return self.assess_from_probs(text, self.predict_proba([text])[0])

    def assess_many(self, texts):
        P = self.predict_proba(texts)
        return [self.assess_from_probs(t, p) for t, p in zip(texts, P)]

    def timeline(self, texts, alpha=0.6):
        P = self.predict_proba(texts); smooth = []; prev = None
        for p in P:
            prev = p if prev is None else alpha * p + (1 - alpha) * prev
            smooth.append(prev.copy())
        rows = []
        for i, (t, p, s) in enumerate(zip(texts, P, smooth), 1):
            a = self.assess_from_probs(t, p)
            sm = float(100 * (s * self.sev).sum() / self.sev.max())
            rows.append({"day": i, "text": t, "day_label": a["label"], "day_risk": a["risk_score"],
                         "smoothed_risk": round(sm, 1), "flags": a["flags"]})
        sm_scores = [r["smoothed_risk"] for r in rows]
        alert = None
        if any("crisis-language rule" in r["flags"] or "suicidal-probability threshold" in r["flags"] for r in rows[-3:]):
            alert = "HIGH: crisis signals in recent days. " + HELPLINES
        elif len(sm_scores) >= 3 and all(x >= 40 for x in sm_scores[-3:]):
            alert = "SUSTAINED: elevated distress for 3+ days. Consider speaking with a professional."
        elif len(sm_scores) >= 4 and np.polyfit(range(len(sm_scores[-4:])), sm_scores[-4:], 1)[0] > 8:
            alert = "RISING: distress trending upward. Check in with someone you trust."
        return rows, alert
