"""
Resume Screener — Core Engine
Uses sentence-transformers embeddings + cosine similarity to rank candidates.
Falls back to TF-IDF if transformers not available.
"""

import os
import re
import json
import math
from typing import List, Dict, Tuple

# ── PDF / DOCX text extraction ─────────────────────────────────────────────
try:
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# ── Embeddings (preferred) ─────────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    TRANSFORMER_AVAILABLE = True
    _model = None  # lazy load

    def get_model():
        global _model
        if _model is None:
            _model = SentenceTransformer("all-MiniLM-L6-v2")
        return _model

except ImportError:
    TRANSFORMER_AVAILABLE = False

# ══════════════════════════════════════════════════════════════════════════════
#  TEXT EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_text(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".pdf":
        if PDF_AVAILABLE:
            with pdfplumber.open(filepath) as pdf:
                return "\n".join(
                    page.extract_text() or "" for page in pdf.pages
                ).strip()
        return _read_raw(filepath)

    elif ext in (".docx", ".doc"):
        if DOCX_AVAILABLE:
            doc = DocxDocument(filepath)
            return "\n".join(p.text for p in doc.paragraphs).strip()
        return _read_raw(filepath)

    elif ext == ".txt":
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()

    return _read_raw(filepath)


def _read_raw(filepath: str) -> str:
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception:
        return ""


# ══════════════════════════════════════════════════════════════════════════════
#  SIMILARITY ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def cosine_similarity_tfidf(text_a: str, text_b: str) -> float:
    """TF-IDF cosine similarity fallback (no external deps)."""
    def tokenize(text):
        return re.findall(r"\b[a-z]{2,}\b", text.lower())

    def tf(tokens):
        freq = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1
        total = len(tokens) or 1
        return {k: v / total for k, v in freq.items()}

    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    vocab = set(tokens_a) | set(tokens_b)

    tf_a = tf(tokens_a)
    tf_b = tf(tokens_b)

    # Simple IDF (log(2 / (1 + df)))
    def idf(word):
        df = (1 if word in tf_a else 0) + (1 if word in tf_b else 0)
        return math.log(2 / df) if df else 0

    vec_a = {w: tf_a.get(w, 0) * idf(w) for w in vocab}
    vec_b = {w: tf_b.get(w, 0) * idf(w) for w in vocab}

    dot = sum(vec_a[w] * vec_b[w] for w in vocab)
    norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_similarity(text_a: str, text_b: str) -> Tuple[float, str]:
    """Returns (score 0-1, method_used)."""
    if TRANSFORMER_AVAILABLE:
        model = get_model()
        emb_a = model.encode(text_a, convert_to_tensor=True)
        emb_b = model.encode(text_b, convert_to_tensor=True)
        score = float(util.cos_sim(emb_a, emb_b)[0][0])
        return max(0.0, min(1.0, score)), "transformer"
    else:
        score = cosine_similarity_tfidf(text_a, text_b)
        return max(0.0, min(1.0, score)), "tfidf"


# ══════════════════════════════════════════════════════════════════════════════
#  KEYWORD ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

SKILL_PATTERNS = [
    r"\bpython\b", r"\bjava\b", r"\bjavascript\b", r"\btypescript\b",
    r"\bc\+\+\b", r"\bc#\b", r"\bgo\b", r"\brust\b", r"\bkotlin\b",
    r"\bswift\b", r"\bphp\b", r"\bruby\b", r"\bscala\b", r"\br\b",
    r"\bsql\b", r"\bmysql\b", r"\bpostgres\b", r"\bmongodb\b", r"\bredis\b",
    r"\bdocker\b", r"\bkubernetes\b", r"\baws\b", r"\bazure\b", r"\bgcp\b",
    r"\breact\b", r"\bangular\b", r"\bvue\b", r"\bnext\.?js\b", r"\bnode\b",
    r"\bdjango\b", r"\bflask\b", r"\bfastapi\b", r"\bspring\b",
    r"\bmachine learning\b", r"\bdeep learning\b", r"\bai\b", r"\bnlp\b",
    r"\bdata science\b", r"\bpandas\b", r"\bnumpy\b", r"\btensorflow\b",
    r"\bpytorch\b", r"\bscikit\b", r"\bmlops\b",
    r"\bagile\b", r"\bscrum\b", r"\bgit\b", r"\bci/cd\b", r"\bdevops\b",
    r"\brest api\b", r"\bgraphql\b", r"\bmicroservices\b",
    r"\blinux\b", r"\bbash\b", r"\bterraform\b", r"\bansible\b",
    r"\bfigma\b", r"\bux\b", r"\bui\b", r"\bproduct management\b",
    r"\bcommunication\b", r"\bleadership\b", r"\bteamwork\b",
]


def extract_keywords(text: str) -> List[str]:
    text_lower = text.lower()
    found = []
    for pattern in SKILL_PATTERNS:
        if re.search(pattern, text_lower):
            # Clean up pattern to readable keyword
            kw = pattern.replace(r"\b", "").replace("\\", "").replace(".", "").strip()
            found.append(kw)
    return list(dict.fromkeys(found))  # deduplicate preserving order


def keyword_match(jd_text: str, resume_text: str) -> Dict:
    jd_keywords = set(extract_keywords(jd_text))
    resume_keywords = set(extract_keywords(resume_text))
    matched = jd_keywords & resume_keywords
    missing = jd_keywords - resume_keywords
    extra = resume_keywords - jd_keywords
    match_pct = len(matched) / len(jd_keywords) * 100 if jd_keywords else 0
    return {
        "matched": sorted(matched),
        "missing": sorted(missing),
        "extra": sorted(extra),
        "match_pct": round(match_pct, 1),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  EXPERIENCE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_experience_years(text: str) -> int:
    patterns = [
        r"(\d+)\+?\s*years?\s+of\s+experience",
        r"(\d+)\+?\s*years?\s+experience",
        r"experience\s+of\s+(\d+)\+?\s*years?",
        r"(\d+)\+?\s*yrs?\s+exp",
    ]
    for p in patterns:
        m = re.search(p, text.lower())
        if m:
            return int(m.group(1))

    # Count year ranges like 2019-2023
    ranges = re.findall(r"(20\d\d|19\d\d)\s*[-–]\s*(20\d\d|present|current)", text.lower())
    total = 0
    for start, end in ranges:
        try:
            s = int(start)
            e = 2025 if end in ("present", "current") else int(end)
            total += max(0, e - s)
        except Exception:
            pass
    return min(total, 30)  # cap at 30


def extract_education(text: str) -> str:
    text_lower = text.lower()
    if any(w in text_lower for w in ["phd", "ph.d", "doctorate", "doctor of"]):
        return "PhD"
    if any(w in text_lower for w in ["master", "m.s.", "m.tech", "mba", "m.e."]):
        return "Masters"
    if any(w in text_lower for w in ["bachelor", "b.s.", "b.tech", "b.e.", "b.sc", "undergraduate"]):
        return "Bachelors"
    if any(w in text_lower for w in ["diploma", "associate"]):
        return "Diploma"
    return "Not specified"


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN SCREENER
# ══════════════════════════════════════════════════════════════════════════════

def score_resume(jd_text: str, resume_text: str, filename: str) -> Dict:
    sim_score, method = compute_similarity(jd_text, resume_text)
    kw = keyword_match(jd_text, resume_text)
    exp_years = extract_experience_years(resume_text)
    education = extract_education(resume_text)

    # Weighted final score
    # 60% semantic similarity + 30% keyword match + 10% experience bonus
    exp_bonus = min(exp_years / 10, 1.0)  # caps at 10 years = 1.0
    final_score = (sim_score * 0.60) + (kw["match_pct"] / 100 * 0.30) + (exp_bonus * 0.10)
    final_score = round(min(final_score, 1.0) * 100, 1)

    # Grade
    if final_score >= 80:
        grade, verdict = "A", "Strong Match ✅"
    elif final_score >= 65:
        grade, verdict = "B", "Good Match 👍"
    elif final_score >= 50:
        grade, verdict = "C", "Moderate Match ⚠️"
    elif final_score >= 35:
        grade, verdict = "D", "Weak Match ❌"
    else:
        grade, verdict = "F", "Poor Match 🚫"

    return {
        "filename": os.path.basename(filename),
        "score": final_score,
        "grade": grade,
        "verdict": verdict,
        "similarity": round(sim_score * 100, 1),
        "keyword_match_pct": kw["match_pct"],
        "matched_keywords": kw["matched"],
        "missing_keywords": kw["missing"],
        "extra_keywords": kw["extra"],
        "experience_years": exp_years,
        "education": education,
        "method": method,
    }


def rank_resumes(jd_text: str, resume_files: List[Tuple[str, str]]) -> List[Dict]:
    """
    resume_files: list of (filepath, extracted_text) tuples
    Returns ranked list of scored results.
    """
    results = []
    for filepath, text in resume_files:
        if not text.strip():
            continue
        result = score_resume(jd_text, text, filepath)
        results.append(result)

    results.sort(key=lambda x: x["score"], reverse=True)

    for i, r in enumerate(results):
        r["rank"] = i + 1

    return results
