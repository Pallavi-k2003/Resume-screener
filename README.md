# 📋 TalentLens — AI Resume Screener

Rank candidates against a job description using **semantic embeddings + cosine similarity**.
Built for recruiters. Beautiful UI included.

---

## 📁 Project Structure

```
resume-screener/
├── screener.py         ← Core AI engine (embeddings, similarity, keyword matching)
├── app.py              ← Flask web server (port 5001)
├── requirements.txt    ← Python dependencies
├── templates/
│   └── index.html      ← Recruiter UI
└── README.md
```

---

## 🚀 Step-by-Step Setup

### Step 1 — Create Virtual Environment
```bash
cd resume-screener
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### Step 2 — Install (Fast Option — no AI model, uses TF-IDF)
```bash
pip install flask pdfplumber python-docx
```

### Step 3 — Install (Full AI Option — sentence-transformers)
```bash
pip install flask pdfplumber python-docx sentence-transformers torch
```
> ⚠️ `torch` is large (~2 GB). First run downloads the `all-MiniLM-L6-v2` model (~90 MB).

### Step 4 — Run
```bash
python app.py
```
Open → **http://localhost:5001**

---

## 🧠 How It Works

### Scoring Formula
```
Final Score = (Semantic Similarity × 60%) 
            + (Keyword Match × 30%) 
            + (Experience Bonus × 10%)
```

### Semantic Similarity
- Uses `sentence-transformers` (`all-MiniLM-L6-v2`) to embed both the JD and resume
- Computes cosine similarity between embeddings
- Falls back to TF-IDF cosine similarity if transformers not installed

### Keyword Matching
- Extracts 50+ tech & soft skill keywords from both texts
- Calculates what % of JD keywords appear in the resume
- Shows matched ✅ and missing ❌ keywords per candidate

### Experience & Education
- Auto-detects years of experience from text patterns
- Detects education level (PhD / Masters / Bachelors / Diploma)

---

## 📊 Grade Scale

| Score | Grade | Verdict |
|-------|-------|---------|
| 80–100 | A | Strong Match ✅ |
| 65–79 | B | Good Match 👍 |
| 50–64 | C | Moderate Match ⚠️ |
| 35–49 | D | Weak Match ❌ |
| 0–34 | F | Poor Match 🚫 |

---

## 📄 Supported File Types
- **PDF** (via pdfplumber)
- **DOCX / DOC** (via python-docx)
- **TXT** (plain text)

---

## 🔧 Troubleshooting

**`torch` install is too slow?**
→ Use fast option (TF-IDF only) — still gives good results!

**PDF shows blank text?**
→ The PDF may be image-based (scanned). Use a text-based PDF.

**Port 5001 in use?**
→ Change port in `app.py`: `app.run(port=5002)`

**Model download stuck?**
→ First run downloads the AI model. Wait ~2 min with internet.
