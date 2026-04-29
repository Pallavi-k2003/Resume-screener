"""
Resume Screener — Flask Web Server
"""

import os
import json
import tempfile
from flask import Flask, render_template, request, jsonify
from screener import extract_text, rank_resumes, TRANSFORMER_AVAILABLE, PDF_AVAILABLE, DOCX_AVAILABLE

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max per file

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt"}


def allowed_file(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html",
                           transformer=TRANSFORMER_AVAILABLE,
                           pdf=PDF_AVAILABLE,
                           docx=DOCX_AVAILABLE)


@app.route("/status")
def status():
    return jsonify({
        "transformer": TRANSFORMER_AVAILABLE,
        "pdf": PDF_AVAILABLE,
        "docx": DOCX_AVAILABLE,
    })


@app.route("/screen", methods=["POST"])
def screen():
    jd_text = request.form.get("jd_text", "").strip()
    if not jd_text:
        return jsonify({"error": "Job description is required."}), 400

    files = request.files.getlist("resumes")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "Please upload at least one resume."}), 400

    resume_data = []
    errors = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for f in files:
            if f.filename == "":
                continue
            if not allowed_file(f.filename):
                errors.append(f"{f.filename}: unsupported format (use PDF, DOCX, TXT)")
                continue
            try:
                filepath = os.path.join(tmpdir, f.filename)
                f.save(filepath)
                text = extract_text(filepath)
                if text:
                    resume_data.append((f.filename, text))
                else:
                    errors.append(f"{f.filename}: could not extract text")
            except Exception as e:
                errors.append(f"{f.filename}: {str(e)}")

        if not resume_data:
            return jsonify({"error": "No readable resumes found.", "details": errors}), 400

        results = rank_resumes(jd_text, resume_data)

    return jsonify({
        "results": results,
        "total": len(results),
        "errors": errors,
    })


if __name__ == "__main__":
    print("\n📋 Resume Screener")
    print("=" * 40)
    print("Open: http://localhost:5001")
    print("Press Ctrl+C to stop\n")
    app.run(debug=False, port=5001)
