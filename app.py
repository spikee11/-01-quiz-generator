import os
import json
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, Response
from werkzeug.utils import secure_filename
from quiz_engine import QuizGenerator

app = Flask(__name__)
app.secret_key = "quiz_generator_secret_key_antigravity"
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
ALLOWED_EXTENSIONS = {"pdf", "docx", "doc", "txt", "md"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

quiz_engine = QuizGenerator()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    if "document" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["document"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Allowed formats: PDF, DOCX, TXT, MD"}), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    num_questions = int(request.form.get("num_questions", 5))
    difficulty = request.form.get("difficulty", "Medium")
    topic_focus = request.form.get("topic_focus", "").strip()

    try:
        doc_text = quiz_engine.extract_text(file_path)
        quiz_data = quiz_engine.generate_quiz(
            document_text=doc_text,
            num_questions=num_questions,
            difficulty=difficulty,
            topic_focus=topic_focus
        )
        session["current_quiz"] = quiz_data
        session["doc_name"] = filename
        session["quiz_settings"] = {
            "num_questions": num_questions,
            "difficulty": difficulty,
            "topic_focus": topic_focus
        }
        return jsonify({"success": True, "count": len(quiz_data), "redirect": url_for("take_quiz")})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/quiz")
def take_quiz():
    quiz_data = session.get("current_quiz")
    if not quiz_data:
        return redirect(url_for("index"))
    return render_template("quiz.html", quiz=quiz_data, doc_name=session.get("doc_name", "Document"))


@app.route("/submit-quiz", methods=["POST"])
def submit_quiz():
    quiz_data = session.get("current_quiz", [])
    if not quiz_data:
        return redirect(url_for("index"))

    user_answers = request.form.to_dict()
    total = len(quiz_data)
    correct_count = 0
    results = []

    for item in quiz_data:
        qid = str(item.get("id"))
        chosen = user_answers.get(f"q_{qid}")
        correct = item.get("correct_answer")
        is_correct = (chosen == correct)
        if is_correct:
            correct_count += 1
        results.append({
            "id": qid,
            "question": item.get("question"),
            "options": item.get("options", {}),
            "user_choice": chosen,
            "correct_answer": correct,
            "is_correct": is_correct,
            "explanation": item.get("explanation", "")
        })

    score_pct = round((correct_count / total * 100) if total > 0 else 0, 1)
    session["results"] = {
        "total": total,
        "correct": correct_count,
        "score_pct": score_pct,
        "details": results
    }
    return render_template("result.html", results=session["results"], doc_name=session.get("doc_name", "Document"))


@app.route("/export/json")
def export_json():
    quiz_data = session.get("current_quiz")
    if not quiz_data:
        return redirect(url_for("index"))
    return Response(
        json.dumps(quiz_data, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment;filename=quiz_assessment.json"}
    )


if __name__ == "__main__":
    print("Starting 01-Quiz Generator on http://localhost:5001")
    app.run(host="0.0.0.0", port=5001, debug=True)
