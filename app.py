"""
app.py — Flask web app for the AI Assistant (Prompt Engineering project)

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000 in your browser.

Optional: set OPENAI_API_KEY as an environment variable to enable real
AI responses. Without it, the app runs in Demo Mode automatically.
"""

from flask import Flask, render_template, request, jsonify
import prompt_engine as engine

app = Flask(__name__)


@app.route("/")
def index():
    engine.init_feedback_log()
    api_connected = engine.get_client() is not None
    return render_template("index.html", functions=engine.PROMPTS, api_connected=api_connected)


@app.route("/api/generate", methods=["POST"])
def api_generate():
    data = request.get_json(force=True)
    function_key = data.get("function")
    variant_key = data.get("variant")
    user_input = (data.get("input") or "").strip()

    if function_key not in engine.PROMPTS:
        return jsonify({"error": "Unknown function."}), 400
    if variant_key not in engine.PROMPTS[function_key]["variants"]:
        return jsonify({"error": "Unknown prompt style."}), 400
    if not user_input:
        return jsonify({"error": "Please enter some input first."}), 400

    result = engine.generate(function_key, variant_key, user_input)
    return jsonify(result)


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    data = request.get_json(force=True)
    function_key = data.get("function")
    variant_label = data.get("variant_label", "")
    user_input = data.get("input", "")
    helpful = data.get("helpful")

    if helpful not in ("yes", "no"):
        return jsonify({"error": "helpful must be 'yes' or 'no'."}), 400

    engine.log_feedback(function_key, variant_label, user_input, helpful)
    return jsonify({"status": "logged"})


@app.route("/api/stats")
def api_stats():
    return jsonify(engine.read_feedback_summary())


if __name__ == "__main__":
    engine.init_feedback_log()
    app.run(debug=True)
