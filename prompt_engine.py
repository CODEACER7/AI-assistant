"""
prompt_engine.py
=================
Shared logic for the AI Assistant: prompt templates, response
generation (API mode or Demo mode), and feedback logging.
Used by app.py (the Flask web app).
"""

import os
import csv
from datetime import datetime

FEEDBACK_LOG = os.path.join(os.path.dirname(__file__), "data", "feedback_log.csv")

# ---------------------------------------------------------------
# Prompt design — 3 functions x 3 prompt styles each, varying
# length/specificity, tone/style, and complexity/context.
# ---------------------------------------------------------------
PROMPTS = {
    "qa": {
        "label": "Answer a Question",
        "input_label": "Your question",
        "input_type": "text",
        "placeholder": "e.g. What is the capital of France?",
        "variants": {
            "1": {"label": "Short & direct",
                  "template": "Answer briefly and factually: {input}"},
            "2": {"label": "Explanatory & contextual",
                  "template": ("You are a knowledgeable teacher. Explain the answer to the "
                               "following question in 2-3 sentences, including one piece of "
                               "relevant context or significance: {input}")},
            "3": {"label": "Structured multi-fact",
                  "template": ("Provide the answer to this question, then list three "
                               "additional related facts as bullet points. Question: {input}")},
        },
    },
    "summarize": {
        "label": "Summarize Text",
        "input_label": "Paste your text",
        "input_type": "textarea",
        "placeholder": "Paste an article, paragraph, or document here...",
        "variants": {
            "1": {"label": "One-line gist",
                  "template": "Summarize the following text in a single sentence:\n\n{input}"},
            "2": {"label": "Key points (bulleted)",
                  "template": ("Read the following text and extract the 3-5 main points as "
                               "a bulleted list, in plain everyday language:\n\n{input}")},
            "3": {"label": "Executive overview",
                  "template": ("Act as an analyst preparing a briefing. Write a short "
                               "executive overview (max 100 words) of the following text, "
                               "highlighting its purpose and key takeaway:\n\n{input}")},
        },
    },
    "creative": {
        "label": "Generate Creative Content",
        "input_label": "Topic or idea",
        "input_type": "text",
        "placeholder": "e.g. a robot who learns to paint",
        "variants": {
            "1": {"label": "Short story",
                  "template": "Write a short, imaginative story (150-200 words) based on this idea: {input}"},
            "2": {"label": "Poem",
                  "template": "Write a short, evocative poem (4-8 lines) inspired by: {input}"},
            "3": {"label": "Brainstormed concept",
                  "template": ("Generate one original creative concept/premise based on: "
                               "{input}. Include a one-line hook and a short description of "
                               "the central conflict or theme.")},
        },
    },
}


def get_client():
    """Return an OpenAI client if a key is configured, else None."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=api_key)
    except ImportError:
        return None


def call_ai(prompt_text, client):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt_text}],
        max_tokens=400,
    )
    return response.choices[0].message.content.strip()


def demo_response(function_key, variant_label, user_input):
    """Local fallback so the whole app is testable without an API key."""
    if function_key == "qa":
        body = (f"This is a placeholder answer for: \"{user_input}\". "
                f"In API mode, this prompt style would return a real "
                f"factual answer from the AI model.")
    elif function_key == "summarize":
        preview = user_input.strip().replace("\n", " ")[:60]
        body = (f"Placeholder summary of text starting with: \"{preview}...\". "
                f"In API mode, this would be a real {variant_label.lower()}.")
    else:
        body = (f"Once upon a placeholder, inspired by \"{user_input}\", an "
                f"AI-generated {variant_label.lower()} would appear here. "
                f"Connect an API key to generate real creative content.")
    return f"[DEMO MODE — {variant_label}]\n{body}"


def generate(function_key, variant_key, user_input):
    """Build the prompt, call the AI (or demo fallback), return everything the UI needs."""
    func = PROMPTS[function_key]
    variant = func["variants"][variant_key]
    prompt_text = variant["template"].format(input=user_input)

    client = get_client()
    mode = "api" if client else "demo"

    if client:
        try:
            response_text = call_ai(prompt_text, client)
        except Exception as e:
            response_text = demo_response(function_key, variant["label"], user_input)
            response_text = f"(API call failed: {e}. Showing demo response instead.)\n\n" + response_text
            mode = "demo"
    else:
        response_text = demo_response(function_key, variant["label"], user_input)

    return {
        "prompt_used": prompt_text,
        "response": response_text,
        "mode": mode,
        "variant_label": variant["label"],
    }


def init_feedback_log():
    os.makedirs(os.path.dirname(FEEDBACK_LOG), exist_ok=True)
    if not os.path.exists(FEEDBACK_LOG):
        with open(FEEDBACK_LOG, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "function", "prompt_variant", "user_input", "helpful"])


def log_feedback(function_key, variant_label, user_input, helpful):
    init_feedback_log()
    with open(FEEDBACK_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            function_key, variant_label,
            (user_input or "").replace("\n", " ")[:80],
            helpful,
        ])


def read_feedback_summary():
    """Return aggregated helpful/not-helpful counts per function, for the stats view."""
    init_feedback_log()
    summary = {}
    with open(FEEDBACK_LOG, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row["function"]
            summary.setdefault(key, {"yes": 0, "no": 0})
            if row["helpful"] in ("yes", "no"):
                summary[key][row["helpful"]] += 1
    return summary
