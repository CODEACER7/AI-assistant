"""
prompt_engine.py
=================
Shared logic for the AI Assistant: prompt templates,
Google Gemini response generation, and feedback logging.
"""

import os
import csv
from datetime import datetime
from dotenv import load_dotenv
from google import genai

load_dotenv()

FEEDBACK_LOG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "feedback_log.csv"
)

# ---------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------

PROMPTS = {
    "qa": {
        "label": "Answer a Question",
        "input_label": "Your question",
        "input_type": "text",
        "placeholder": "e.g. What is the capital of France?",
        "variants": {
            "1": {
                "label": "Short & direct",
                "template": "Answer briefly and factually:\n\n{input}"
            },
            "2": {
                "label": "Explanatory & contextual",
                "template": (
                    "You are a knowledgeable teacher.\n"
                    "Explain the answer in 2-3 sentences.\n"
                    "Include one useful real-world context.\n\n"
                    "{input}"
                )
            },
            "3": {
                "label": "Structured multi-fact",
                "template": (
                    "Answer the question.\n"
                    "Then provide three related facts as bullet points.\n\n"
                    "Question:\n{input}"
                )
            }
        }
    },

    "summarize": {
        "label": "Summarize Text",
        "input_label": "Paste your text",
        "input_type": "textarea",
        "placeholder": "Paste text here...",
        "variants": {
            "1": {
                "label": "One-line gist",
                "template":
                "Summarize this text in one sentence:\n\n{input}"
            },
            "2": {
                "label": "Key points (bulleted)",
                "template":
                "Extract the 3-5 key points as bullet points:\n\n{input}"
            },
            "3": {
                "label": "Executive overview",
                "template":
                (
                    "Write an executive summary in under 100 words.\n\n"
                    "{input}"
                )
            }
        }
    },

    "creative": {
        "label": "Generate Creative Content",
        "input_label": "Topic or Idea",
        "input_type": "text",
        "placeholder": "Example: A robot learning music",
        "variants": {
            "1": {
                "label": "Short story",
                "template":
                "Write a 150-200 word short story about:\n\n{input}"
            },
            "2": {
                "label": "Poem",
                "template":
                "Write a creative 6-line poem about:\n\n{input}"
            },
            "3": {
                "label": "Brainstormed concept",
                "template":
                (
                    "Generate one original creative concept.\n"
                    "Include:\n"
                    "- One-line hook\n"
                    "- Short description\n"
                    "- Main conflict\n\n"
                    "{input}"
                )
            }
        }
    }
}

# ---------------------------------------------------------------
# Gemini API
# ---------------------------------------------------------------

def get_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return None

    try:
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def call_ai(prompt_text, client):
    """
    Uses the latest Gemini model.
    """

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt_text
    )

    return response.text


# ---------------------------------------------------------------
# Demo Mode
# ---------------------------------------------------------------

def demo_response(function_key, variant_label, user_input):

    if function_key == "qa":
        body = (
            f'Placeholder answer for "{user_input}". '
            "Connect Gemini API for real responses."
        )

    elif function_key == "summarize":
        preview = user_input.replace("\n", " ")[:60]

        body = (
            f'Placeholder summary of "{preview}..." '
            "Connect Gemini API."
        )

    else:
        body = (
            f'Creative placeholder generated from "{user_input}". '
            "Connect Gemini API."
        )

    return f"[DEMO MODE — {variant_label}]\n\n{body}"


# ---------------------------------------------------------------
# Generate Response
# ---------------------------------------------------------------

def generate(function_key, variant_key, user_input):

    func = PROMPTS[function_key]
    variant = func["variants"][variant_key]

    prompt_text = variant["template"].format(input=user_input)

    client = get_client()

    mode = "api" if client else "demo"

    if client:

        try:

            response_text = call_ai(prompt_text, client)

        except Exception as e:

            mode = "demo"

            response_text = (
                f"Gemini API Error:\n{e}\n\n"
                + demo_response(
                    function_key,
                    variant["label"],
                    user_input
                )
            )

    else:

        response_text = demo_response(
            function_key,
            variant["label"],
            user_input
        )

    return {
        "prompt_used": prompt_text,
        "response": response_text,
        "mode": mode,
        "variant_label": variant["label"],
    }
# ---------------------------------------------------------------
# Feedback Logging
# ---------------------------------------------------------------

def init_feedback_log():
    """
    Creates feedback CSV if it doesn't exist.
    """
    os.makedirs(os.path.dirname(FEEDBACK_LOG), exist_ok=True)

    if not os.path.exists(FEEDBACK_LOG):
        with open(
            FEEDBACK_LOG,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "timestamp",
                "function",
                "prompt_variant",
                "user_input",
                "helpful"
            ])


def log_feedback(function_key, variant_label, user_input, helpful):

    init_feedback_log()

    with open(
        FEEDBACK_LOG,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            function_key,
            variant_label,
            (user_input or "").replace("\n", " ")[:100],
            helpful
        ])


# ---------------------------------------------------------------
# Feedback Statistics
# ---------------------------------------------------------------

def read_feedback_summary():

    init_feedback_log()

    summary = {}

    with open(
        FEEDBACK_LOG,
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            key = row["function"]

            if key not in summary:

                summary[key] = {
                    "yes": 0,
                    "no": 0
                }

            if row["helpful"] == "yes":
                summary[key]["yes"] += 1

            elif row["helpful"] == "no":
                summary[key]["no"] += 1

    return summary