import gradio as gr
from google import genai
import os

# ----------------------------
# Gemini API Key
# ----------------------------
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# ----------------------------
# NLP Functions
# ----------------------------

def summarize(text):
    if not text.strip():
        return "Please enter some text."

    prompt = f"""
Summarize the following text in a concise and easy-to-understand manner.

Text:
{text}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


def sentiment(text):
    if not text.strip():
        return "Please enter some text."

    prompt = f"""
Analyze the sentiment of the following text.

Classify it as:
- Positive
- Negative
- Neutral

Also explain why.

Text:
{text}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


def translate(text):
    if not text.strip():
        return "Please enter some text."

    prompt = f"""
Translate the following text into Telugu.

Text:
{text}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


def keywords(text):
    if not text.strip():
        return "Please enter some text."

    prompt = f"""
Extract the important keywords from the following text.

Return them as bullet points.

Text:
{text}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


# ----------------------------
# Gradio UI
# ----------------------------

with gr.Blocks(title="NLP Text Analyzer") as demo:

    gr.Markdown("# 📝 NLP Text Analyzer")
    gr.Markdown(
        "Analyze text using Google Gemini. Perform summarization, sentiment analysis, translation, and keyword extraction."
    )

    input_text = gr.Textbox(
        label="Enter Text",
        lines=10,
        placeholder="Paste or type your text here..."
    )

    with gr.Row():
        btn_summary = gr.Button("📄 Summarize")
        btn_sentiment = gr.Button("😊 Sentiment")
        btn_translate = gr.Button("🌐 Translate")
        btn_keywords = gr.Button("🔑 Keywords")

    output = gr.Textbox(
        label="Result",
        lines=12
    )

    btn_summary.click(
        summarize,
        inputs=input_text,
        outputs=output
    )

    btn_sentiment.click(
        sentiment,
        inputs=input_text,
        outputs=output
    )

    btn_translate.click(
        translate,
        inputs=input_text,
        outputs=output
    )

    btn_keywords.click(
        keywords,
        inputs=input_text,
        outputs=output
    )

demo.launch()
