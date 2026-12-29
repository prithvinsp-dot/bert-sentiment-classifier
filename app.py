import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "./saved_bert_sentiment"
LABEL_NAMES = ["Negative 😞", "Neutral 😐", "Positive 😄"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

def predict_sentiment(text: str):
    if not text.strip():
        return {}
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0].tolist()
    return {label: float(prob) for label, prob in zip(LABEL_NAMES, probs)}

demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=3, placeholder="Type a movie or product review..."),
    outputs=gr.Label(num_top_classes=3, label="Predicted Sentiment"),
    title="BERT Sentiment Classifier",
    description="Fine-tuned bert-base-uncased model (Negative / Neutral / Positive).",
)

if __name__ == "__main__":
    demo.launch()