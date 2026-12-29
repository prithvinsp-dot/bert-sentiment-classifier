# BERT Sentiment Classifier (Negative / Neutral / Positive)

Fine-tuned `bert-base-uncased` on the `cardiffnlp/tweet_eval` (`sentiment`) dataset (45,615 train / 2,000 validation / 12,284 test) using PyTorch, Hugging Face `Trainer`, and Weights & Biases (W&B) for experiment tracking.

## Test Results
- **Test Accuracy:** 68.93% (`0.6893`)
- **Weighted F1-Score:** 0.6893
- **Test Loss:** 0.8997
- **Runtime:** 9.28s (1,323 samples/sec on T4 GPU)
- **W&B Run:** [https://forge.coreweave.com/wandb/prithvinsp-amrita-vishwa-vidyapeetham/bert-sentiment-mulearn/runs/pnn8ye6r](https://forge.coreweave.com/wandb/prithvinsp-amrita-vishwa-vidyapeetham/bert-sentiment-mulearn/runs/pnn8ye6r)

### Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Negative | 0.71 | 0.72 | 0.71 | 3,972 |
| Neutral | 0.71 | 0.65 | 0.68 | 5,937 |
| Positive | 0.62 | 0.73 | 0.67 | 2,375 |
| **Weighted Avg** | **0.69** | **0.69** | **0.69** | **12,284** |

## Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

*Strong diagonal performance across all three classes (`2,870` Negative, `3,853` Neutral, `1,744` Positive), with very few hard flips between Negative and Positive (`56` and `116`). Most remaining errors sit around the Neutral boundary.*

## Files
- `train_bert_sentiment.ipynb` — Full Colab training, W&B logging & evaluation notebook
- `app.py` — Gradio web app for real-time sentiment prediction
- `confusion_matrix.png` — Test-set confusion matrix
- `requirements.txt` — Python dependencies
