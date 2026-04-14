
# Experimental Setup: FinBERT Fine-tuning with SHAP Fix

import torch
import os
import shap
import re
import numpy as np
import pandas as pd
import itertools
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments, pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from datasets import Dataset

# Device setup
os.environ["WANDB_DISABLED"] = "true"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load and clean dataset
df = pd.read_excel("Financial_Phrase_Bank_FiQA.csv")
def clean_text(text):
    text = re.sub(r"http\\S+", "", str(text))
    text = re.sub(r"[^A-Za-z0-9,. ]+", "", text)
    return text.lower().strip()
df["Sentence"] = df["Sentence"].apply(clean_text)
label_map = {"negative": 0, "neutral": 1, "positive": 2}
df["label"] = df["Sentiment"].map(label_map)

# Split dataset
train_texts, temp_texts, train_labels, temp_labels = train_test_split(
    df["Sentence"].tolist(), df["label"].tolist(), test_size=0.2, stratify=df["label"], random_state=42
)
val_texts, test_texts, val_labels, test_labels = train_test_split(
    temp_texts, temp_labels, test_size=0.5, stratify=temp_labels, random_state=42
)

# Tokenization
model_name = "ProsusAI/finbert"
tokenizer = BertTokenizer.from_pretrained(model_name, use_auth_token=False)
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)

train_dataset = Dataset.from_dict({
    'input_ids': train_encodings['input_ids'],
    'attention_mask': train_encodings['attention_mask'],
    'label': train_labels
})
val_dataset = Dataset.from_dict({
    'input_ids': val_encodings['input_ids'],
    'attention_mask': val_encodings['attention_mask'],
    'label': val_labels
})
test_dataset = Dataset.from_dict({
    'input_ids': test_encodings['input_ids'],
    'attention_mask': test_encodings['attention_mask'],
    'label': test_labels
})

# Grid Search + Training
best_acc = 0
best_config = None
results = []
best_model = None
grid = list(itertools.product([2e-5], [4], [0.01], [0]))

for lr, ep, wd, ws in grid:
    print(f"Training with lr={lr}, epochs={ep}, weight_decay={wd}, warmup_steps={ws}")
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=3, use_auth_token=False).to(device)

    training_args = TrainingArguments(
        output_dir="./finbert-gridsearch",
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=ep,
        learning_rate=lr,
        weight_decay=wd,
        warmup_steps=ws,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        logging_dir="./logs",
        logging_steps=10,
        load_best_model_at_end=True,
        save_total_limit=1
    )

    def compute_metrics(pred):
        labels = pred.label_ids
        preds = np.argmax(pred.predictions, axis=1)
        acc = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
        return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()
    eval_result = trainer.evaluate()

    results.append({
        "learning_rate": lr, "epochs": ep, "weight_decay": wd, "warmup_steps": ws,
        "accuracy": eval_result.get("eval_accuracy", 0),
        "precision": eval_result.get("eval_precision", 0),
        "recall": eval_result.get("eval_recall", 0),
        "f1_score": eval_result.get("eval_f1", 0)
    })

    if eval_result.get("eval_accuracy", 0) > best_acc:
        best_acc = eval_result["eval_accuracy"]
        best_config = (lr, ep, wd, ws)
        best_model = model

pd.DataFrame(results).to_csv("GridSearch_Results.csv", index=False)

df_indian = pd.read_csv("Indian_Financial_News.csv")
df_indian["Statement"] = df_indian["Statement"].apply(clean_text)
indian_encodings = tokenizer(df_indian["Statement"].tolist(), truncation=True, padding=True, max_length=128)
indian_dataset = Dataset.from_dict({
    'input_ids': indian_encodings['input_ids'],
    'attention_mask': indian_encodings['attention_mask']
})

def classify_sentences(dataset):
    trainer = Trainer(model=best_model)
    predictions = trainer.predict(dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    df_indian["Predicted Sentiment"] = ["Negative" if x==0 else "Neutral" if x==1 else "Positive" for x in preds]
    df_indian.to_csv("Indian_News_Predictions.csv", index=False)
    return preds

# Metrics
y_true_fiqa = test_labels
y_pred_fiqa = Trainer(model=best_model).predict(test_dataset).predictions
y_pred_fiqa = np.argmax(y_pred_fiqa, axis=1)
report_fiqa = classification_report(y_true_fiqa, y_pred_fiqa, output_dict=True)
indian_preds = classify_sentences(indian_dataset)
report_indian = classification_report(df_indian["label"] if "label" in df_indian.columns else indian_preds, indian_preds, output_dict=True)

pd.DataFrame([report_fiqa['weighted avg'], report_indian['weighted avg']],
             index=["FiQA Dataset", "Indian News"]).to_csv("Comparison_Metrics_FiQA_vs_Indian.csv")

# SHAP via pipeline wrapper
pipe = pipeline("text-classification", model=best_model, tokenizer=tokenizer, return_all_scores=True)
explainer = shap.Explainer(pipe)
sample_sentences = df_indian["Statement"].astype(str).tolist()[:100]
shap_values_indian = explainer(sample_sentences)

# Save explainability
explain_indian = []
preds_indian_logits = np.array([pipe(sent)[0] for sent in sample_sentences])
y_preds_indian = [np.argmax([cls['score'] for cls in p]) for p in preds_indian_logits]


for i, sv in enumerate(shap_values_indian):
    top_indices = np.argsort(np.abs(sv.values).squeeze())[-5:][::-1]
    top_tokens = []
    for j in top_indices:
        score = sv.values[j]
        # Flatten any array to scalar
        try:
            score = float(np.ravel(score)[0])
        except Exception:
            score = float(score)
        top_tokens.append((sv.data[j], round(score, 3)))

    explain_indian.append({
        "Sentence": sample_sentences[i],
        "Predicted Sentiment": ["Negative", "Neutral", "Positive"][y_preds_indian[i]],
        "Top Words": [w for w, _ in top_tokens],
        "SHAP Scores": [s for _, s in top_tokens]
    })


pd.DataFrame(explain_indian).to_csv("Indian_SHAP_Explainability.csv", index=False)

# Visualization
comparison_df = pd.DataFrame([
    {"Dataset": "FiQA", "Accuracy": report_fiqa['accuracy'], "F1-Score": report_fiqa['weighted avg']['f1-score']},
    {"Dataset": "Indian News", "Accuracy": report_indian['accuracy'], "F1-Score": report_indian['weighted avg']['f1-score']}
])

plt.figure(figsize=(8,4))
sns.barplot(data=comparison_df.melt(id_vars="Dataset"), x="Dataset", y="value", hue="variable")
plt.title("Comparison of Accuracy and F1-Score")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig("Comparison_BarChart_FiQA_Indian.png")
plt.show()