# FinBERT Fine-tuning for Financial Sentiment Analysis

Fine-tunes [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) on a combined FinancialPhraseBank + FiQA dataset, then evaluates on Indian financial news with SHAP-based explainability.

## Datasets

| File | Description |
|---|---|
| `Financial_Phrase_Bank_FiQA.csv` | Training data — sentences labeled negative / neutral / positive |
| `Indian_Financial_News.csv` | Inference target — Indian financial news |

## What the notebook does

1. **Preprocesses** text (lowercases, strips URLs and special characters)
2. **Tokenizes** with `BertTokenizer` (max length 128)
3. **Trains** with grid search over `lr`, `epochs`, `weight_decay`, `warmup_steps` using HuggingFace `Trainer`
4. **Evaluates** best model on held-out test split and Indian news dataset
5. **Explains** predictions with SHAP (top-5 tokens per sentence)
6. **Saves** results to Excel files and zips everything for download

## Outputs

| File | Contents |
|---|---|
| `GridSearch_Results.csv` | Accuracy / F1 per hyperparameter config |
| `Indian_News_Predictions.csv` | Predicted sentiment for each Indian news sentence |
| `Comparison_Metrics_FiQA_vs_Indian.csv` | Weighted-avg metrics side-by-side |
| `Indian_SHAP_Explainability.csv` | Top influential tokens per prediction |

## Requirements

```
pip install torch datasets transformers shap openpyxl scikit-learn
```

GPU recommended (tested on Colab with CUDA 12.4).

## Best config (from notebook run)

| Param | Value |
|---|---|
| Learning rate | 2e-5 |
| Epochs | 4 |
| Weight decay | 0.01 |
| Warmup steps | 0 |
| Best val accuracy | ~97.8% |
