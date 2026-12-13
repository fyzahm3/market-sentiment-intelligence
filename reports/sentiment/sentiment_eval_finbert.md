# Sentiment eval: `finbert` (ProsusAI/finbert)

Labelled set: financial_phrasebank.csv, 2264 documents.

> **Caveat:** ProsusAI/finbert was fine-tuned on this labelled set (financial_phrasebank), so these scores are in-sample: they overstate how the model does on text it has not seen.

| Metric | Value |
|---|---:|
| Accuracy | 0.9717 |
| Macro-F1 | 0.9625 |
| Failed documents | 0 |
| Seconds per 1k documents | 21.32 |
| Cost (USD) | 0.0000 |
| Cost per 1k documents (USD) | 0.0000 |

Failed documents count as wrong and as missed for their true class.

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| positive | 0.9473 | 0.9772 | 0.9620 | 570 |
| negative | 0.9058 | 0.9835 | 0.9430 | 303 |
| neutral | 0.9985 | 0.9669 | 0.9825 | 1391 |

## Confusion matrix (rows: true, columns: predicted)

| True \ Predicted | positive | negative | neutral | failed |
|---|---:|---:|---:|---:|
| positive | 557 | 12 | 1 | 0 |
| negative | 4 | 298 | 1 | 0 |
| neutral | 27 | 19 | 1345 | 0 |

_This evaluates a text classifier. It is not investment advice._
