# Hybrid Ridge

This experiment adds title and description unigram/bigram TF-IDF to the same MiniLM and structured features. The TF-IDF vocabularies are fitted on eligible training rows. All features are concatenated into a CSR matrix and used by Ridge.

After installing the [comparison dependencies](../README.md#run-the-experiments), run from this directory:

```bash
python train.py
python evaluate.py
```

[Results](results/) contain the fitted Ridge and preprocessing bundle, vocabulary dimensions, the validation MAE search, train and validation predictions and metrics, and three diagnostic plots. See the [comparison README](../README.md) for the prediction-time assumptions and the held-out test protocol.
