# MiniLM Ridge

This experiment uses separately encoded titles and descriptions from a frozen all-MiniLM-L6-v2 checkpoint. The combined text block has 768 dimensions. The shared categorical and historical inputs complete the Ridge feature matrix.

After installing the [comparison dependencies](../README.md#run-the-experiments), run from this directory:

```bash
python train.py
python evaluate.py
```

[Results](results/) contain the fitted Ridge and preprocessing bundle, the validation MAE search, train and validation predictions and metrics, and three diagnostic plots. See the [comparison README](../README.md) for the prediction-time assumptions and the held-out test protocol.
