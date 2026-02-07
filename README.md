# Advanced Time Series Forecasting with Attention

Run the scripts to generate synthetic data, train an Attention-enabled seq2seq LSTM, a baseline LSTM, and compare to a SARIMA baseline.

Quickstart:

1. Create virtual environment and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate    # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Run the training and evaluation (produces aggregated metrics):

```bash
python train_eval.py
```

Files:

- `generate_data.py`: synthetic data generator (5000 observations, 5 features).
- `dataset.py`: windowing, scaler, Dataset wrapper.
- `models.py`: `AttentionLSTM` and `BaselineLSTM` implementations.
- `train_eval.py`: orchestration for backtest, training, SARIMA baseline and metrics.
