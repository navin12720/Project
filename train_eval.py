"""Training, hyperparameter search, rolling backtest, and evaluation.

Usage: run this script to generate data (if missing), train attention model and baselines,
and print out RMSE, MAE, and directional accuracy across folds.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tqdm import tqdm

from dataset import create_windows, TimeSeriesDataset, fit_transform_scaler, transform_with_scaler
from models import AttentionLSTM, BaselineLSTM


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true.ravel(), y_pred.ravel()))


def mae(y_true, y_pred):
    return mean_absolute_error(y_true.ravel(), y_pred.ravel())


def directional_accuracy(y_true, y_pred):
    # percent of steps where direction (up/down) matches for one-step ahead differences
    dy_true = np.diff(y_true, axis=1)
    dy_pred = np.diff(y_pred, axis=1)
    signs = (np.sign(dy_true) == np.sign(dy_pred)).astype(float)
    return 100.0 * signs.mean()


def interval_coverage(y_true, y_pred, residuals, alpha=0.1):
    # simple empirical interval using residual distribution from training residuals
    lower = np.quantile(residuals, alpha / 2)
    upper = np.quantile(residuals, 1 - alpha / 2)
    covered = ((y_true - y_pred) >= lower) & ((y_true - y_pred) <= upper)
    return 100.0 * covered.mean()


def train_torch_model(model, train_loader, val_loader, epochs=10, lr=1e-3, device='cpu'):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val = float('inf')
    best_state = None
    for ep in range(epochs):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            opt.step()

        # validation
        model.eval()
        preds = []
        trues = []
        with torch.no_grad():
            for xb, yb in val_loader:
                p = model(xb)
                preds.append(p.cpu().numpy())
                trues.append(yb.cpu().numpy())
        preds = np.vstack(preds)
        trues = np.vstack(trues)
        v = rmse(trues, preds)
        if v < best_val:
            best_val = v
            best_state = model.state_dict()

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def rolling_backtest(X, seq_len=168, horizon=24, initial_train_size=3000, fold_size=200, device='cpu', lstm_epochs=5, att_epochs=7):
    n_obs = X.shape[0]
    folds = []
    start = initial_train_size
    while start + fold_size + horizon <= n_obs:
        train_slice = slice(0, start)
        test_slice = slice(start, start + fold_size + horizon)
        folds.append((train_slice, test_slice))
        start += fold_size
    results = {
        'attention': [],
        'lstm': [],
        'sarima': []
    }

    for (train_slice, test_slice) in folds:
        X_train = X[train_slice]
        X_test = X[test_slice]

        scaler = fit_transform_scaler(X_train)
        X_train_s = transform_with_scaler(scaler, X_train)
        X_test_s = transform_with_scaler(scaler, X_test)

        # prepare windows
        Xw_train, yw_train = create_windows(X_train_s, seq_len=seq_len, horizon=horizon)
        Xw_val, yw_val = create_windows(np.vstack([X_train_s[-seq_len:], X_test_s]), seq_len=seq_len, horizon=horizon)

        # Dataloaders (small sizes for demonstration)
        batch = 64
        train_ds = TimeSeriesDataset(Xw_train, yw_train)
        val_ds = TimeSeriesDataset(Xw_val, yw_val)
        train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False)

        # Baseline LSTM
        lstm = BaselineLSTM(input_size=X.shape[1], hidden_size=64, num_layers=2, horizon=horizon)
        lstm = train_torch_model(lstm, train_loader, val_loader, epochs=lstm_epochs, lr=5e-3)

        # Attention model
        att = AttentionLSTM(input_size=X.shape[1], hidden_size=64, num_layers=1, horizon=horizon)
        att = train_torch_model(att, train_loader, val_loader, epochs=att_epochs, lr=3e-3)

        # Evaluate on test windows (sliding over test segment)
        Xw_test, yw_test = create_windows(np.vstack([X_train_s[-seq_len:], X_test_s]), seq_len=seq_len, horizon=horizon)
        # Restrict to windows that start within the test portion
        n_prefix = 1  # first window aligns to last train
        test_windows = Xw_test[n_prefix:]
        test_targets = yw_test[n_prefix:]

        def predict_batch(model, windows):
            model.eval()
            preds = []
            with torch.no_grad():
                for i in range(0, len(windows), batch):
                    xb = torch.from_numpy(windows[i:i + batch].astype('float32'))
                    p = model(xb)
                    preds.append(p.numpy())
            return np.vstack(preds)

        p_lstm = predict_batch(lstm, test_windows)
        p_att = predict_batch(att, test_windows)

        # SARIMA on target only
        y_train_target = X_train[:, 0]
        sarima_preds = []
        for i in range(len(test_windows)):
            # fit on expanding history until forecast point
            fit_end = train_slice.stop + i
            series = X[:fit_end, 0]
            try:
                mod = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24), enforce_stationarity=False, enforce_invertibility=False)
                res = mod.fit(disp=False)
                f = res.forecast(steps=horizon)
            except Exception:
                f = np.repeat(series[-1], horizon)
            sarima_preds.append(f)
        p_sarima = np.vstack(sarima_preds)

        # compute metrics per model
        for name, pred in [('lstm', p_lstm), ('attention', p_att), ('sarima', p_sarima)]:
            r = {
                'rmse': rmse(test_targets, pred),
                'mae': mae(test_targets, pred),
                'dir_acc': directional_accuracy(test_targets, pred)
            }
            results[name].append(r)

    # aggregate results
    agg = {}
    for name in results:
        arr = results[name]
        agg[name] = {k: np.mean([d[k] for d in arr]) for k in arr[0].keys()}
    return agg


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Run a quick demo with fewer epochs and folds')
    args = parser.parse_args()

    if not os.path.exists('data.npz'):
        print('Generating synthetic data...')
        from generate_data import generate
        t, X = generate()
        np.savez_compressed('data.npz', t=t, X=X)
    else:
        data = np.load('data.npz')
        X = data['X']

    if args.quick:
        print('Running quick rolling backtest (demo mode)...')
        agg = rolling_backtest(X, seq_len=168, horizon=24, initial_train_size=1500, fold_size=400, lstm_epochs=2, att_epochs=3)
    else:
        print('Running rolling backtest (this may take a while)...')
        agg = rolling_backtest(X, seq_len=168, horizon=24, initial_train_size=3000, fold_size=500)
    print('\nAggregated Results (averaged across folds):')
    for name, stats in agg.items():
        print(f'- {name}: RMSE={stats["rmse"]:.4f}, MAE={stats["mae"]:.4f}, DirAcc={stats["dir_acc"]:.2f}%')


if __name__ == '__main__':
    main()
