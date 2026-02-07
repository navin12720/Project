"""Dataset and preprocessing utilities for time series forecasting."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
import torch


def create_windows(X, seq_len=168, horizon=24, stride=1):
    # X: (n_obs, n_features)
    n_obs, n_features = X.shape
    windows = []
    targets = []
    for start in range(0, n_obs - seq_len - horizon + 1, stride):
        end = start + seq_len
        windows.append(X[start:end])
        targets.append(X[end:end + horizon, 0])
    return np.stack(windows), np.stack(targets)


class TimeSeriesDataset(Dataset):
    def __init__(self, X_windows, y_windows, device='cpu'):
        # X_windows: (N, seq, features), y_windows: (N, horizon)
        self.X = X_windows.astype('float32')
        self.y = y_windows.astype('float32')
        self.device = device

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]).to(self.device), torch.from_numpy(self.y[idx]).to(self.device)


def fit_transform_scaler(X_train):
    # X_train: (n_obs, n_features)
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def transform_with_scaler(scaler, X):
    return scaler.transform(X)
