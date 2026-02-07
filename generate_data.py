"""Synthetic multivariate time series generator.

Generates 5-feature series with trend, seasonality, regime shifts, and noise.
Saves dataset to `data.npz` with arrays: `X` (n_obs, n_features) and `t` (time index).
"""
import numpy as np
import pandas as pd
from scipy import signal


def generate(n_obs=5000, n_features=5, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n_obs)

    # Base trend with regime shifts (piecewise linear)
    trend = 0.001 * t.astype(float)
    # introduce two regime shifts changing slope
    shift1 = int(n_obs * 0.33)
    shift2 = int(n_obs * 0.66)
    trend[shift1:] += 0.0008 * (t[shift1:] - shift1)
    trend[shift2:] += -0.0012 * (t[shift2:] - shift2)

    # Seasonal components (multiple periods)
    weekly = 0.8 * np.sin(2 * np.pi * t / 7)
    yearly = 1.5 * np.sin(2 * np.pi * t / 365.25)
    monthly = 0.6 * np.sin(2 * np.pi * t / 30.5)

    # Feature matrix
    X = np.zeros((n_obs, n_features), dtype=float)

    # Feature 0: main target = trend + seasonalities + lowpass-noise
    noise = rng.normal(scale=0.5, size=n_obs)
    b, a = signal.butter(3, 0.05)
    smooth_noise = signal.filtfilt(b, a, noise)
    X[:, 0] = 3.0 + trend + 0.9 * weekly + 1.2 * yearly + 0.4 * monthly + smooth_noise

    # Additional features: scaled/time-shifted versions + interactions + independent AR noise
    for f in range(1, n_features):
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.3, 1.2)
        seasonal = amp * np.sin(2 * np.pi * t / (7 * (f + 1)) + phase)
        ar_noise = np.zeros(n_obs)
        phi = rng.uniform(0.3, 0.8)
        eps = rng.normal(scale=0.4 * (1 + 0.2 * f), size=n_obs)
        for i in range(1, n_obs):
            ar_noise[i] = phi * ar_noise[i - 1] + eps[i]

        # Interaction with feature 0, and occasional spikes (regime events)
        interaction = 0.1 * X[:, 0] * rng.uniform(0.8, 1.2)
        spikes = np.zeros(n_obs)
        if rng.random() > 0.2:
            loc = rng.integers(int(n_obs * 0.1), int(n_obs * 0.9))
            spikes[loc: loc + 5] += rng.normal(5.0, 1.0)

        X[:, f] = 1.0 * trend + seasonal + ar_noise + interaction + spikes

    # Add small random column shifts to increase complexity
    X += rng.normal(0, 0.01, X.shape)

    return t, X


if __name__ == '__main__':
    t, X = generate()
    np.savez_compressed('data.npz', t=t, X=X)
    print('Saved data.npz with arrays: t, X')
