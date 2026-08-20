import mne
import numpy as np
import torch
from braindecode.datasets import MOABBDataset
from braindecode.preprocessing import preprocess, Preprocessor, create_windows_from_events

mne.set_log_level("WARNING")
dataset = MOABBDataset(dataset_name="BNCI2014_001", subject_ids=[1])

preprocessors = [
    Preprocessor("pick_types", eeg=True, meg=False, stim=False),
    Preprocessor(lambda data: data * 1e6, apply_on_array=True),
    Preprocessor("filter", l_freq=4.0, h_freq=38.0),
    Preprocessor("resample", sfreq=250),
]
preprocess(dataset, preprocessors)

windows_dataset = create_windows_from_events(
    dataset,
    trial_start_offset_samples=0,
    trial_stop_offset_samples=0,
    preload=True,
)

splits = windows_dataset.split("session")
session_keys = list(splits.keys())
train_key = [k for k in session_keys if "train" in str(k).lower() or k == "0train" or k == "session_T"][0]
test_key = [k for k in session_keys if "test" in str(k).lower() or k == "1test" or k == "session_E"][0]

X_train = np.stack([trial[0] for trial in splits[train_key]])
X_test = np.stack([trial[0] for trial in splits[test_key]])

print("Raw shapes:", X_train.shape, X_test.shape)

# 1. Common Average Reference (CAR)
X_train = X_train - np.mean(X_train, axis=1, keepdims=True)
X_test = X_test - np.mean(X_test, axis=1, keepdims=True)

# 2. Per-trial Z-score standardization across time axis
mean_tr = np.mean(X_train, axis=-1, keepdims=True)
std_tr = np.std(X_train, axis=-1, keepdims=True) + 1e-6
X_train = (X_train - mean_tr) / std_tr

mean_te = np.mean(X_test, axis=-1, keepdims=True)
std_te = np.std(X_test, axis=-1, keepdims=True) + 1e-6
X_test = (X_test - mean_te) / std_te

print("Preprocessed shapes & sanity check:")
print("Train mean:", X_train.mean(), "Train std:", X_train.std(), "Shape:", X_train.shape)
print("Test mean:", X_test.mean(), "Test std:", X_test.std(), "Shape:", X_test.shape)
