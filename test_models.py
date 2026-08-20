import mne
import torch
from braindecode.datasets import MOABBDataset
from braindecode.preprocessing import preprocess, Preprocessor, create_windows_from_events
from braindecode.models import InterpolatedBIOT, InterpolatedEEGPT, EEGConformer

mne.set_log_level("WARNING")
print("Loading subject 1 metadata from BNCI2014_001...")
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

raw_info = windows_dataset.datasets[0].raw.info
chs_info = raw_info["chs"]
print("Loaded channels count:", len(chs_info))

x = torch.randn(2, len(chs_info), 1000)

try:
    print("Testing InterpolatedBIOT with real chs_info...")
    biot = InterpolatedBIOT.from_pretrained(
        "braindecode/biot-pretrained-prest-16chs",
        n_outputs=4,
        chs_info=chs_info,
        n_times=1000,
    )
    print("InterpolatedBIOT output shape:", biot(x).shape)
except Exception as e:
    print("InterpolatedBIOT error:", e)

try:
    print("Testing EEGConformer with real chs_info...")
    conf = EEGConformer(n_chans=len(chs_info), n_outputs=4, n_times=1000)
    print("EEGConformer output shape:", conf(x).shape)
except Exception as e:
    print("EEGConformer error:", e)
