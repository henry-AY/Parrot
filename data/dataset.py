import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class BatteryTraceDataset(Dataset):
    def __init__(self, csv_file, sequence_length=400, feature_col='Voltage_measured'): # TODO remove hardcoding for sequence_length and voltage_measured unless fallback is known B0005
        self.df = pd.read_csv(csv_file)
        raw_data = self.df[feature_col].values
        self.min_val, self.max_val = np.min(raw_data), np.max(raw_data)
        
        # Normalize to [-1, 1]
        self.data = 2.0 * ((raw_data - self.min_val) / (self.max_val - self.min_val)) - 1.0
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.data) - self.sequence_length

    def __getitem__(self, idx):
        window = self.data[idx : idx + self.sequence_length]
        return torch.tensor(np.expand_dims(window, axis=0), dtype=torch.float32)
    
def get_dataloader(csv_file, batch_size=32, sequence_length=400, feature_col='Voltage_measured', shuffle=False): # TODO remove hardcoding for voltage_measured once confirmed
    dataset = BatteryTraceDataset(csv_file, sequence_length, feature_col=feature_col)

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)