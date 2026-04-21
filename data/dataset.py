import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class BatteryTraceDataset(Dataset):
    def __init__(self, csv_file, sequence_length=100, feature_col='Voltage_measured'):
        """
        Loads time-series data and chops it into sliding windows.
        """
        print(f"Loading data from {csv_file}...")
        # Load the CSV
        self.df = pd.read_csv(csv_file)
        
        # Extract the specific feature (e.g., voltage) and normalize it to [-1, 1]
        raw_data = self.df[feature_col].values
        self.min_val = np.min(raw_data)
        self.max_val = np.max(raw_data)
        self.data = 2.0 * ((raw_data - self.min_val) / (self.max_val - self.min_val)) - 1.0

        # to re-scale back to normal.
        self.min_val = np.min(raw_data)
        self.max_val = np.max(raw_data)
        print(f"Detected Data Range: {self.min_val} to {self.max_val}")
        
        self.sequence_length = sequence_length

    def __len__(self):
        # How many windows can we extract?
        return len(self.data) - self.sequence_length

    def __getitem__(self, idx):
        # Extract a window of data
        window = self.data[idx : idx + self.sequence_length]
        
        # PyTorch expects shape: (Features, Sequence_Length). We have 1 feature.
        window = np.expand_dims(window, axis=0) 
        
        # Return as a PyTorch FloatTensor
        return torch.tensor(window, dtype=torch.float32)

def get_dataloader(csv_file, batch_size=32, sequence_length=100, feature_col='Voltage_measured'):
    dataset = BatteryTraceDataset(csv_file, sequence_length, feature_col=feature_col)

    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)