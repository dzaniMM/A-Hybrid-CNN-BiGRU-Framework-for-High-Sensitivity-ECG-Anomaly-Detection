import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from sklearn.utils import resample

class MITBIHDataset(Dataset):
    def __init__(self, df_input, is_train=True):
        """
        Args:
            df_input (pd.DataFrame): train/val/test podskup (kolone 0-186 signal, 187 labela)
            is_train (bool): ako je True, svaka klasa se oversample-uje na 20.000 uzoraka
        """
        df = df_input.copy()

        if is_train:
            print("-> Pokrećem balansiranje klasa za trening set...")
            df_balanced = pd.DataFrame()

            for class_label in range(5):
                df_class = df[df[187] == class_label]
                df_class_resampled = resample(
                    df_class,
                    replace=True,
                    n_samples=20000,
                    random_state=42
                )
                df_balanced = pd.concat([df_balanced, df_class_resampled])

            df = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
            print(f"-> Trening set uspešno balansiran. Ukupno uzoraka za trening: {len(df)}")

        self.X = df.iloc[:, :187].values
        self.y = df.iloc[:, 187].values.astype(np.int64)
        self.X = self.X[:, np.newaxis, :]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        signal = self.X[idx]
        label = self.y[idx]
        return (torch.tensor(signal, dtype=torch.float32),
                torch.tensor(label, dtype=torch.long))