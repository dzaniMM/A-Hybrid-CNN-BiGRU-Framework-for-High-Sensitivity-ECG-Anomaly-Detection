import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.utils import resample

class MITBIHDataset(Dataset):
    def __init__(self, csv_file, is_train=True):
        df = pd.read_csv(csv_file, header=None)
        
        if is_train:
            # Balansiranje klasa po uzoru na notebook (svaka klasa dobija 20,000 uzoraka)
            df_balanced = pd.DataFrame()
            for class_label in range(5):
                df_class = df[df[187] == class_label]
                # Resampling sa zamenom (replace=True omogućava oversampling manjinskih klasa)
                df_class_resampled = resample(df_class, 
                                              replace=True, 
                                              n_samples=20000, 
                                              random_state=42)
                df_balanced = pd.concat([df_balanced, df_class_resampled])
            df = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Razdvajanje signala i labela
        self.X = df.iloc[:, :187].values
        self.y = df.iloc[:, 187].values.astype(np.int64)
        
        # 1D CNN u PyTorch-u očekuje oblik (batch_size, channels, sequence_length)
        # Pošto imamo 1 kanal (leed), dodajemo dimenziju kanala -> (N, 1, 187)
        self.X = self.X[:, np.newaxis, :]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (torch.tensor(self.X[idx], dtype=torch.float32), 
                torch.tensor(self.y[idx], dtype=torch.long))
    
    
    


