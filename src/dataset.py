import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from sklearn.utils import resample

class MITBIHDataset(Dataset):
    def __init__(self, df_input, is_train=True):
        """
        Dataset klasa za MIT-BIH podatke prilagođena naprednoj podeli na train/val.
        
        Args:
            df_input (pd.DataFrame): Prosleđeni DataFrame (podskup iz main.py)
            is_train (bool): Ako je True, aktivira se oversampling (balansiranje) klasa.
        """
        # Pravimo kopiju da ne bismo menjali originalni DataFrame u memoriji
        df = df_input.copy()
        
        if is_train:
            print("-> Pokrećem balansiranje klasa za trening set...")
            df_balanced = pd.DataFrame()
            
            # Svaku od 5 klasa podižemo na 20.000 uzoraka radi stabilnog gradijenta
            for class_label in range(5):
                # Izvačimo samo uzorke koji pripadaju trenutnoj klasi
                # Kolona 187 sadrži labele (0, 1, 2, 3, 4)
                df_class = df[df[187] == class_label]
                
                # Resampling sa zamenom (replace=True omogućava oversampling manjinskih klasa)
                df_class_resampled = resample(
                    df_class, 
                    replace=True, 
                    n_samples=20000, 
                    random_state=42
                )
                df_balanced = pd.concat([df_balanced, df_class_resampled])
            
            # Mešamo (shuffle) ceo balansirani skup da modeli ne bi učili klase redom
            df = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
            print(f"-> Trening set uspešno balansiran. Ukupno uzoraka za trening: {len(df)}")
        
        # Razdvajanje EKG signala (prvih 187 kolona) i labela (188. kolona, indeks 187)
        self.X = df.iloc[:, :187].values
        self.y = df.iloc[:, 187].values.astype(np.int64)
        
        # PyTorch 1D CNN i RNN/BiGRU slojevi očekuju ulaz u obliku:
        # (batch_size, channels, sequence_length)
        # Pošto naš EKG ima samo 1 kanal (jedan odvod), dodajemo tu dimenziju -> (N, 1, 187)
        self.X = self.X[:, np.newaxis, :]

    def __len__(self):
        """Vraća ukupan broj uzoraka u ovom datasetu."""
        return len(self.X)

    def __getitem__(self, idx):
        """
        Izvlači jedan EKG uzorak i njegovu pripadajuću klasu na osnovu indeksa.
        """
        signal = self.X[idx]
        label = self.y[idx]
        
        # Vraćamo PyTorch tenzore spremne za slanje na grafičku kartu (CUDA)
        return (torch.tensor(signal, dtype=torch.float32), 
                torch.tensor(label, dtype=torch.long))