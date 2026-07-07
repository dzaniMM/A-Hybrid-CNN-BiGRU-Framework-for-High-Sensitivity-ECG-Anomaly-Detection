import os
import torch
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

# Uvozimo pročišćeni dataset, modele i funkciju za trening
from src.dataset import MITBIHDataset
from src.models import MITBIHNet, MITBIH_CNN_GRU, MITBIH_BiGRU_Max
from src.train import run_training
from src.models import FocalLoss  

def main():
    # 1. Podešavanje uređaja za trening (Grafička karta ili Procesor)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- SVEOBUHVATNI TRENING SVIH MODELA I FUNKCIJA GUBITKA ---")
    print(f"-> Aktivni uređaj za trening: {device}\n")
    
    # Zajednički hiperparametri
    BATCH_SIZE = 64
    EPOCHS = 30
    LEARNING_RATE = 0.0005
    
    # 2. Učitavanje sirovog trening fajla sa diska
    csv_train_path = "data/mitbih_train.csv"
    if not os.path.exists(csv_train_path):
        raise FileNotFoundError(f"Greška: Ne mogu da pronađem {csv_train_path}. Proveri putanju!")
        
    print("-> Učitavam sirovi mitbih_train.csv...")
    raw_df = pd.read_csv(csv_train_path, header=None)
    
    # 3. Hirurško cepanje na Trening (85%) i Validaciju (15%) PRE bilo kakvog oversampling-a
    train_df, val_df = train_test_split(
        raw_df, 
        test_size=0.15, 
        random_state=42, 
        stratify=raw_df[187]
    )
    
    # 4. Pametno i ispravno balansiranje validacije (Undersampling većinske klase N)
    val_class_n = val_df[val_df[187] == 0]
    val_other_classes = val_df[val_df[187] != 0]
    val_class_n_sampled = val_class_n.sample(n=2500, random_state=42)
    
    val_df_balanced = pd.concat([val_class_n_sampled, val_other_classes])
    val_df_final = val_df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 5. Kreiranje PyTorch Dataset i DataLoader objekata
    # PRIVREMENI EKSPERIMENT: Isključujemo dupliranje na treningu
    train_dataset = MITBIHDataset(train_df, is_train=False) # Promenjeno sa True na False
    val_dataset = MITBIHDataset(val_df_final, is_train=False)
        
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"-> Podaci spremni. Balansirani trening set: {len(train_dataset)} | Čista validacija: {len(val_df_final)}\n")
    
    # =======================================================================
    # 6. DEFINISANJE STRUKTURE ZA AUTOMATSKU PETLJU
    # =======================================================================
    # Pomoćna funkcija koja instancira sveže modele za svaku novu konfiguraciju gubitka
    def uzmi_modele():
        return [
            #MITBIHNet().to(device),
            #MITBIH_CNN_GRU(hidden_size=64, num_layers=1).to(device),
            MITBIH_BiGRU_Max(hidden_size=64, num_layers=1).to(device)
        ]
        
    # Definišemo dve vrste loss funkcija. Focal Loss koristi alpha=None (bez težina) i gamma=1
    alpha_weights = torch.tensor([0.5, 4.0, 2.5, 8.5, 2.5]).to(device)
    funkcije_gubitka = [
        #{"naziv": "CrossEntropy", "loss_fn": nn.CrossEntropyLoss()},
        {"naziv": "FocalLoss", "loss_fn": FocalLoss(alpha=alpha_weights, gamma=2, reduction='mean')}
    ]
    

    # Glavna petlja: Prvo CrossEntropy za sva 3 modela, pa onda FocalLoss za sva 3 modela
    for konfiguracija_lossa in funkcije_gubitka:
        loss_name = konfiguracija_lossa["naziv"]
        criterion = konfiguracija_lossa["loss_fn"]
        
        for model in uzmi_modele():
            model_name = model.__class__.__name__
            
            # Dinamički naziv fajla da se težine ne bi prebrisale (npr. best_MITBIH_BiGRU_Max_FocalLoss.pth)
            filename = f"best_{model_name}_{loss_name}.pth"
            
            print("\n" + "="*75)
            print(f" STARTUJEM EKSPERIMENT: {model_name} | Funkcija gubitka: {loss_name}")
            print("="*75)
            
            # Tvoj optimizator sa weight_decay=2e-4 za uspešnu regularizaciju i kontrolu BiGRU težina
            optimizer = torch.optim.Adam(
                model.parameters(), 
                lr=LEARNING_RATE, 
                weight_decay=2e-4
            )
            
            # Konfiguracija CosineAnnealingLR Schedulera
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                T_max=EPOCHS, 
                eta_min=1e-6
            )
            
            # Pokretanje trening procesa za trenutnu kombinaciju modela i loss funkcije
            run_training(
                model=model,
                train_loader=train_loader,
                test_loader=val_loader,  # Validacija glumi nezavisnog sudiju za čuvanje modela
                epochs=EPOCHS,
                lr=LEARNING_RATE,
                device=device,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler
            )
            
            # Pošto run_training automatski čuva model kao f"best_{model_name}.pth",
            # preimenovaćemo ga odmah na kraju treninga u naš specifični naziv kako bismo sačuvali svih 6 kombinacija!
            stara_putanja = os.path.join("checkpoints", f"best_{model_name}.pth")
            nova_putanja = os.path.join("checkpoints", filename)
            
            if os.path.exists(stara_putanja):
                if os.path.exists(nova_putanja):
                    os.remove(nova_putanja)
                os.rename(stara_putanja, nova_putanja)
                print(f"-> Uspešno konfigurisan i diferenciran fajl: checkpoints/{filename}")

    print("\n" + "#"*80)
    print(" SVEOBUHVATNI MATRIX EKSPERIMENT ZAVRŠEN! SAČUVANO JE SVIH 6 MODELA.")
    print("#"*80)

if __name__ == "__main__":
    main()