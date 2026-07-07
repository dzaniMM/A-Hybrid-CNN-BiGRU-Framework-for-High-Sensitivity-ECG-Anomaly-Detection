import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from src.dataset import MITBIHDataset
from src.models import MITBIHNet, MITBIH_CNN_GRU, MITBIH_BiGRU_Max
from src.utils import generate_evaluation_report

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- SVEOBUHVATNA EVALUACIJA SVIH 6 MODELA NA ČISTOM TEST SETU ---")
    print(f"-> Aktivni uređaj za testiranje: {device}\n")
    
    # 1. Učitavanje kompletnog, netaknutog test seta (svih 21.892 uzoraka)
    csv_test_path = "data/mitbih_test.csv"
    if not os.path.exists(csv_test_path):
        raise FileNotFoundError(f"Greška: Ne mogu da pronađem {csv_test_path}. Proveri putanju!")
        
    print(f"-> Učitavam test fajl sa diska: {csv_test_path}...")
    raw_test_df = pd.read_csv(csv_test_path, header=None)
    
    # Prosleđujemo DataFrame, is_train=False garantuje da NEMA oversampling-a/balansiranja test seta
    test_dataset = MITBIHDataset(raw_test_df, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    print(f"-> Uspešno učitano {len(test_dataset)} autentičnih test uzoraka.\n")
    
    # 2. Definišemo dve vrste gubitka pod kojima su modeli trenirani
    konfiguracije_lossa = ["CrossEntropy", "FocalLoss"]
    
    # Pomoćna funkcija za sveže instanciranje modela pre učitavanja težina
    def uzmi_sveze_modele():
        return [
            #MITBIHNet().to(device),
            #MITBIH_CNN_GRU(hidden_size=64, num_layers=1).to(device),
            MITBIH_BiGRU_Max(hidden_size=64, num_layers=1).to(device)
        ]
    
    # 3. Dvostruka petlja koja prolazi kroz sve kombinacije i radi evaluaciju
    for loss_name in konfiguracije_lossa:
        for model in uzmi_sveze_modele():
            model_name = model.__class__.__name__
            
            # Tražimo specifičan fajl sa težinama (npr. best_MITBIH_BiGRU_Max_FocalLoss.pth)
            tezine_path = f"checkpoints/best_{model_name}_{loss_name}.pth"
            
            print("=" * 75)
            print(f" ELEKTROKARDIOGRAMSKO TESTIRANJE: {model_name} | Trening Loss: {loss_name}")
            print("=" * 75)
            
            # Ako neka kombinacija nije završila trening, kôd je elegantno preskače
            if not os.path.exists(tezine_path):
                print(f"Preskačem: Fajl sa težinama '{tezine_path}' ne postoji u checkpoints/.\n")
                continue
                
            # Učitavamo težine specifične za tu arhitekturu i taj loss
            model.load_state_dict(torch.load(tezine_path, map_location=device))
            print(f"-> Težine uspešno povučene iz: {tezine_path}")
            print("-> Pokrećem standardnu Argmax klasifikaciju na nepoznatim pacijentima...")
            
            # Pozivamo tvoju funkciju iz utils.py za izveštaj i matricu konfuzije
            # PREPORUKA: Ako tvoja funkcija čuva sliku matrice, bilo bi dobro da joj unutar utils.py 
            # dodaš i loss_name u naziv slike (npr. f"matrix_{model_name}_{loss_name}.png") 
            # kako ti slike ne bi prebrisale jedna drugu!
            generate_evaluation_report(
                model=model, 
                dataloader=test_loader, 
                device=device,
                loss_name=loss_name
            )
            
            print("\n" + "_"*75 + "\n")

if __name__ == "__main__":
    main()