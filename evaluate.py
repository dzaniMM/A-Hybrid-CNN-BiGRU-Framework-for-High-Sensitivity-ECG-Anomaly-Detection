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
    
    csv_test_path = "data/mitbih_test.csv"
    if not os.path.exists(csv_test_path):
        raise FileNotFoundError(f"Greška: Ne mogu da pronađem {csv_test_path}. Proveri putanju!")

    print(f"-> Učitavam test fajl sa diska: {csv_test_path}...")
    raw_test_df = pd.read_csv(csv_test_path, header=None)

    test_dataset = MITBIHDataset(raw_test_df, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    print(f"-> Uspešno učitano {len(test_dataset)} autentičnih test uzoraka.\n")

    konfiguracije_lossa = ["CrossEntropy", "FocalLoss"]

    def uzmi_sveze_modele():
        return [
            MITBIHNet().to(device),
            MITBIH_CNN_GRU(hidden_size=64, num_layers=1).to(device),
            MITBIH_BiGRU_Max(hidden_size=64, num_layers=1).to(device)
        ]

    for loss_name in konfiguracije_lossa:
        for model in uzmi_sveze_modele():
            model_name = model.__class__.__name__
            tezine_path = f"checkpoints/best_{model_name}_{loss_name}.pth"

            print("=" * 75)
            print(f" ELEKTROKARDIOGRAMSKO TESTIRANJE: {model_name} | Trening Loss: {loss_name}")
            print("=" * 75)

            if not os.path.exists(tezine_path):
                print(f"Preskačem: Fajl sa težinama '{tezine_path}' ne postoji u checkpoints/.\n")
                continue

            model.load_state_dict(torch.load(tezine_path, map_location=device))
            print(f"-> Težine uspešno povučene iz: {tezine_path}")
            print("-> Pokrećem standardnu Argmax klasifikaciju na nepoznatim pacijentima...")

            generate_evaluation_report(
                model=model, 
                dataloader=test_loader, 
                device=device,
                loss_name=loss_name
            )
            
            print("\n" + "_"*75 + "\n")

if __name__ == "__main__":
    main()