import torch
import os
from torch.utils.data import DataLoader
from src.dataset import MITBIHDataset
# Uvozimo sve tri arhitekture koje imaš u src/models.py
from src.models import MITBIHNet, MITBIH_CNN_GRU, MITBIH_BiGRU_Max
from src.utils import generate_evaluation_report

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Pokrećem automatsku evaluaciju svih modela na uređaju: {device}\n")
    
    # 1. Učitavanje kompletnog test seta (svih 21.892 uzoraka)
    test_dataset = MITBIHDataset("data/mitbih_test.csv", is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    print(f"-> Uspešno učitano {len(test_dataset)} test uzoraka.\n")
    



    # 2. Pravimo listu svih modela koje želimo da testiramo
    lista_modela = [
        MITBIHNet().to(device),
        MITBIH_CNN_GRU(hidden_size=64, num_layers=1).to(device),
        MITBIH_BiGRU_Max(hidden_size=64, num_layers=1).to(device)
    ]
    
    # Naši medicinski Softmax pragovi za opasne klase
    PRAG_V = 0.12
    PRAG_F = 0.25
    
    # 3. Automatska petlja koja prolazi kroz svaki model redom
    for model in lista_modela:
        model_name = model.__class__.__name__
        # Tražimo specifičan .pth fajl za ovaj model (npr. best_MITBIH_BiGRU_Max.pth)
        tezine_path = f"checkpoints/best_{model_name}.pth"
        
        print("=" * 65)
        print(f" ELEKTROKARDIOGRAMSKO TESTIRANJE ZA MODEL: {model_name}")
        print("=" * 65)
        
        # Ako za neki model još nisi završio trening, kôd ga elegantno preskače i ide na sledeći
        if not os.path.exists(tezine_path):
            print(f"Preskačem: Fajl sa težinama '{tezine_path}' ne postoji.\n")
            continue
            
        # Učitavamo težine specifične za tu arhitekturu
        model.load_state_dict(torch.load(tezine_path, map_location=device))
        
        print(f"-> Težine uspešno povučene iz: {tezine_path}")
        print("-> Pokrećem klasifikaciju sa hirurškim Softmax pragovima...")
        
        # Pozivamo tvoju funkciju iz utils.py koja crta matricu i štampa classification report
        generate_evaluation_report(
            model=model, 
            dataloader=test_loader, 
            device=device
        )
        
        print("\n" + "_"*65 + "\n")

if __name__ == "__main__":
    main()