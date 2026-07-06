import torch
from torch.utils.data import DataLoader
from src.dataset import MITBIHDataset
from src.models import MITBIHNet
from src.models import MITBIH_CNN_GRU
from src.models import MITBIH_BiGRU_Max

from src.utils import generate_evaluation_report


import os

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Učitavanje test podataka
    test_dataset = MITBIHDataset("data/mitbih_test.csv", is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Inicijalizacija modela (otkomentariši onaj koji želiš da evaluiraš)
    # -----------------------------------------------------------------
    # CNN
    model = MITBIHNet().to(device)
    
    # CNN+GRU
    # model = MITBIH_CNN_GRU(hidden_size=64, num_layers=1).to(device)
    
    # CNN+BiGRU
    #model = MITBIH_BiGRU_Max(hidden_size=64, num_layers=1).to(device)
    # -----------------------------------------------------------------

    # 1. DINAMIČKO ODREĐIVANJE PUTANJE DO TEŽINA
    # Umesto "best_model.pth", kôd sam traži npr. "best_MITBIH_BiGRU_Max.pth"
    model_name = model.__class__.__name__
    tezine_path = f"checkpoints/best_{model_name}.pth"
    
    if os.path.exists(tezine_path):
        model.load_state_dict(torch.load(tezine_path, map_location=device))
        print(f"Model [{model_name}] uspešno učitan sa putanje: {tezine_path}")
    else:
        print(f"Greška: Ne postoje sačuvane težine na putanji {tezine_path}!")
        return

    print("Pokrećem detaljnu evaluaciju...")
    
    # 2. PROSLEDĐIVANJE MEDICINSKIH PRAGOVA
    # Prosleđujemo stroge pragove za V i F klase direktno u izveštaj
    generate_evaluation_report(model, test_loader, device, threshold_v=0.12, threshold_f=0.25)


if __name__ == "__main__":
    main()