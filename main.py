import torch
import random
import numpy as np
from torch.utils.data import DataLoader
from src.dataset import MITBIHDataset
from src.models import MITBIHNet
from src.models import MITBIH_CNN_GRU 
from src.models import MITBIH_BiGRU_Max
from src.models import FocalLoss

from src.train import run_training

def main():
    # 1. Podešavanje parametara i uređaja
    EPOCHS = 30
    BATCH_SIZE = 128
    LEARNING_RATE = 0.001
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Koristim uređaj: {device}")
    
    # 2. Putanje do podataka
    train_csv = "data/mitbih_train.csv"
    test_csv = "data/mitbih_test.csv"
    
    print("Učitavam i balansiram trening podatke...")
    train_dataset = MITBIHDataset(train_csv, is_train=True)
    test_dataset = MITBIHDataset(test_csv, is_train=False)
    
    # 3. Kreiranje DataLoader-a
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Trening set spreman: {len(train_dataset)} uzoraka")
    print(f"Test set spreman: {len(test_dataset)} uzoraka")
    
    # 4. Inicijalizacija modela CNN
    #model = MITBIHNet().to(device)
    
    # model CNN + GRU
    #model = MITBIH_CNN_GRU(hidden_size=64, num_layers=1).to(device) 

    #model CNN + BiGRU
    model = MITBIH_BiGRU_Max(hidden_size=64, num_layers=1).to(device)

    
    #Obicne tezine
#     #Kažnjavamo model jače za greške na klasama S (1) i F (3)
#     # class_weights = torch.tensor([0.21, 10.38, 2.58, 23.61, 100.00]).to(device)
#     # criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

#     # optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

#     #Focal looss
    alpha_weights = torch.tensor([0.5, 4.0, 2.5, 8.5, 2.5]).to(device)
    
#     # Inicijalizujemo Focal Loss sa gamma=2.0
    criterion = FocalLoss(alpha=alpha_weights, gamma=1, reduction='mean')


    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=2e-4)

    # NOVO: Glatko kosinusno smanjivanje (Cosine Annealing)
    # T_max je ukupan broj epoha (30), nakon kojih LR dostiže svoj minimum (eta_min)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # Pokretanje treninga
    run_training(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        device=device,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler  # Prosleđujemo kosinusni scheduler
    )

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    set_seed(42)
    main()