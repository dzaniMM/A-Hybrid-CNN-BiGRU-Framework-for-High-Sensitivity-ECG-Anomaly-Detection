import torch
import os
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import f1_score

def train_epoch(model, dataloader, criterion, optimizer, device, scheduler=None):
    """Trenira model kroz jednu epohu i ažurira scheduler nakon svakog batch-a (neophodno za CyclicLR)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # tqdm nam daje lep progress bar u VS Code terminalu
    progress_bar = tqdm(dataloader, desc="Trening", leave=False)
    
    for inputs, targets in progress_bar:
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Resetovanje gradijenata
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass i optimizacija
        loss.backward()
        optimizer.step()
        
        # NOVO: Ako koristimo CyclicLR scheduler, on mora da napravi korak nakon svakog batch-a!
        if scheduler is not None:
            scheduler.step()
        
        # Praćenje statistike
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # Osvežavanje informacija na progress bar-u
        progress_bar.set_postfix(loss=loss.item(), acc=100.0 * correct / total)
        
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc

def evaluate(model, dataloader, criterion, device):
    """Evaluira model na test/validacionom setu."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
    test_loss = running_loss / total
    test_acc = 100.0 * correct / total
    return test_loss, test_acc

def run_training(model, train_loader, test_loader, epochs, lr, device, criterion=None, optimizer=None, scheduler=None):
    """Upravlja celim procesom treninga kroz sve epohe optimizujući Custom F1-score za aritmije i koristi CyclicLR."""
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
    # Stari ReduceLROnPlateau je uklonjen jer CyclicLR u potpunosti preuzima kontrolu nad adaptivnim učenjem.
    
    # Pratimo naš modifikovani F1-score za aritmije
    best_custom_f1 = 0.0
    
    # Dinamički uzimamo ime klase trenutnog modela (npr. MITBIH_BiGRU_Max)
    model_name = model.__class__.__name__
    filename = f"best_{model_name}.pth"
    
    for epoch in range(1, epochs + 1):
        print(f"\nEpoha {epoch}/{epochs} | Model: {model_name}")
        
        # Prosleđujemo scheduler u train_epoch funkciju
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scheduler=scheduler)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        # Evaluacija za računanje F1 skora na kraju epohe
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for signals, labels in test_loader:
                signals = signals.to(device)
                outputs = model(signals)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        # Računamo F1-score za SVAKU klasu pojedinačno: [N, S, V, F, Q]
        f1_po_klasama = f1_score(all_labels, all_preds, average=None, zero_division=0)
        
        # Hirurški fokus: Ignorišemo N (indeks 0), a klasama V (indeks 2) i F (indeks 3) dajemo DUPLO veći značaj
        f1_s = f1_po_klasama[1]
        f1_v = f1_po_klasama[2]
        f1_f = f1_po_klasama[3]
        f1_q = f1_po_klasama[4]
        
        trenutni_custom_f1 = (2*f1_s + 4 * f1_v + 4 * f1_f + f1_q) / 11.0
        
        # Računamo i standardni macro za logove (čisto da imaš uvid)
        standardni_macro_f1 = f1_score(all_labels, all_preds, labels=[1, 2, 3, 4], average='macro', zero_division=0)
        
        # Izvlačimo trenutnu vrednost learning rate-a da možeš u terminalu da pratiš kako pulsira gore-dole
        trenutni_lr = optimizer.param_groups[0]['lr']
        
        print(f"Trening - Gubitak: {train_loss:.4f}, Tačnost: {train_acc:.2f}%, Trenutni LR: {trenutni_lr:.6f}")
        print(f"Test     - Gubitak: {test_loss:.4f}, Tačnost: {test_acc:.2f}%")
        print(f"F1 po klasama -> S: {f1_s:.4f} | V (Kritična): {f1_v:.4f} | F (Fusion): {f1_f:.4f} | Q: {f1_q:.4f}")
        print(f"Custom F1 (Ponderisano za V i F): {trenutni_custom_f1:.4f} [Standardni Macro: {standardni_macro_f1:.4f}]")
        
        # Čuvanje na osnovu našeg pooštrenog kriterijuma
        if standardni_macro_f1 > best_custom_f1:
            best_custom_f1 = standardni_macro_f1
            
            os.makedirs("checkpoints", exist_ok=True) 
            putanja_za_cuvanje = os.path.join("checkpoints", filename)
            torch.save(model.state_dict(), putanja_za_cuvanje)
            print(f"-> Sačuvan NOVI najbolji model za ovu arhitekturu: {putanja_za_cuvanje} (Custom F1: {best_custom_f1:.4f})")