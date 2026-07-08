import torch
import os
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import f1_score

def train_epoch(model, dataloader, criterion, optimizer, device, scheduler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(dataloader, desc="Trening", leave=False)

    for inputs, targets in progress_bar:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        progress_bar.set_postfix(loss=loss.item(), acc=100.0 * correct / total)

    if scheduler is not None:
        scheduler.step()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc

def evaluate(model, dataloader, criterion, device):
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
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_custom_f1 = 0.0
    model_name = model.__class__.__name__
    filename = f"best_{model_name}.pth"

    for epoch in range(1, epochs + 1):
        print(f"\nEpoha {epoch}/{epochs} | Model: {model_name}")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scheduler=scheduler)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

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

        # Macro F1 samo za klase S,V,F,Q (1-4) - N se namerno izostavlja iz kriterijuma
        standardni_macro_f1 = f1_score(all_labels, all_preds, labels=[1, 2, 3, 4], average='macro', zero_division=0)
        trenutni_lr = optimizer.param_groups[0]['lr']

        print(f"Trening - Gubitak: {train_loss:.4f}, Tačnost: {train_acc:.2f}%, Trenutni LR: {trenutni_lr:.6f}")
        print(f"Test     - Gubitak: {test_loss:.4f}, Tačnost: {test_acc:.2f}%")

        if standardni_macro_f1 > best_custom_f1:
            best_custom_f1 = standardni_macro_f1
            
            os.makedirs("checkpoints", exist_ok=True) 
            putanja_za_cuvanje = os.path.join("checkpoints", filename)
            torch.save(model.state_dict(), putanja_za_cuvanje)
            print(f"-> Sačuvan NOVI najbolji model za ovu arhitekturu: {putanja_za_cuvanje} (Custom F1: {best_custom_f1:.4f})")