import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import classification_report, confusion_matrix

def generate_evaluation_report(model, dataloader, device, threshold_v=0.12, threshold_f=0.25):
    """
    Generiše classification report i matricu konfuzije za test set 
    koristeći modifikovane Softmax pragove za V i F klase radi medicinske sigurnosti.
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device, dtype=torch.float32)
            outputs = model(inputs)
            
            # Pretvaramo sirove izlaze u verovatnoće preko Softmax-a
            probs = torch.softmax(outputs, dim=1)
            
            # Prolazimo kroz svaki uzorak u batch-u pojedinačno
            for i in range(len(inputs)):
                prob_v = probs[i, 2].item()  # Verovatnoća za klasu V (indeks 2)
                prob_f = probs[i, 3].item()  # Verovatnoća za klasu F (indeks 3)
                
                # 1. PRAVILO: Kritična opasnost - ako sumnja na V prelazi prag
                if prob_v > threshold_v:
                    predicted_class = 2
                
                # 2. PRAVILO: Visoka opasnost - ako nema V, a sumnja na F prelazi prag
                elif prob_f > threshold_f:
                    predicted_class = 3
                
                # 3. PRAVILO: Standardni argmax za sve ostale klase (N, S, Q)
                else:
                    predicted_class = torch.argmax(probs[i]).item()
                    
                all_preds.append(predicted_class)
                all_targets.append(targets[i].detach().cpu().item())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    klase = ['N', 'S', 'V', 'F', 'Q']
    
    # 1. Štamparski izveštaj u terminalu
    print(f"\n=== KLASIFIKACIONI IZVEŠTAJ (Pragovi -> V: {threshold_v*100}%, F: {threshold_f*100}%) ===")
    print(classification_report(all_targets, all_preds, target_names=klase, zero_division=0))
    
    # 2. Računanje matrice konfuzije (fiksirano na labels=[0,1,2,3,4] da matrica uvek bude 5x5)
    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1, 2, 3, 4])
    
    # Vizuelizacija matrice konfuzije
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Matrica konfuzije (V prag: {threshold_v*100}%, F prag: {threshold_f*100}%)')
    plt.colorbar()
    
    tick_marks = np.arange(len(klase))
    plt.xticks(tick_marks, klase)
    plt.yticks(tick_marks, klase)
    
    # Upisivanje brojeva unutar kvadrata
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
            
    plt.tight_layout()
    plt.ylabel('Stvarne klase')
    plt.xlabel('Predviđene klase')
    
    # Osiguravamo da checkpoints folder postoji pre nego što sačuvamo sliku
    os.makedirs('checkpoints', exist_ok=True)
    plt.savefig('checkpoints/confusion_matrix.png', dpi=300) 
    print("-> Matrica konfuzije je sačuvana kao 'checkpoints/confusion_matrix.png'")
    plt.show()