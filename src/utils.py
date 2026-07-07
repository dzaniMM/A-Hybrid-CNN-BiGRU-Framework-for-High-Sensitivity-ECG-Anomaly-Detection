import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

def generate_evaluation_report(model, dataloader, device, loss_name="Standard"):
    """
    Standardna evaluacija modela (argmax) sa automatskim čuvanjem 
    unikatne slike matrice konfuzije za svaku arhitekturu i svaku funkciju gubitka.
    """
    model.eval()
    all_preds = []
    all_targets = []
    model_name = model.__class__.__name__
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            
            # Standardni argmax bez ikakvih pragova
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.detach().cpu().numpy())
            all_targets.extend(targets.numpy())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    klase = ['N', 'S', 'V', 'F', 'Q']
    print(f"\n=== CLASSIFICATION REPORT FOR {model_name} ({loss_name}) ===")
    print(classification_report(all_targets, all_preds, target_names=klase, zero_division=0))
    
    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1, 2, 3, 4])
    
    plt.close('all') 
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    
    # Dinamički naslov koji ispisuje i model i funkciju gubitka
    ax.set_title(f'Matrica konfuzije: {model_name}\n(Gubitak: {loss_name} | Standardni Argmax)')
    fig.colorbar(im, ax=ax)
    
    tick_marks = np.arange(len(klase))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(klase)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(klase)
    
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
            
    ax.set_ylabel('Stvarne klase')
    ax.set_xlabel('Predviđene klase')
    fig.tight_layout()
    
    os.makedirs("checkpoints", exist_ok=True)
    # Sada loss_name bezbedno ulazi u naziv fajla i sprečava prepisivanje slika
    putanja_slike = os.path.join("checkpoints", f"confusion_matrix_{model_name}_{loss_name}.png")
    plt.savefig(putanja_slike, dpi=300)
    print(f"-> Standardna matrica uspešno sačuvana na: {putanja_slike}")
    plt.show()