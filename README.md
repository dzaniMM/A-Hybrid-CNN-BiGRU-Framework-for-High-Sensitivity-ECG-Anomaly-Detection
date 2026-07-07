# Klasifikacija EKG Signala pomoću Hibridnih Dubokih Mreža (MIT-BIH Dataset)

Ovaj repozitorijum sadrži izvorni kôd i skripte za treniranje i evaluaciju hibridnih modela dubokog učenja (CNN + BiGRU) nad MIT-BIH Arrhythmia datasetom. Kompletan teorijski pregled, analiza rezultata, grafikoni i interaktivna poređenja modela nalaze se unutar Jupyter Notebook-a.

---

### Instalacija i Priprema Okruženja

### 1. Kloniranje projekta i kreiranje virtuelnog okruženja
```bash
git clone <url-tvog-repozitorijuma>
cd projekat_neuronske
python3 -m venv cuda_venv
source cuda_venv/bin/activate
# Za sisteme sa NVIDIA GPU podrškom (CUDA 12.1):
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

# Za instalaciju ostalih zavisnosti:
pip install pandas numpy scikit-learn matplotlib tqdm ipywidgets
```

projekat_neuronske/
├── data/
│   ├── mitbih_train.csv
│   └── mitbih_test.csv

### 2. Treniranje i evaluacija modela


```bash
python train.py
python evaluate.py
```

### 3. Interaktivna analiza

U notebook-u je moguce pomeranje praga za klasu N i pracenje kako to itice na matricu konfuzije F1 score i recall klasa 

