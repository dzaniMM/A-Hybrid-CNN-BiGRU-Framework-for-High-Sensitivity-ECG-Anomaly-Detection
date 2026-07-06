import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Ako se broj kanala ili dimenzija menja, moramo prilagoditi i 'skip' vezu
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out

class MITBIHNet(nn.Module):
    def __init__(self):
        super(MITBIHNet, self).__init__()
        # Ulaz: (batch, 1, 187)

        self.init_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        
        # Rezidualni blokovi koji postepeno povećavaju broj kanala (feature-a)
        self.layer1 = ResidualBlock1D(32, 32, stride=1)
        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2) # Smanjuje vremensku dimenziju
        
        self.layer2 = ResidualBlock1D(32, 64, stride=1)
        self.pool2 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)
        
        self.layer3 = ResidualBlock1D(64, 128, stride=1)
        self.pool3 = nn.AdaptiveAvgPool1d(1) # Sažima celu vremensku osu na 1 vrednost po kanalu
        
        # Klasifikacioni sloj (5 klasa aritmija)
        self.fc = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 5)
        )

    def forward(self, x):
        x = self.init_conv(x)
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = self.pool3(self.layer3(x))
        x = x.view(x.size(0), -1) # Flatten (Flattening) pred Fully Connected sloj
        x = self.fc(x)
        return x
    


class MITBIH_CNN_GRU(nn.Module):
    def __init__(self, hidden_size=64, num_layers=1):
        super(MITBIH_CNN_GRU, self).__init__()
        
        # 1. CNN blok za ekstrakciju karakteristika (Feature Extraction)
        self.init_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        
        self.layer1 = ResidualBlock1D(32, 32, stride=1)
        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2) # Dužina pada sa 187 na ~94
        
        self.layer2 = ResidualBlock1D(32, 64, stride=1)
        self.pool2 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2) # Dužina pada sa ~94 na ~47
        
        # Nakon pool2, oblik tenzora je (batch_size, 64_kanala, 47_vremenskih_koraka)
        
        # 2. GRU Blok
        # PyTorch GRU očekuje ulaz oblika (batch_size, seq_len, input_size) kada je batch_first=True.
        # Naš seq_len će biti 47 (vremenski koraci), a input_size je 64 (broj kanala iz CNN-a).
        self.gru = nn.GRU(
            input_size=64, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True,
            bidirectional=False # Može biti i True ako želimo dvosmerni kontekst
        )
        
        # 3. Klasifikator
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 5)
        )

    def forward(self, x):
        # Prolaz kroz CNN
        x = self.init_conv(x)
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x)) # Oblik: (batch, 64, 47)
        
        # Permutacija dimenzija za GRU: (batch, channels, seq_len) -> (batch, seq_len, channels)
        x = x.permute(0, 2, 1) # Oblik: (batch, 47, 64)
        
        # Prolaz kroz GRU
        # out: (batch, seq_len, hidden_size)
        # _ (hn): skriveno stanje iz poslednjeg koraka
        out, _ = self.gru(x)
        
        # Uzimamo izlaz samo iz poslednjeg vremenskog koraka (last time step)
        out = out[:, -1, :] # Oblik: (batch, hidden_size)
        
        # Klasifikacija
        x = self.fc(out)
        return x
    
class MITBIH_BiGRU_Max(nn.Module):
    def __init__(self, hidden_size=64, num_layers=1):
        super(MITBIH_BiGRU_Max, self).__init__()
        
        # 1. CNN ekstrakcija (zadržavamo istu bazu radi fer poređenja)
        self.init_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        self.layer1 = ResidualBlock1D(32, 32, stride=1)
        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)
        
        self.layer2 = ResidualBlock1D(32, 64, stride=1)
        self.pool2 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)
        
        # 2. Dvosmerni GRU
        # bidirectional=True šalje signal i s leva na desno i s desna na levo
        self.gru = nn.GRU(
            input_size=64, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True,
            bidirectional=True 
        )
        
        # Klasifikator - prima hidden_size * 2 jer dvosmerni GRU spaja (konkatenuje) izlaze iz oba smera
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 5)
        )

    def forward(self, x):
        # Prolaz kroz CNN (batch, 1, 187) -> (batch, 64, 47)
        x = self.init_conv(x)
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        
        # Priprema za GRU: (batch, seq_len, channels) -> (batch, 47, 64)
        x = x.permute(0, 2, 1)
        
        # Prolaz kroz BiGRU -> out ima oblik (batch, 47, hidden_size * 2)
        out, _ = self.gru(x)
        
        # ZAMENA ZA POSLEDNJI KORAK: Global Max Pooling preko vremenske ose (dimenzija 1)
        # Ovim izvlačimo najistaknutije morfološke karakteristike iz bilo kog dela otkucaja
        out, _ = torch.max(out, dim=1) # Oblik postane: (batch, hidden_size * 2)
        
        # Klasifikacija
        x = self.fc(out)
        return x

    

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Multi-class Focal Loss implementacija.
        Args:
            alpha (Tensor): Tenzor veličine [num_classes] sa težinama za svaku klasu.
            gamma (float): Faktor fokusiranja. Veća vrednost jače smanjuje doprinos lakih uzoraka.
            reduction (str): 'mean' ili 'sum'.
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Računamo standardni log_softmax za ulaze
        log_p = F.log_softmax(inputs, dim=1)
        
        # Izvlačimo logaritme verovatnoća za tačne klase (tzv. p_t)
        log_p_t = log_p.gather(1, targets.view(-1, 1)).view(-1)
        p_t = torch.exp(log_p_t)
        
        # Glavna jednačina za Focal Loss: -(1 - p_t)^gamma * log(p_t)
        loss = -1 * (1 - p_t) ** self.gamma * log_p_t
        
        # Ako imamo definisan alpha balansni faktor, primenjujemo ga
        if self.alpha is not None:
            # Selektujemo alpha vrednost koja odgovara tačnoj klasi svakog uzorka
            alpha_t = self.alpha.gather(0, targets)
            loss = alpha_t * loss
            
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss