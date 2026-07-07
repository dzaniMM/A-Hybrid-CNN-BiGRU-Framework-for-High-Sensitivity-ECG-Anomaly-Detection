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
        
        # Ako se broj kanala ili dimenzija menja, prilagođavamo 'skip' vezu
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
        # Ulazne dimenzije: (batch, 1, 187)

        self.init_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        
        # Rezidualni blokovi sa postepenim povećanjem broja kanala
        self.layer1 = ResidualBlock1D(32, 32, stride=1)
        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2) 
        
        self.layer2 = ResidualBlock1D(32, 64, stride=1)
        self.pool2 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)
        
        self.layer3 = ResidualBlock1D(64, 128, stride=1)
        self.pool3 = nn.AdaptiveAvgPool1d(1)
        
        # Klasifikacioni sloj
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
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
    

class MITBIH_CNN_GRU(nn.Module):
    def __init__(self, hidden_size=64, num_layers=1):
        super(MITBIH_CNN_GRU, self).__init__()
        
        self.init_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        
        self.layer1 = ResidualBlock1D(32, 32, stride=1)
        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)
        
        self.layer2 = ResidualBlock1D(32, 64, stride=1)
        self.pool2 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)
        
        # Jednosmerni GRU Blok
        self.gru = nn.GRU(
            input_size=64, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True,
            bidirectional=False
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 5)
        )

    def forward(self, x):
        x = self.init_conv(x)
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = x.permute(0, 2, 1) 
        out, _ = self.gru(x)
        out = out[:, -1, :] 
        x = self.fc(out)
        return x

    
class MITBIH_BiGRU_Max(nn.Module):
    def __init__(self, hidden_size=64, num_layers=1):
        super(MITBIH_BiGRU_Max, self).__init__()
        
        # 1. CNN baza (zadržana stabilna dubina kanala do 64)
        self.init_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        self.layer1 = ResidualBlock1D(32, 32, stride=1)
        self.pool1 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)
        
        self.layer2 = ResidualBlock1D(32, 64, stride=1)
        self.pool2 = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)
        
        # 2. Dvosmerni GRU (Vraćeno čvrsto na stare podrazumevane parametre)
        self.gru = nn.GRU(
            input_size=64, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True,
            bidirectional=True 
        )
        
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 5)
        )

    def forward(self, x):
        x = self.init_conv(x)
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        
        x = x.permute(0, 2, 1)
        out, _ = self.gru(x)
        
        # Global Max Pooling preko vremenske ose
        out, _ = torch.max(out, dim=1)
        
        x = self.fc(out)
        return x


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        log_p = F.log_softmax(inputs, dim=1)
        log_p_t = log_p.gather(1, targets.view(-1, 1)).view(-1)
        p_t = torch.exp(log_p_t)
        
        loss = -1 * (1 - p_t) ** self.gamma * log_p_t
        
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            loss = alpha_t * loss
            
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss