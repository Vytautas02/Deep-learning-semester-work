import numpy as np 
import torch # PyTorch deep learning biblioteka
import torch.nn as nn # Reikia kad CNNas veiktų :)
from torch.utils.data import (DataLoader, TensorDataset)# Reikia tensoriam
import matplotlib.pyplot as plt # Grafikam
import seaborn as sns # Irgi grafikam reikia
from scipy.io import loadmat # Matlabinių failų tvarkymas
from scipy.signal import (resample as signal_resample, butter, filtfilt) # Signalų apdorojimui
from sklearn.preprocessing import StandardScaler # Neveikiė normalizavimas be šito
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score, roc_curve, auc, precision_recall_curve, confusion_matrix, classification_report) # Evaluation metrics CNNui

plt.rcParams.update({"font.family": "Arial", "font.size": 12, "figure.dpi": 150}) # Grafikų formatavimas

# -------------------------------------------------------------------------------------------------------------------
# Duomenų nuskaitymas

data = loadmat("Database.mat") # Pasiimam failiuką
ECG = data["ECG"] # ECG
PPG = data["PPG"] # PPG
Labels = data["Labels"].squeeze() # Pasiimam anotacijas ir reikia squeez'o (?)
num_subjects = ECG.shape[0]

# print(f"\nSubjects: {num_subjects}")

# -------------------------------------------------------------------------------------------------------------------
# Downsamplinam
ECG = ECG[:, ::5] 
target_len = ECG.shape[1]

# -------------------------------------------------------------------------------------------------------------------
# Sulyginam kad tikrai vienodai būtų atskairų ECG ir PPG

PPG_resampled = np.zeros((num_subjects, target_len))# Naujas kintamasis PPG

for i in range(num_subjects):

    PPG_resampled[i] = signal_resample(PPG[i], target_len) # Resamplinam tokiu pačiu ilgiu kaip ECG

# -------------------------------------------------------------------------------------------------------------------
# ECG ir PPG filtro aprašymas (3 eilės butteworth tipo)

def bandpass_filter(signal, lowcut, highcut, fs,order=3):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist 
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal) # filtfilt kad fazę išsaugot

# -------------------------------------------------------------------------------------------------------------------
# ECG ir PPG filtravimas
FS = 100 # Diskretizavimo dažnis

# Ciklas kad eitu per visus pacientus
for i in range(num_subjects):

    # ECG 
    ECG[i] = bandpass_filter(ECG[i], lowcut=0.5, highcut=40, fs=FS)

    # PPG
    PPG_resampled[i] = bandpass_filter(PPG_resampled[i], lowcut=0.5, highcut=8, fs=FS)

# -------------------------------------------------------------------------------------------------------------------
# ECG and PPG sudėjimas į vieną kintamąjį
X = np.stack([ECG, PPG_resampled], axis=-1)

# -------------------------------------------------------------------------------------------------------------------
# Signalų padalinimas į langus (daugiau duomenų trainingui) 
def create_windows(signal, label, window=1500, stride=1500):

    Xw = [] # Kintamasis signalam
    yw = [] # Labels

    # Važiuojam per signalą kas 1500 ir imam duomenis
    for i in range(0, signal.shape[0] - window + 1, stride):
        Xw.append(signal[i:i+window])
        yw.append(label)
    return np.array(Xw), np.array(yw) 

# -------------------------------------------------------------------------------------------------------------------
# CNN modelio aprašymas

class CNN(nn.Module):
    def __init__(self, channels):

        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d( channels, 8, kernel_size=7, padding=3), # Pirmas besimokantis layeris 
            nn.ReLU(),# ReLU panaikina neigiamas vertes ir toliu perduoda tik teigiamas
            nn.MaxPool1d(2), # Kas antrą vertę tik atiduoda į priekį (gal :D)
            nn.Conv1d(8, 16, kernel_size=5, padding=2),# Antras besimokantis layeris 
            nn.BatchNorm1d(16), # Normalizavimas
            nn.ReLU(), # Vėl atmetam neigiamus
            nn.AdaptiveAvgPool1d(1) # suvidurkina kanalus į vieną skaičių (bet prarandam laiko ašį)
        )
        # Klasifikavimas
        self.classifier = nn.Sequential(
            nn.Linear(16, 8),# 16 neuronų į 8
            nn.ReLU(), # Vėl atmetam neigiamus
            nn.Linear(8, 2) # 8 neuronai į 2 galutiniam sprendimui
        )
    def forward(self, x):
        x = x.permute(0, 2, 1) # Konversija į [batch, channels, samples]
        x = self.features(x) # Extract features
        x = x.squeeze(-1) # Remove last dimension
        x = self.classifier(x) 
        return x # Rezultatas

subject_true = [] # Faktas (healthy arba congested)
subject_prob = [] # Spėjimai (tikimybės)
device = torch.device("cpu") # Visi skaiciavimai ant CPU (GPU neveikia kažkodėl)

# -------------------------------------------------------------------------------------------------------------------
# LEAVE-ONE-SUBJECT-OUT strategija validavimui

for test_subject in range(num_subjects):

    # Kad lengviau orientuotis būtų
    print("\n-------------------------------------------------")
    print(f"Pacientas nr. {test_subject+1}/{num_subjects}")
    print("-------------------------------------------------")

    train_subj = np.delete( X, test_subject, axis=0)
    test_subj = X[test_subject:test_subject+1]

    y_train_subj = np.delete( Labels, test_subject)
    y_test_subj = Labels[test_subject:test_subject+1]

    X_train = [] # Apmokymui
    y_train = [] # Validavimas

    # Einam per visus ir karpom
    for i in range(len(train_subj)):
        w, l = create_windows(train_subj[i], y_train_subj[i], window=1500, stride=1500)
        X_train.append(w) # Signalai
        y_train.append(l) # Labeliai

    X_train = np.concatenate(X_train) # viską sudedam 
    y_train = np.concatenate(y_train) 

    # Apmokymui
    X_test, y_test = create_windows(test_subj[0], y_test_subj[0], window=1500,stride=1500)

    print("Apmokymui:", len(X_train))
    print("Validavimui :", len(X_test))

    #-------------------------------------------------------------------------------------------------------------------
    # Duomenų normalizavimas (Gali būt kad čia negerai)

    scaler = StandardScaler()
    X_train_2d = X_train.reshape(-1, X_train.shape[-1])
    scaler.fit(X_train_2d)
    X_train = scaler.transform(X_train_2d).reshape(X_train.shape)
    X_test = scaler.transform(X_test.reshape(-1,X_test.shape[-1])).reshape(X_test.shape) 

    #-------------------------------------------------------------------------------------------------------------------
    # Verčiam duomenis į tensorius
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32) # Ampmokymo signalai
    y_train_t = torch.tensor(y_train, dtype=torch.long) # Apmokymo labeliai
    X_test_t = torch.tensor(X_test, dtype=torch.float32) # Validacijai

    # Suformuojam bendrą apmokymo datasetą
    dataset = TensorDataset(X_train_t, y_train_t)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Apmokymas pagal Adam optimizavimą
    model = CNN(channels=X.shape[-1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    #-------------------------------------------------------------------------------------------------------------------
    # Šitas section buvo pasiūlytas dėl stabilumo turint ne 50\50 datasetą, nors datasetas 50\50
    
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / class_counts
    class_weights = (class_weights / class_weights.sum())
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    #-------------------------------------------------------------------------------------------------------------------
    # Apmokymas

    EPOCHS = 7 # Tiek kartų sukasi per visą datasetą vienam pacientui

    model.train() 
    for epoch in range(EPOCHS):
        running_loss = 0 
        for xb, yb in loader:
            xb = xb.to(device) # paduodam signalus
            yb = yb.to(device) # paduodam labelius
            optimizer.zero_grad() # nunulinam grįžtamo ryšio gradientus, nes per skirtingas epochas skirtingi būna
            out = model(xb) # Skaičiuojam
            loss = loss_fn(out, yb) # Klaidų skaičiavimas
            loss.backward() # Sluoksnio svorių korekcija cia vyksta
            optimizer.step() 
            running_loss += loss.item()
        avg_loss = running_loss / len(loader) # Vidutinė klaida

        # Vienos epoch rezultatai
        print(
            f"Epoch {epoch+1:02d}/{EPOCHS} | "
            f"Loss: {avg_loss:.4f}"
        )

    # -------------------------------------------------------------------------------------------------------------------
    model.eval()

    with torch.no_grad():
        out = model(X_test_t.to(device))
        probs = torch.softmax(out,dim=1)[:, 1]
        probs = probs.cpu().numpy()

    # -------------------------------------------------------------------------------------------------------------------
    # SALIENCY MAPS vienam iš pasirinktų tiriamųjų (nr.20)
    
    if test_subject == 19:

        sample = X_test_t[0:1].to(device)
        sample.requires_grad = True 
        output = model(sample) 
        score = output[0, 1] 
        model.zero_grad() 
        score.backward() 
        saliency = sample.grad.data.abs().cpu().numpy()[0] 
        ecg_signal = sample.detach().cpu().numpy()[0, :, 0] 
        ppg_signal = sample.detach().cpu().numpy()[0, :, 1] 
        ecg_saliency = saliency[:, 0] 
        ppg_saliency = saliency[:, 1] 
        ecg_saliency /= ecg_saliency.max() 
        ppg_saliency /= ppg_saliency.max() 
        
        plt.figure(figsize=(12,4)) # Inicijuojam grafiką
        plt.scatter(np.arange(len(ecg_signal)), ecg_signal, c=ecg_saliency, cmap="hot", s=8) # Saliency ECG su spektru
        plt.colorbar(label="Importance") # Spektro skalė
        plt.title("ECG Saliency Heatmap")  
        plt.xlabel("Samples") # X ašis
        plt.ylabel("Amplitude") # Y ašis
        plt.grid() # Tinklelis

        # Saliency PPG su spektru
        plt.figure(figsize=(12,4))  # Inicijuojam grafiką
        plt.scatter(np.arange(len(ppg_signal)), ppg_signal, c=ppg_saliency, cmap="hot", s=8)
        plt.colorbar(label="Importance") # Spektro skalė
        plt.title("PPG Saliency Heatmap") # Pavadinimas
        plt.xlabel("Samples") # X ašis
        plt.ylabel("Amplitude") # Y ašis
        plt.grid() # Tinklelis

    # -------------------------------------------------------------------------------------------------------------------
    # Vieno paciento CNN apskaičiuotos tikimybės

    subject_probability = np.median(probs) # Vidutinė tikimybė per visus langus
    subject_prob.append( subject_probability)# Tikimybė
    subject_true.append(y_test[0])# Label

# -------------------------------------------------------------------------------------------------------------------
# Galutinaiai įvertinimai ir sprendimas healthy ar congested

# Pasidarom matricą
subject_prob = np.array(subject_prob)
subject_true = np.array(subject_true)

THRESHOLD = 0.5 # Riba (kol kas 0.5)

subject_pred = (subject_prob >= THRESHOLD).astype(int) # Sprendimas 0 arba 1

# -------------------------------------------------------------------------------------------------------------------
# Evaluation metrics skaičiavimas

acc = accuracy_score( subject_true, subject_pred) # Bendras tikslumas modelio
bal_acc = balanced_accuracy_score(subject_true, subject_pred) # Balanced accuracy
auc_score = roc_auc_score(subject_true, subject_prob) # ROC AUC įvertis

# Atspausdinam viską konsolėj
print("Final Results")
print(f"Accuracy:           {acc:.4f}")
print(f"Balanced Accuracy:  {bal_acc:.4f}")
print(f"AUC:                {auc_score:.4f}")

# -------------------------------------------------------------------------------------------------------------------
# Confusion matrix skaičiavimai

# CM sudėjimas iš teisingų ir tikimybių
cm = confusion_matrix(subject_true, subject_pred)
tn, fp, fn, tp = cm.ravel() # True ir false positve, true ir false negative
print("\nClassification Report:\n") # Galutinis evaluation metrics
print(classification_report(subject_true, subject_pred, target_names=["Healthy", "Congestion"]))

# -------------------------------------------------------------------------------------------------------------------
# Kiekvieno subjecto tikimybė LOSO
print("Visi tiriamieji")
for i in range(len(subject_prob)): # Į konsolę pavarom lentelę
    print(f"Subject {i:02d} | " f"True={subject_true[i]} | " f"Prob={subject_prob[i]:.4f}")

# -------------------------------------------------------------------------------------------------------------------
# Receiver Operating Curve kreivės skaičiavimas

fpr, tpr, _ = roc_curve(subject_true, subject_prob) # Skaičiuojam kreivę
roc_auc = auc(fpr, tpr) # ROC AUC skaičiavimas

plt.figure(figsize=(6,5)) # grafiko inicijavimas
plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.3f}")# Brižom
plt.plot([0,1], [0,1], '--')# Atsitiktinis spėjimas 50/50
plt.xlabel("False Positive Rate") # X ašis
plt.ylabel("True Positive Rate") # Y ašis
plt.title("ROC Curve") # Pavadinimas
plt.legend() # Legenda
plt.grid() # Sietka

# -------------------------------------------------------------------------------------------------------------------
# Precision-recall kreivės skaičiavimas

precision, recall, _ = precision_recall_curve(subject_true, subject_prob)
pr_auc = auc(recall, precision) # Skaičiuojam AUC

plt.figure(figsize=(6,5)) # Inicijuojam grafiką
plt.plot(recall, precision, linewidth=2, label=f"PR AUC = {pr_auc:.3f}") # Braižom kreivę
plt.xlabel("Recall") # X ašis
plt.ylabel("Precision") # Y ašis
plt.title("Precision-Recall Curve") # Grafiko pavadinimas
plt.legend() # Uždedam legendą 
plt.grid() # Tinklelis (nu kad gražiau būtų :D)

# -------------------------------------------------------------------------------------------------------------------
# Confusion matrix grafikas

plt.figure(figsize=(5,4)) # Sukuriam grafiką
sns.heatmap( cm, annot=True, fmt="d", cmap="Blues", xticklabels=[ "Healthy", "Congestion"], yticklabels=["Healthy", "Congestion"])
plt.xlabel("Predicted") # X ašis
plt.ylabel("True") # Y ašis
plt.title("Confusion Matrix") # Grafiko pavadinimas
plt.show() # Parodom visus braižomus grafikus pačioj pabaigoj
# -------------------------------------------------------------------------------------------------------------------