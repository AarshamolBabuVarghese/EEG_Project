# ==========================================================
# EEG BASED COGNITIVE STATE CLASSIFICATION USING ML
# ==========================================================

import mne
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------------------------------------------------
# 1. LOAD EEG DATA
# ----------------------------------------------------------
raw = mne.io.read_raw_edf(
    r"C:\Users\aarsh\Videos\EEG_Project\files\S001\S001R01.edf",
    preload=True,
    verbose=False
)

print(raw)

# ----------------------------------------------------------
# 2. PREPROCESSING
# ----------------------------------------------------------
raw.filter(1, 40)        # Bandpass filter
raw.notch_filter(50)    # Powerline noise removal

# Optional visualization
raw.plot_psd()

# ----------------------------------------------------------
# 3. EPOCHING (2-second windows)
# ----------------------------------------------------------
epochs = mne.make_fixed_length_epochs(raw, duration=2, preload=True)
data = epochs.get_data()   # (n_epochs, n_channels, n_times)

sf = int(raw.info['sfreq'])  # Sampling frequency

# ----------------------------------------------------------
# 4. BANDPOWER FUNCTION
# ----------------------------------------------------------
def bandpower(signal, sf, band):
    freqs, psd = welch(signal, sf, nperseg=sf * 2)
    idx = np.logical_and(freqs >= band[0], freqs <= band[1])
    return np.mean(psd[idx])

# ----------------------------------------------------------
# 5. FEATURE EXTRACTION (MULTI-BAND, SINGLE CHANNEL)
# ----------------------------------------------------------
bands = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30)
}

features = []

for epoch in data:
    ch_signal = epoch[0]  # Using channel 0
    feature_vector = []

    for band in bands.values():
        feature_vector.append(bandpower(ch_signal, sf, band))

    # Beta / Theta ratio
    ratio = feature_vector[3] / (feature_vector[1] + 1e-6)
    feature_vector.append(ratio)

    features.append(feature_vector)

features = np.array(features)

# ----------------------------------------------------------
# 6. LABEL CREATION (MEDIAN THRESHOLD)
# ----------------------------------------------------------
ratio_feature = features[:, -1]
threshold = np.median(ratio_feature)
labels = (ratio_feature > threshold).astype(int)

print("Label distribution:", np.unique(labels, return_counts=True))

# ----------------------------------------------------------
# 7. TRAIN-TEST SPLIT
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    features,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# ----------------------------------------------------------
# 8. SUPPORT VECTOR MACHINE (SVM)
# ----------------------------------------------------------
svm_model = SVC(kernel="rbf")
svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)

print("\nSVM Accuracy:", svm_acc)
print("SVM Confusion Matrix:\n", confusion_matrix(y_test, svm_pred))
print("SVM Classification Report:\n", classification_report(y_test, svm_pred))

# ----------------------------------------------------------
# 9. RANDOM FOREST (COMPARISON MODEL)
# ----------------------------------------------------------
rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:", rf_acc)
print("RF Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("RF Classification Report:\n", classification_report(y_test, rf_pred))

# ----------------------------------------------------------
# 10. FEATURE VISUALIZATION
# ----------------------------------------------------------
plt.figure()
plt.hist(features[:, 1], bins=30)
plt.title("Theta Power Distribution")
plt.xlabel("Power")
plt.ylabel("Count")
plt.show()

plt.figure()
plt.hist(features[:, 3], bins=30)
plt.title("Beta Power Distribution")
plt.xlabel("Power")
plt.ylabel("Count")
plt.show()

plt.figure()
plt.hist(ratio_feature, bins=30)
plt.title("Beta/Theta Ratio Distribution")
plt.xlabel("Ratio")
plt.ylabel("Count")
plt.show()

# ----------------------------------------------------------
# 11. SAMPLE PREDICTION
# ----------------------------------------------------------
sample = X_test[0].reshape(1, -1)
prediction = svm_model.predict(sample)

if prediction[0] == 1:
    print("Predicted State: HIGH COGNITIVE ENGAGEMENT")
else:
    print("Predicted State: LOW COGNITIVE ENGAGEMENT")