# EEG-Based Cognitive State Classification Using Machine Learning

## Project Overview
This project implements an EEG-based cognitive state classification system using machine learning techniques. EEG signals are preprocessed, segmented into fixed-length epochs, and transformed into frequency-domain features. The extracted features are then used to classify cognitive engagement levels using Support Vector Machine (SVM) and Random Forest classifiers.

## Objectives
- Load and preprocess EEG data from EDF files.
- Remove noise using band-pass and notch filtering.
- Segment EEG signals into 2-second epochs.
- Extract spectral band power features (Delta, Theta, Alpha, and Beta).
- Compute the Beta/Theta ratio as an indicator of cognitive engagement.
- Train and compare SVM and Random Forest classifiers.
- Evaluate model performance using accuracy, confusion matrix, and classification reports.

## Methodology
1. Load EEG recordings using the MNE-Python library.
2. Apply signal preprocessing:
   - Band-pass filtering (1–40 Hz)
   - 50 Hz notch filtering
3. Segment EEG signals into fixed-length epochs.
4. Extract frequency band power features using Welch's Power Spectral Density (PSD) method.
5. Generate labels based on the median Beta/Theta ratio.
6. Train machine learning models using:
   - Support Vector Machine (SVM)
   - Random Forest
7. Evaluate classification performance and visualize feature distributions.

## Technologies Used
- Python
- MNE-Python
- NumPy
- SciPy
- Matplotlib
- Scikit-learn

## Machine Learning Models
- Support Vector Machine (SVM)
- Random Forest Classifier

## Output
The system predicts whether an EEG segment represents:
- High Cognitive Engagement
- Low Cognitive Engagement

It also provides:
- Classification Accuracy
- Confusion Matrix
- Classification Report
- Feature Distribution Visualizations

## Applications
- Brain-Computer Interfaces (BCI)
- Cognitive workload assessment
- Attention monitoring
- Neurofeedback systems
- Medical and neuroscience research
