# Urban Sound Classification

An end-to-end audio classification project built on the UrbanSound8K dataset. This notebook compares classical machine learning models against a convolutional neural network for recognizing environmental sounds from short audio clips.

The project combines feature engineering, supervised learning, unsupervised clustering, model explainability, and visualization in a single workflow. The strongest result comes from an SVM trained on hand-crafted acoustic features, outperforming the CNN baseline in this setup.

## Project Overview

This notebook-based project explores how well different modeling strategies can classify urban sound events such as sirens, drilling, dog barks, and street music.

The workflow includes:

- Loading UrbanSound8K metadata and audio files
- Extracting MFCC, chroma, and spectral contrast features
- Training and evaluating SVM, Random Forest, and XGBoost classifiers
- Building a CNN on mel-spectrogram representations using PyTorch
- Running K-Means clustering on MFCC features for unsupervised analysis
- Using LIME to explain individual model predictions
- Visualizing model comparison, spectrograms, confusion matrix, and feature importance

## Dataset

This project uses the UrbanSound8K dataset, a benchmark collection of 8,732 labeled urban audio clips across 10 sound classes.

Dataset source:

- Kaggle: https://www.kaggle.com/datasets/chrisfilo/urbansound8k

Expected dataset structure in the notebook:

- `UrbanSound8K.csv` metadata file
- Fold-based audio folders such as `fold1`, `fold2`, ..., `fold10`

The notebook currently reads the dataset from a local Windows path:

```python
DATASET_PATH = r'C:\Users\aadit\Downloads\sound'
```

Before running the notebook on another machine, update this path to your local dataset directory.

## Feature Engineering

Each audio clip is processed with `librosa` and converted into a 32-dimensional feature vector:

- 13 MFCC coefficients
- 12 chroma features
- 7 spectral contrast features

These features are designed to capture complementary information about timbre, harmonic content, and spectral texture. In this project, they proved highly effective for classical ML models.

## Models Evaluated

### Classical Machine Learning

- SVM with RBF kernel
- Random Forest
- XGBoost

### Deep Learning

- CNN trained on mel-spectrogram inputs

The CNN uses three convolutional blocks followed by fully connected layers and dropout regularization. Spectrograms are padded or truncated to a fixed shape before training.

## Results

The notebook reports the following headline performance:

| Model | Accuracy |
| --- | ---: |
| SVM | 0.926 |
| Random Forest | 0.905 |
| XGBoost | 0.902 |
| CNN | 0.828 |

Key takeaways:

- The SVM delivered the best overall performance.
- Hand-crafted audio features were strong enough to outperform the CNN baseline.
- Ensemble models also performed well and remained close to the top result.
- The CNN underperformed relative to classical models, suggesting that the current spectrogram pipeline and training setup leave room for improvement.

The notebook also computes weighted F1 scores and visual model comparisons.

## Visual Analysis

The final section of the notebook includes:

- A bar chart comparing model accuracy and F1
- A sample mel-spectrogram
- A Random Forest confusion matrix
- Top feature importance rankings from the Random Forest model

The feature importance analysis highlights MFCC and spectral contrast features as major contributors to classification quality.

![Project Screenshot](<Screenshot 2026-03-11 153623.png>)

## Explainability and Unsupervised Analysis

In addition to supervised classification, the project includes two analysis components:

- `KMeans` clustering on MFCC features to examine natural group structure in the data
- `LIME` explanations to understand which engineered features influence individual predictions

This makes the notebook more than a pure benchmarking exercise. It also investigates interpretability and structure in the feature space.

## Tech Stack

- Python
- Jupyter Notebook
- NumPy
- pandas
- matplotlib
- seaborn
- librosa
- scikit-learn
- XGBoost
- PyTorch
- LIME

## How To Run

1. Install the required Python packages.
2. Download and extract UrbanSound8K.
3. Update `DATASET_PATH` in the notebook to match your local dataset location.
4. Open `Urban_Sound_Classification.ipynb`.
5. Run the notebook cells in order.

Example package installation:

```bash
pip install numpy pandas matplotlib seaborn tqdm librosa scikit-learn xgboost torch lime jupyter
```

## Repository Structure

```text
.
|-- Urban_Sound_Classification.ipynb
```
## Summary

This project shows that carefully engineered acoustic features can be highly competitive for urban sound classification. In this experiment, classical ML methods, especially SVM, outperformed the CNN baseline and produced strong, interpretable results on UrbanSound8K.
