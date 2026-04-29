# Face Demographics Recognition

This repository contains a PyTorch-based deep learning project designed to predict three primary demographic attributes from facial images: **Age**, **Race**, and **Gender**. 

The model utilizes a multi-task learning approach where a shared Convolutional Neural Network (CNN) backbone extracts features, which are then passed into three separate feed-forward neural network heads to predict each attribute simultaneously.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Inference / Prediction](#inference--prediction)
- [File Structure](#file-structure)

## Project Overview

The goal of this project is to create an efficient and accurate multi-output classification/regression model. 
- **Age**: Treated as a regression problem. Evaluated using Mean Absolute Error (MAE).
- **Race**: Treated as a 7-class classification problem. Evaluated using Accuracy.
- **Gender**: Treated as a binary classification problem. Evaluated using Accuracy.

## Dataset

This project is built around the **FairFace** dataset, which is designed to be racially balanced. 
The expected dataset format involves images located in directories (e.g., `train/`, `val/`) alongside CSV label files:
- `fairface_label_train.csv`
- `fairface_label_val.csv`

### Label Mappings
The custom `FairFaceDataset` class (in `dataset.py`) automatically handles the following conversions:
* **Race** (7 classes): `White` (0), `Black` (1), `Indian` (2), `East Asian` (3), `Southeast Asian` (4), `Middle Eastern` (5), `Latino_Hispanic` (6).
* **Age** (Regression): Age brackets are converted to numerical midpoints (e.g., '20-29' becomes 24.5, 'more than 70' becomes 75.0).
* **Gender** (Binary): `Male` (0), `Female` (1).

## Architecture

The model (`FaceDemographicsNet` in `initial.py`) expects a standard `128x128` RGB image input.

**Shared Feature Extractor:**
- 3 Convolutional Blocks (Conv2d -> ReLU -> MaxPool2d)
- Channels progress: 3 -> 32 -> 64 -> 128

**Task-Specific Heads:**
- **Age Head**: `Linear(Flattened) -> ReLU -> Dropout(0.5) -> Linear(1)`
- **Race Head**: `Linear(Flattened) -> ReLU -> Dropout(0.5) -> Linear(7)`
- **Gender Head**: `Linear(Flattened) -> ReLU -> Dropout(0.5) -> Linear(2)`

## Requirements

Ensure you have a working Python environment with PyTorch installed. Common dependencies include:
- `torch`
- `torchvision`
- `pandas`
- `Pillow` (PIL)
- `tqdm`

You can install them via pip:
```bash
pip install torch torchvision pandas Pillow tqdm
```

## Usage

### Training
To train the model from scratch, execute the `train.py` script. The training pipeline will automatically use a CUDA-enabled GPU if available.

```bash
python train.py
```
- By default, it runs for **10 epochs** with a **batch size of 32** and learning rate of `1e-3`.
- Model checkpoints (e.g., `model_epoch_1.pth`) are saved locally after every epoch.
- The combined loss is calculated as: `(Age MSE Loss * 0.1) + Race CE Loss + Gender CE Loss`.

### Evaluation
To evaluate a trained model on the validation dataset (`fairface_label_val.csv`), run `evaluate.py`. 

```bash
python evaluate.py
```
This script computes and prints:
- Age Mean Absolute Error (MAE) in years.
- Race prediction accuracy (%).
- Gender prediction accuracy (%).

*Note: By default, it expects a checkpoint named `model_epoch_10.pth`. You can modify the `model_path` argument in the script if needed.*

### Inference / Prediction
You can run inferences on individual images using the interactive `predict.py` script.

```bash
python predict.py
```
When prompted, type or paste the path to an image file. The model will output the predicted age (in years), race, and gender. Type `q` or `quit` to exit.

## File Structure

```text
recognition_proj/
├── dataset.py               # Custom PyTorch Dataset (FairFaceDataset)
├── evaluate.py              # Script to evaluate model accuracy & MAE
├── initial.py               # Defines the FaceDemographicsNet architecture
├── predict.py               # Interactive CLI for running inference on images
├── train.py                 # Training loop and optimization logic
├── fairface_label_train.csv # Training labels (CSV)
├── fairface_label_val.csv   # Validation labels (CSV)
├── train/                   # Directory containing training images
├── val/                     # Directory containing validation images
└── README.md                # Project documentation
```
