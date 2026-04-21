# Occlusion-Driven-Object-Detection-and-Localization

This repository contains PyTorch Lightning implementation for an Object Detection and Localization algorithm by occluding parts of the image.

## System Requirements

### Hardware
- **GPU**: NVIDIA GPU with CUDA support (recommended)

### Software
- **Python**: 3.8 or higher
- **CUDA**: 11.0 or higher (if using GPU)

## Dependencies

### Required Libraries

```bash
torch>=2.0.0
torchvision>=0.15.0
pytorch-lightning>=2.0.0
numpy
matplotlib
seaborn
scikit-learn
pandas
scipy
```

### Installation

Install all dependencies using pip:

```bash
pip install torch torchvision pytorch-lightning numpy matplotlib seaborn scikit-learn pandas scipy
```

Or use the conda environment:

```bash
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
pip install pytorch-lightning matplotlib seaborn scikit-learn pandas scipy
```

## Project Structure

```
.
├── train_mlp_cnn1d.py    # MLP and CNN1D training script
├── train_vgg16.py         # VGG16 transfer learning script
├── occlusion.py           # Occlusion sensitivity analysis
├── checkpoints/           # Saved model checkpoints (auto-generated)
├── logs/                  # Training logs (auto-generated)
└── README.md
```

## Usage

### 1. Training Models

#### Train MLP and CNN1D
```bash
python train_mlp_cnn1d.py
```

**Outputs:**
- Model checkpoints in `checkpoints/MLP/` and `checkpoints/CNN1D/`
- Training logs in `logs/`
- Confusion matrices: `confusion_matrix_MLP.png`, `confusion_matrix_CNN1D.png`
- Training plots: `MLP_training_plots.png`, `CNN1D_training_plots.png`
- Results summary (includes total parameters and training time): `training_comparison_results.csv`

#### Train VGG16
```bash
python train_vgg16.py
```

**Outputs:**
- Model checkpoint in `checkpoints/VGG16/`
- Training logs in `logs/`
- Confusion matrix: `confusion_matrix_VGG16.png`
- Training plots: `VGG16_training_plots.png`
- Results summary: `vgg16_results.csv`
- Total parameters and training time are printed on the console

### 2. Occlusion Sensitivity Analysis

After training a model, run occlusion analysis:

```bash
python occlusion.py
```

**Configuration:**
- By default, analyzes the VGG16 model
- To analyze MLP or CNN1D, **check comments in the code** for required changes:
  - Update `CHECKPOINT_PATH` variable
  - Update model import and loading
  - Change image resize from 224 to 32
  - Change occlusion size and stride from 16 to 4

**Output:**
- Visualization: `occlusion.png` (original image, sensitivity map, heatmap overlay)

## GPU Support

The code automatically detects and uses available GPUs:

- **Multi-GPU**: Automatically uses all available GPUs with distributed training
- **Single GPU**: Uses one GPU if available
- **CPU**: Falls back to CPU if no GPU is available

## Dataset

The CIFAR-10 dataset is automatically downloaded on first run:
- **Training set**: 50,000 images (split into 45k train / 5k validation)
- **Test set**: 10,000 images

## Notes

- Training uses early stopping (patience=5) based on validation accuracy
- Training logs are saved in CSV format for easy analysis

## Troubleshooting

### Out of Memory (OOM) Errors
- Reduce `BATCH_SIZE` in the training scripts
- Reduce `NUM_WORKERS`

### Slow Training
- Increase `NUM_WORKERS` for faster data loading
