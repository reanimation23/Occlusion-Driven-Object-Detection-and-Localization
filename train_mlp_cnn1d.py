import os
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision import transforms
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import time
import pandas as pd
import csv

# Configuration
DATA_DIR = os.path.dirname(os.path.abspath(__file__)) # Save everything in current folder
BATCH_SIZE = 128
NUM_WORKERS = 4
ACCELERATOR = "gpu" if torch.cuda.is_available() else "cpu"
DEVICES = torch.cuda.device_count() if torch.cuda.is_available() else 1
STRATEGY = "auto"
MAX_EPOCHS = 30
LEARNING_RATE = 1e-3

# Data module
class CIFAR10DataModule(pl.LightningDataModule):
    def __init__(self, data_dir=DATA_DIR, batch_size=BATCH_SIZE):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        
        # Training transform with data augmentation
        self.transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),  # Horizontal flip
            transforms.RandomCrop(32, padding=4),    # Random crop with padding
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        
        # Validation/Test transform without augmentation
        self.transform_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])

    # Download Data
    def prepare_data(self):
        torchvision.datasets.CIFAR10(root=self.data_dir, train=True, download=True)
        torchvision.datasets.CIFAR10(root=self.data_dir, train=False, download=True)

   # For early stopping
    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            # Use transform_train for training data
            cifar_full = torchvision.datasets.CIFAR10(root=self.data_dir, train=True, transform=self.transform_train)
            self.cifar_train, self.cifar_val = random_split(cifar_full, [45000, 5000])
            
            # Apply validation transform to validation set
            self.cifar_val.dataset = torchvision.datasets.CIFAR10(root=self.data_dir, train=True, transform=self.transform_val)

        if stage == 'test' or stage is None:
            # Use transform_val for test data
            self.cifar_test = torchvision.datasets.CIFAR10(root=self.data_dir, train=False, transform=self.transform_val)

    def train_dataloader(self):
        return DataLoader(
            self.cifar_train, 
            batch_size=self.batch_size, 
            num_workers=NUM_WORKERS, 
            shuffle=True,
            pin_memory=True,
            persistent_workers=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.cifar_val, 
            batch_size=self.batch_size, 
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.cifar_test, 
            batch_size=self.batch_size, 
            num_workers=NUM_WORKERS,
            pin_memory=True
        )

# Define the lightning module
class BaseLitModel(pl.LightningModule):
    def __init__(self, lr=LEARNING_RATE):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.loss_fn = nn.CrossEntropyLoss()
        self.training_start_time = None
        
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log('train_loss', loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train_acc', acc, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log('val_loss', loss, prog_bar=True, sync_dist=True)
        self.log('val_acc', acc, prog_bar=True, sync_dist=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log('test_acc', acc, sync_dist=True)

# Models
class MLP(BaseLitModel):
    def __init__(self, input_dim=32*32*3, hidden_dim=512, num_classes=10):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        return self.model(x)

class CNN1D(BaseLitModel):
    def __init__(self, num_classes=10):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            nn.Flatten(),
            nn.Linear(64 * 256, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        batch_size, channels, h, w = x.size()
        x = x.view(batch_size, channels, h * w)
        return self.model(x)

# Count the parameters
def count_parameters(model, model_name):

    print(f"\n{'='*70}")
    print(f"Parameter Statistics: {model_name}")
    print(f"{'='*70}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters:      {total_params:>20,}")
    print(f"{'='*70}\n")
    return total_params

# Train
def run_training(model, datamodule, name):
    print(f"\nTraining {name} on {DEVICES} GPUs...")
    print(f"Effective batch size: {BATCH_SIZE * DEVICES}")
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"checkpoints/{name}",
        filename="best-checkpoint",
        save_top_k=1,
        verbose=True,
        monitor="val_acc",
        mode="max"
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_acc",
        patience=5,
        verbose=True,
        mode="max"
    )
    
    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator=ACCELERATOR,
        devices=DEVICES,
        strategy=STRATEGY,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=CSVLogger("logs", name=name),
        deterministic=False,
        benchmark=True
    )
    
    start_time = time.time()
    trainer.fit(model, datamodule)
    training_time = time.time() - start_time
    
    print(f"\n{name} training completed in {training_time:.2f} seconds")

    epochs_trained = trainer.current_epoch

    log_version = trainer.logger.version # Get the current run's log
    
    train_acc_final = 0.0
    val_acc_final = 0.0
    
    # Get final train/val accuracies directly from trainer
    metrics = trainer.callback_metrics
    train_acc_final = metrics.get('train_acc', torch.tensor(0.0)).item()
    val_acc_final = metrics.get('val_acc', torch.tensor(0.0)).item()

    return checkpoint_callback.best_model_path, training_time, epochs_trained, train_acc_final, val_acc_final, log_version

def evaluate_and_plot(model_class, checkpoint_path, datamodule, name):
    print(f"\nEvaluating {name}...")
    
    model = model_class.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.cuda()
    
    test_loader = datamodule.test_dataloader()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in test_loader:
            x = x.cuda()
            logits = model(x)
            preds = torch.argmax(logits, dim=1).cpu()
            all_preds.extend(preds)
            all_labels.extend(y)
    
    # Calculate accuracy
    accuracy = sum([1 for p, l in zip(all_preds, all_labels) if p == l]) / len(all_labels)
    print(f"Test Accuracy: {accuracy*100:.2f}%")
            
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
                yticklabels=['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'])
    plt.title(f'Confusion Matrix: {name}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{name}.png', dpi=300)
    print(f"Confusion matrix saved as confusion_matrix_{name}.png")
    return accuracy

# Main function
if __name__ == "__main__":
    print("\n" + "="*70)
    print(f"Configuration:")
    print(f"  - GPUs: {DEVICES}")
    print(f"  - Batch size per GPU: {BATCH_SIZE}")
    print(f"  - Effective batch size: {BATCH_SIZE * DEVICES}")
    print(f"  - Workers: {NUM_WORKERS}")
    print(f"  - Learning rate: {LEARNING_RATE}")
    print(f"  - Max epochs: {MAX_EPOCHS}")
    print("="*70 + "\n")
    
    # Initialize Data
    dm = CIFAR10DataModule()
    dm.prepare_data()
    dm.setup(stage='fit') # for early stopping
    
    # MLP experiment
    print("\n" + "="*70)
    print("MLP Model - Parameter Count")
    print("="*70)
    mlp_model = MLP()
    mlp_params = count_parameters(mlp_model, "MLP")
    print("\n" + "="*70)
    print("Training MLP")
    print("="*70)
    best_mlp_path, mlp_time, mlp_epochs, mlp_train_acc, mlp_val_acc, mlp_log_version = run_training(mlp_model, dm, "MLP")
    
    # CNN1D Experiment
    print("\n" + "="*70)
    print("CNN1D Model - Parameter Count")
    print("="*70)
    cnn_model = CNN1D()
    cnn_params = count_parameters(cnn_model, "CNN1D")
    print("\n" + "="*70)
    print("Training CNN1D")
    print("="*70)
    best_cnn_path, cnn_time, cnn_epochs, cnn_train_acc, cnn_val_acc, cnn_log_version = run_training(cnn_model, dm, "CNN1D")
    
    # Evaluation
    dm.setup(stage='test')
    print("\n" + "="*70)
    print("Evaluating All Models")
    print("="*70)
    mlp_acc = evaluate_and_plot(MLP, best_mlp_path, dm, "MLP")
    cnn_acc = evaluate_and_plot(CNN1D, best_cnn_path, dm, "CNN1D")
    
    # Summary
    results_data = {
        'Model': ['MLP', 'CNN1D'],
        'Parameters': [mlp_params, cnn_params],
        'Training Time (s)': [mlp_time, cnn_time],
        'Epochs': [mlp_epochs, cnn_epochs],
        'Train Accuracy': [mlp_train_acc, cnn_train_acc],
        'Val Accuracy': [mlp_val_acc, cnn_val_acc],
        'Test Accuracy': [mlp_acc, cnn_acc]
    }
    
    results_df = pd.DataFrame(results_data)
    
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print(results_df.to_string(index=False))
    results_df.to_csv("training_comparison_results.csv", index=False)
    print("\nResults saved to training_comparison_results.csv")
    
    # Create loss and accuracy plots from CSV logs for both models
    print("\nGenerating training plots...")
    
    for model_name, log_version in [('MLP', mlp_log_version), ('CNN1D', cnn_log_version)]:
        log_file = f"logs/{model_name}/version_{log_version}/metrics.csv"
        
        try:
            train_loss = []
            val_loss = []
            train_acc_list = []
            val_acc_list = []
            
            with open(log_file, 'r') as f:
                reader = csv.DictReader(f)
                epochs_data = {}
                for row in reader:
                    if row['epoch']:
                        epoch = int(float(row['epoch']))
                        if epoch not in epochs_data:
                            epochs_data[epoch] = {}
                        if 'train_loss_epoch' in row and row['train_loss_epoch']:
                            epochs_data[epoch]['train_loss'] = float(row['train_loss_epoch'])
                        if 'val_loss' in row and row['val_loss']:
                            epochs_data[epoch]['val_loss'] = float(row['val_loss'])
                        if 'train_acc_epoch' in row and row['train_acc_epoch']:
                            epochs_data[epoch]['train_acc'] = float(row['train_acc_epoch'])
                        if 'val_acc' in row and row['val_acc']:
                            epochs_data[epoch]['val_acc'] = float(row['val_acc'])
    
                # Extract lists in epoch order
                for epoch in sorted(epochs_data.keys()):
                    if 'train_loss' in epochs_data[epoch]:
                        train_loss.append(epochs_data[epoch]['train_loss'])
                    if 'val_loss' in epochs_data[epoch]:
                        val_loss.append(epochs_data[epoch]['val_loss'])
                    if 'train_acc' in epochs_data[epoch]:
                        train_acc_list.append(epochs_data[epoch]['train_acc'])
                    if 'val_acc' in epochs_data[epoch]:
                        val_acc_list.append(epochs_data[epoch]['val_acc'])
                        
            # Loss and Accuracy
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Loss plot
            axes[0].plot(range(1, len(train_loss)+1), train_loss, label='Train Loss', marker='o', linewidth=2)
            axes[0].plot(range(1, len(val_loss)+1), val_loss, label='Val Loss', marker='s', linewidth=2)
            axes[0].set_xlabel('Epoch', fontsize=11)
            axes[0].set_ylabel('Loss', fontsize=11)
            axes[0].set_title(f'{model_name} - Training and Validation Loss', fontsize=12, fontweight='bold')
            axes[0].legend()
            axes[0].grid(alpha=0.3)
            
            # Accuracy plot
            axes[1].plot(range(1, len(train_acc_list)+1), train_acc_list, label='Train Accuracy', marker='o', linewidth=2)
            axes[1].plot(range(1, len(val_acc_list)+1), val_acc_list, label='Val Accuracy', marker='s', linewidth=2)
            axes[1].set_xlabel('Epoch', fontsize=11)
            axes[1].set_ylabel('Accuracy', fontsize=11)
            axes[1].set_title(f'{model_name} - Training and Validation Accuracy', fontsize=12, fontweight='bold')
            axes[1].legend()
            axes[1].grid(alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'{model_name}_training_plots.png', dpi=300, bbox_inches='tight')
            print(f"Training plots for {model_name} saved as {model_name}_training_plots.png")
            plt.close()
            
        except Exception as e:
            print(f"Warning: Could not generate plots for {model_name}: {e}")
    
    print("\n" + "="*70)
    print("All experiments completed successfully!")
    print("="*70)