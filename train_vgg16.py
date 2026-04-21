import os
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision import transforms, models
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import time
import pandas as pd
import csv
import gc

# Configuration
DATA_DIR = os.path.dirname(os.path.abspath(__file__)) # Save everything in current folder
BATCH_SIZE = 64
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
            transforms.Resize(224),
            transforms.RandomHorizontalFlip(p=0.5),  # Horizontal flip
            transforms.RandomCrop(224, padding=28),  # Random crop with padding
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        
        # Validation/Test transform without augmentation
        self.transform_val = transforms.Compose([
            transforms.Resize(224),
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
            pin_memory=True,
            persistent_workers=True
        )

# Define the lightning module
class VGG16TransferLearning(pl.LightningModule):
    def __init__(self, num_classes=10, lr=LEARNING_RATE):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.loss_fn = nn.CrossEntropyLoss()

        # Load pre-trained VGG16
        self.vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        
        # Replace the final classifier for CIFAR-10 (10 classes)
        num_features = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(num_features, num_classes)
        
    def forward(self, x):
        return self.vgg16(x)
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.vgg16.parameters(), lr=self.lr)
        return optimizer
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train_acc', acc, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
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
            # Convert to Python lists immediately to free memory
            all_preds.extend(preds.tolist())
            all_labels.extend(y.tolist())
    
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
    plt.close()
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
    dm.setup(stage='fit')
    
    # VGG16 Transfer Learning
    print("\n" + "="*70)
    print("VGG16 Model - Parameter Count")
    print("="*70)
    vgg_model = VGG16TransferLearning()
    vgg_params = count_parameters(vgg_model, "VGG16")
    print("\n" + "="*70)
    print("Training VGG16")
    print("="*70)
    best_vgg_path, vgg_time, vgg_epochs, vgg_train_acc, vgg_val_acc, vgg_log_version = run_training(vgg_model, dm, "VGG16")

    # Free up memory
    del vgg_model
    torch.cuda.empty_cache()
    gc.collect()

    # Evaluation
    dm.setup(stage='test')
    print("\n" + "="*70)
    print("Evaluating VGG16")
    print("="*70)
    vgg_acc = evaluate_and_plot(VGG16TransferLearning, best_vgg_path, dm, "VGG16")
    
    # Summary
    results_data = {
        'Model': ['VGG16'],
        'Parameters': [vgg_params],
        'Training Time (s)': [vgg_time],
        'Epochs': [vgg_epochs],
        'Train Accuracy': [vgg_train_acc],
        'Val Accuracy': [vgg_val_acc],
        'Test Accuracy': [vgg_acc]
    }
    
    results_df = pd.DataFrame(results_data)
    
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print(results_df.to_string(index=False))
    results_df.to_csv("vgg16_results.csv", index=False)
    
    # Create loss and accuracy plots from CSV logs
    print("\nGenerating training plots...")
    
    model_name = "VGG16"
    log_file = f"logs/{model_name}/version_{vgg_log_version}/metrics.csv"
    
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
                    if 'train_loss' in row and row['train_loss']:
                        epochs_data[epoch]['train_loss'] = float(row['train_loss'])
                    if 'val_loss' in row and row['val_loss']:
                        epochs_data[epoch]['val_loss'] = float(row['val_loss'])
                    if 'train_acc' in row and row['train_acc']:
                        epochs_data[epoch]['train_acc'] = float(row['train_acc'])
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
    print("VGG16 experiment completed successfully!")
    print("="*70)