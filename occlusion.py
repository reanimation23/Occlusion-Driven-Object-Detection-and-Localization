import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms, datasets
from train_vgg16 import VGG16TransferLearning
from train_mlp_cnn1d import CNN1D, MLP  # Import MLP and CNN1D
from scipy.ndimage import zoom

# --- CONFIGURATION ---
CHECKPOINT_PATH = "checkpoints/VGG16/best-checkpoint.ckpt" # Replace VGG16 with with MLP or CNN1D in order to use them
DATA_DIR = os.path.dirname(os.path.abspath(__file__)) # Save everything in current folder

# Change the occlusion size and stride to 4 for MLP and CNN1D

OCCLUSION_SIZE = 16  # Size of the occlusion patch
OCCLUSION_STRIDE = 16  # No overlap since size = stride
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# CIFAR-10 class names
CLASS_NAMES = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Transforms
transform = transforms.Compose([
    transforms.Resize(224), # Replace 224 with 32 for MLP or CNN1D
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)) #Normalization values for CIFAR-10
])

# For display (denormalize)
inv_normalize = transforms.Compose([
    transforms.Normalize(mean=[0., 0., 0.], 
                        std=[1/0.247, 1/0.243, 1/0.261]),
    transforms.Normalize(mean=[-0.4914, -0.4822, -0.4465], 
                        std=[1., 1., 1.])
])

# Load the model
def load_model(checkpoint_path):
    print(f"Loading model from {checkpoint_path}...")
    model = VGG16TransferLearning.load_from_checkpoint(checkpoint_path) # Replace VGG16TransferLearning with MLP or CNN1D in order to use them
    model.eval()
    model.to(DEVICE)
    print("Model loaded successfully!")
    return model

# Occulsion
def occlude_image(image_tensor, top_left_x, top_left_y, size):
    occluded = image_tensor.clone()
    
    # Set the patch to black (0.0)
    occluded[:, top_left_y:top_left_y+size, top_left_x:top_left_x+size] = 0.0
    return occluded

def compute_occlusion_sensitivity(model, image_tensor, true_label, 
                                  occlusion_size=16, stride=8):
    C, H, W = image_tensor.shape
    
    # Get original prediction
    with torch.no_grad():
        original_input = image_tensor.unsqueeze(0).to(DEVICE)
        original_output = model(original_input)
        original_probs = torch.softmax(original_output, dim=1)
        true_class_prob = original_probs[0, true_label].item()
        predicted_class = original_output.argmax(dim=1).item()
        pred_class_prob = original_probs[0, predicted_class].item()
    
    print(f"Prediction: {CLASS_NAMES[predicted_class]} (confidence: {original_probs[0, predicted_class].item():.3f})")
    print(f"True label: {CLASS_NAMES[true_label]}")
    print(f"Probability for true class: {true_class_prob:.3f}")
    
    # Initialize sensitivity map
    n_rows = (H - occlusion_size) // stride + 1
    n_cols = (W - occlusion_size) // stride + 1
    sensitivity_map = np.zeros((n_rows, n_cols))
    
    print(f"\nComputing occlusion sensitivity map ({n_rows}x{n_cols} patches)...")
    
    # Slide occlusion patch across image
    for i, y in enumerate(range(0, H - occlusion_size + 1, stride)):
        for j, x in enumerate(range(0, W - occlusion_size + 1, stride)):
            # Occlude patch
            occluded = occlude_image(image_tensor, x, y, occlusion_size)
            
            # Get prediction on occluded image
            with torch.no_grad():
                occluded_input = occluded.unsqueeze(0).to(DEVICE)
                occluded_output = model(occluded_input)
                occluded_probs = torch.softmax(occluded_output, dim=1)
                occluded_true_prob = occluded_probs[0, true_label].item()
            
            # Sensitivity = drop in probability for true class
            sensitivity_map[i, j] = true_class_prob - occluded_true_prob
        
        # Progress indicator
        if (i + 1) % 5 == 0:
            print(f"Progress: {i+1}/{n_rows} rows completed")
    
    print("Occlusion sensitivity map computed!")
    
    return sensitivity_map, pred_class_prob, predicted_class

# Visualization
def visualize_occlusion_sensitivity(image_tensor, sensitivity_map, 
                                   true_label, predicted_label, 
                                   pred_class_prob):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Denormalize image for display
    image_display = inv_normalize(image_tensor)
    image_display = image_display.permute(1, 2, 0).cpu().numpy()
    image_display = np.clip(image_display, 0, 1)
    
    # 1. Original Image
    axes[0].imshow(image_display)
    axes[0].set_title(f'Original Image\nTrue: {CLASS_NAMES[true_label]} | Pred: {CLASS_NAMES[predicted_label]}\n(Confidence: {pred_class_prob:.3f})', 
                     fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # 2. Sensitivity Map (Raw)
    im1 = axes[1].imshow(sensitivity_map, cmap='hot', interpolation='bilinear')
    axes[1].set_title('Occlusion Sensitivity Map\n(Brighter = More Important)', 
                     fontsize=12, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
    # 3. Overlay Heatmap on Image
    C, H, W = image_tensor.shape
    # Resize sensitivity map to match image size
    zoom_factor_h = H / sensitivity_map.shape[0]
    zoom_factor_w = W / sensitivity_map.shape[1]
    sensitivity_resized = zoom(sensitivity_map, (zoom_factor_h, zoom_factor_w), order=1)
    
    # Normalize sensitivity map for overlay
    epsilon = 1e-8 # Add epsilon to avoid division by zero
    sensitivity_normalized = (sensitivity_resized - sensitivity_resized.min()) / (sensitivity_resized.max() - sensitivity_resized.min() + epsilon)
    
    # Show image
    axes[2].imshow(image_display)
    
    # Overlay heatmap with transparency
    im2 = axes[2].imshow(sensitivity_normalized, cmap='jet', alpha=0.3, interpolation='bilinear')
    axes[2].set_title('Heatmap Overlay\n(Red = Most Important for Classification)', 
                     fontsize=12, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig('occlusion.png', dpi=300, bbox_inches='tight')
    print("\nVisualization saved as occlusion.png")
    plt.close()

# Main
def analyze_sample_image(model, dataset):
    print(f"\n{'='*70}")
    print(f" "*15 + "OCCLUSION SENSITIVITY ANALYSIS")
    print(f"{'='*70}\n")
    
    # Randomly select a sample and seed it
    np.random.seed(0)
    sample_idx = np.random.randint(0, len(dataset))
    image, label = dataset[sample_idx]
    
    # Compute occlusion sensitivity
    sensitivity_map, pred_class_prob, predicted_label = compute_occlusion_sensitivity(
        model, image, label, 
        occlusion_size=OCCLUSION_SIZE, 
        stride=OCCLUSION_STRIDE
    )
    
    # Visualize
    visualize_occlusion_sensitivity(
        image, sensitivity_map, label, predicted_label, 
        pred_class_prob
    )
    
    print(f"\n{'='*70}")
    print(f" "*10 + "OCCLUSION ANALYSIS COMPLETE!")
    print(f"\n{'='*70}\n")

if __name__ == "__main__":
    # Load test dataset
    print("Loading CIFAR-10 test dataset...")
    test_dataset = datasets.CIFAR10(
        root=DATA_DIR, 
        train=False, 
        transform=transform, 
        download=True
    )
    print(f"Test dataset loaded: {len(test_dataset)} images")
    
    # Load trained model
    model = load_model(CHECKPOINT_PATH)
    
    # Perform occlusion analysis on a sample image
    analyze_sample_image(
        model, 
        test_dataset
    )
    print("\nDone!")