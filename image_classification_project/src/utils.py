import matplotlib.pyplot as plt
import torch
import numpy as np

def plot_sample_images(dataloader, class_names=None):
    """
    Plot sample images from a dataloader
    """
    # Get a batch of images
    images, labels = next(iter(dataloader))
    
    # Plot configuration
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(10):
        # Convert tensor to numpy for plotting
        img = images[i].numpy()
        
        # If image is normalized, denormalize it
        if img.min() < 0 or img.max() > 1:
            img = img * 0.5 + 0.5  # Basic denormalization
        
        # Handle different image formats
        if len(img.shape) == 3 and img.shape[0] in [1, 3]:
            # CHW to HWC for matplotlib
            img = img.transpose(1, 2, 0)
            if img.shape[2] == 1:
                img = img.squeeze(2)  # Remove channel dimension for grayscale
        
        axes[i].imshow(img, cmap='gray' if len(img.shape) == 2 else None)
        
        title = f'Label: {labels[i].item()}'
        if class_names:
            title += f' ({class_names[labels[i].item()]})'
        axes[i].set_title(title)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def count_parameters(model):
    """
    Count total trainable parameters in model
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def visualize_predictions(model, dataloader, device, class_names=None, num_samples=10):
    """
    Visualize model predictions vs actual labels
    """
    model.eval()
    images, labels = next(iter(dataloader))
    images, labels = images.to(device), labels.to(device)
    
    with torch.no_grad():
        outputs = model(images)
        _, predictions = torch.max(outputs, 1)
    
    # Move to CPU for plotting
    images = images.cpu()
    predictions = predictions.cpu()
    labels = labels.cpu()
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        img = images[i].numpy()
        
        # Denormalize and format image
        if img.min() < 0 or img.max() > 1:
            img = img * 0.5 + 0.5
        
        if len(img.shape) == 3 and img.shape[0] in [1, 3]:
            img = img.transpose(1, 2, 0)
            if img.shape[2] == 1:
                img = img.squeeze(2)
        
        axes[i].imshow(img, cmap='gray' if len(img.shape) == 2 else None)
        
        pred_label = predictions[i].item()
        true_label = labels[i].item()
        
        title = f'True: {true_label}'
        if class_names:
            title += f' ({class_names[true_label]})'
        title += f'\nPred: {pred_label}'
        if class_names:
            title += f' ({class_names[pred_label]})'
        
        color = 'green' if pred_label == true_label else 'red'
        axes[i].set_title(title, color=color)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()