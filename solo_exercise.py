# -*- coding: utf-8 -*-
"""
Created on Fri Oct  3 19:15:40 2025

@author: taske
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from torchvision.datasets import OxfordIIITPet
import numpy as np
import matplotlib.pyplot as plt

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class TinySegmentationDataset(Dataset):
    """Simple dataset: random image + circle mask in center"""
    def __init__(self, size=50, image_size=(224, 224), transform=None):
        self.size = size
        self.h, self.w = image_size
        self.transform = transform

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # random noise image
        image = np.random.rand(self.h, self.w, 3).astype(np.float32)

        # circle mask in center
        yy, xx = np.meshgrid(np.arange(self.h), np.arange(self.w), indexing="ij")
        mask = ((xx - self.w//2) ** 2 + (yy - self.h//2) ** 2 < (min(self.h, self.w)//4) ** 2).astype(np.float32)

        image = torch.tensor(image).permute(2, 0, 1)  # [C,H,W]
        mask = torch.tensor(mask)  # [H,W]

        if self.transform:
            image = self.transform(image)

        return image, mask


class MobileNetV3Segmentation(nn.Module):
    """Segmentation model using MobileNetV3 encoder with decoder"""
    
    def __init__(self, pretrained=True):
        super().__init__()
        
        # TODO: Load pretrained MobileNetV3 and extract encoder
        # TODO: Build decoder network to upsample back to input size
        # Hint: Encoder outputs 7x7 feature maps, need to reach 224x224
        # Hint: Use transposed convolutions for upsampling
        pass
    
    def forward(self, x):
        # TODO: Pass input through encoder then decoder
        # TODO: Return single-channel output (binary mask)
        pass


def calculate_iou(pred, target, threshold=0.5):
    """Calculate Intersection over Union (IoU) for binary segmentation"""
    # TODO: Convert predictions to binary using threshold
    # TODO: Calculate intersection and union
    # TODO: Return IoU score
    # Hint: Apply sigmoid to predictions first
    pass


def calculate_pixel_accuracy(pred, target, threshold=0.5):
    """Calculate pixel-wise accuracy"""
    # TODO: Convert predictions to binary
    # TODO: Calculate percentage of correct pixels
    pass


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_iou = 0
    total_acc = 0
    
    for batch_idx, (images, masks) in enumerate(dataloader):
        # TODO: Move data to device
        # TODO: Forward pass through model
        # TODO: Calculate loss
        # TODO: Backward pass and optimization
        # TODO: Calculate metrics (IoU, accuracy)
        # Hint: Remember to match dimensions between output and mask
        pass
    
    # TODO: Calculate and return average metrics
    pass


def evaluate(model, dataloader, criterion, device):
    """Evaluate model on validation set"""
    model.eval()
    
    # TODO: Evaluation loop without gradients
    # TODO: Calculate loss and metrics
    # TODO: Return average metrics
    pass


def visualize_predictions(model, dataset, device, num_samples=4):
    """Visualize model predictions"""
    model.eval()
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    # TODO: Sample random indices
    # TODO: Get predictions for each sample
    # TODO: Display image, ground truth, and prediction side by side
    # Hint: Apply sigmoid to model outputs before displaying
    
    plt.tight_layout()
    plt.savefig('segmentation_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()


def main():
    # Hyperparameters
    batch_size = 8
    learning_rate = 1e-3
    num_epochs = 10
    data_root = './data'
    
    # TODO: Define data transforms
    # Hint: Normalize with ImageNet mean and std
    
    # TODO: Create train and test datasets
    # TODO: Create data loaders
    
    # TODO: Initialize model
    # TODO: Define loss function and optimizer
    # Hint: What loss function works with binary segmentation?
    
    # Training loop
    print("\nStarting training...\n")
    best_iou = 0.0
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        
        # TODO: Train for one epoch
        # TODO: Evaluate on test set
        # TODO: Print metrics
        # TODO: Save best model based on IoU
    
    # TODO: Load best model and visualize predictions
    
    print("Training complete!")


if __name__ == '__main__':
    main()