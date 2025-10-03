# -*- coding: utf-8 -*-
"""
Created on Fri Oct  3 19:15:23 2025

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
from pathlib import Path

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
    """Segmentation model using MobileNetV3 encoder with simple decoder"""
    
    def __init__(self, pretrained=True):
        super().__init__()
        
        # Load pretrained MobileNetV3
        mobilenet = mobilenet_v3_small(pretrained=pretrained)
        
        # Use MobileNetV3 as encoder (remove classifier)
        self.encoder = mobilenet.features
        
        # Get number of output channels from encoder
        # MobileNetV3-Small outputs 576 channels
        encoder_channels = 576
        
        # Simple decoder with transposed convolutions
        self.decoder = nn.Sequential(
            # Upsample from 7x7 to 14x14
            nn.ConvTranspose2d(encoder_channels, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Upsample from 14x14 to 28x28
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Upsample from 28x28 to 56x56
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Upsample from 56x56 to 112x112
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Upsample from 112x112 to 224x224
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            # Final layer to single channel (binary segmentation)
            nn.Conv2d(16, 1, kernel_size=1)
        )
    
    def forward(self, x):
        # Encode
        features = self.encoder(x)
        
        # Decode
        output = self.decoder(features)
        
        return output


def calculate_iou(pred, target, threshold=0.5):
    """Calculate Intersection over Union (IoU) for binary segmentation"""
    pred_binary = (torch.sigmoid(pred) > threshold).float()
    
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum() - intersection
    
    iou = (intersection + 1e-6) / (union + 1e-6)  # Add epsilon to avoid division by zero
    return iou.item()


def calculate_pixel_accuracy(pred, target, threshold=0.5):
    """Calculate pixel-wise accuracy"""
    pred_binary = (torch.sigmoid(pred) > threshold).float()
    correct = (pred_binary == target).float().sum()
    total = target.numel()
    return (correct / total).item()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_iou = 0
    total_acc = 0
    
    for batch_idx, (images, masks) in enumerate(dataloader):
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        outputs = model(images)
        outputs = outputs.squeeze(1)  # Remove channel dimension for loss calculation
        
        # Calculate loss
        loss = criterion(outputs, masks)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            batch_iou = calculate_iou(outputs, masks)
            batch_acc = calculate_pixel_accuracy(outputs, masks)
        
        total_loss += loss.item()
        total_iou += batch_iou
        total_acc += batch_acc
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}/{len(dataloader)} - "
                  f"Loss: {loss.item():.4f}, IoU: {batch_iou:.4f}, Acc: {batch_acc:.4f}")
    
    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)
    avg_acc = total_acc / len(dataloader)
    
    return avg_loss, avg_iou, avg_acc


def evaluate(model, dataloader, criterion, device):
    """Evaluate model on validation set"""
    model.eval()
    total_loss = 0
    total_iou = 0
    total_acc = 0
    
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            outputs = model(images)
            outputs = outputs.squeeze(1)
            
            # Calculate loss
            loss = criterion(outputs, masks)
            
            # Calculate metrics
            batch_iou = calculate_iou(outputs, masks)
            batch_acc = calculate_pixel_accuracy(outputs, masks)
            
            total_loss += loss.item()
            total_iou += batch_iou
            total_acc += batch_acc
    
    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)
    avg_acc = total_acc / len(dataloader)
    
    return avg_loss, avg_iou, avg_acc


def visualize_predictions(model, dataset, device, num_samples=4):
    """Visualize model predictions"""
    model.eval()
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, mask = dataset[idx]
            
            # Prepare for model
            image_input = image.unsqueeze(0).to(device)
            
            # Get prediction
            output = model(image_input)
            pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()
            
            # Convert image for display
            image_display = image.permute(1, 2, 0).cpu().numpy()
            mask_display = mask.cpu().numpy()
            
            # Plot
            axes[i, 0].imshow(image_display)
            axes[i, 0].set_title('Input Image')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(mask_display, cmap='gray')
            axes[i, 1].set_title('Ground Truth')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(pred_mask, cmap='gray')
            axes[i, 2].set_title('Prediction')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('segmentation_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Predictions saved to 'segmentation_predictions.png'")


def main():
    # Hyperparameters
    batch_size = 8
    learning_rate = 1e-3
    num_epochs = 10
    data_root = './data'
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = TinySegmentationDataset(
        # root=data_root,
        # split='trainval',
        transform=transform
    )
    
    test_dataset = TinySegmentationDataset(
        # root=data_root,
        # split='test',
        transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    
    # Create model
    print("\nInitializing model...")
    model = MobileNetV3Segmentation(pretrained=True).to(device)
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    print("\nStarting training...\n")
    best_iou = 0.0
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss, train_iou, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Evaluate
        val_loss, val_iou, val_acc = evaluate(
            model, test_loader, criterion, device
        )
        
        print(f"Train - Loss: {train_loss:.4f}, IoU: {train_iou:.4f}, Acc: {train_acc:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, IoU: {val_iou:.4f}, Acc: {val_acc:.4f}\n")
        
        # Save best model
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), 'best_segmentation_model.pth')
            print(f"Saved new best model with IoU: {best_iou:.4f}\n")
    
    print("Training complete!")
    
    # Load best model and visualize
    print("\nLoading best model for visualization...")
    model.load_state_dict(torch.load('best_segmentation_model.pth'))
    visualize_predictions(model, test_dataset, device, num_samples=4)
    
    print(f"\nBest validation IoU: {best_iou:.4f}")


if __name__ == '__main__':
    main()