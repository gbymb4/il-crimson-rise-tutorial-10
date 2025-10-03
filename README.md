# Machine Learning Session 10: Semantic Segmentation
## Binary Segmentation with Transfer Learning

### Session Overview
**Duration**: 1 hour  
**Goal**: Learn semantic segmentation through binary classification at the pixel level using pretrained encoders  
**Dataset**: PASCAL VOC 2012 (Person class only - ~500 images)  
**Pretrained Model**: MobileNetV3 (efficient and fast)  
**Approach**: Guided implementation followed by independent practice

---

### Session Timeline

| Time        | Activity                                                  |
|-------------|----------------------------------------------------------|
| 0:00 - 0:10 | 1. Introduction to Semantic Segmentation                |
| 0:10 - 0:35 | 2. Guided Implementation Walkthrough                    |
| 0:35 - 1:00 | 3. Independent Practice Exercise                        |

---

## 1. Introduction to Semantic Segmentation (10 minutes)

### What is Semantic Segmentation?

Unlike image classification (which assigns one label to an entire image), semantic segmentation assigns a label to **every pixel** in an image.

**Binary Segmentation**: The simplest case where each pixel is classified into one of two classes:
- Foreground (object of interest)
- Background

### Key Differences from Classification

| Aspect | Classification | Segmentation |
|--------|---------------|--------------|
| Output | Single label | Label per pixel |
| Network output | 1D vector | 2D/3D tensor (spatial) |
| Loss function | Cross-entropy on predictions | Cross-entropy per pixel |
| Architecture | Encoder only | Encoder-decoder |

### Transfer Learning for Segmentation

Just like in classification, we can use pretrained models as encoders:
- **Encoder** (MobileNetV3): Extracts features, pretrained on ImageNet
- **Decoder**: Upsamples features back to original image resolution
- **Why MobileNetV3**: Fast, efficient, and produces good feature maps at multiple scales

### Common Architectures
- **U-Net**: Encoder-decoder with skip connections
- **FCN** (Fully Convolutional Network): Adapted classification networks
- **DeepLabV3**: Available in torchvision with various backbones

### Today's Focus
We'll build a segmentation model using **MobileNetV3 as the encoder** to segment people from backgrounds using a subset of PASCAL VOC 2012 (person class only, ~500 training images).

---

## 2. Guided Implementation Walkthrough (25 minutes)

Work through `person_segmentation_complete.py` together:

### Key Learning Points

**Data Loading**:
- PASCAL VOC 2012 provides images and segmentation masks
- Filtering for images containing the "person" class
- Converting multi-class masks to binary (person vs background)
- Synchronized transformations for images and masks

**Architecture with Pretrained Encoder**:
- MobileNetV3 as feature extractor (encoder)
- Extract intermediate features for skip connections
- Custom decoder to upsample to original resolution
- Final layer outputs single-channel mask (binary)

**Training Considerations**:
- Binary Cross-Entropy with Logits loss per pixel
- IoU (Intersection over Union) metric for evaluation
- Pixel accuracy as supplementary metric
- Sigmoid activation for predictions during inference

**Practical Tips**:
- Freeze/unfreeze encoder layers strategically
- Use smaller input sizes (224x224) for faster training
- Monitor both loss and IoU during training
- Visualize predictions alongside ground truth
- Small dataset means faster iteration and experimentation

---

## 3. Independent Practice Exercise (25 minutes)

### Your Task

Complete `person_segmentation_skeleton.py` to build your own binary segmentation system with MobileNetV3.

**What You'll Implement**:
- Dataset class with proper mask handling and filtering
- Model architecture using pretrained MobileNetV3 encoder
- Decoder network to upsample features
- Training loop with loss and metric calculation
- Evaluation and visualization functions

**Key Questions to Solve**:
- How do you filter PASCAL VOC for specific classes?
- How do you extract features from intermediate layers of MobileNetV3?
- What's the correct way to transform both images and masks together?
- How should decoder layers upsample to match input dimensions?
- How do you calculate IoU from binary predictions?
- What's the relationship between model outputs and final predictions?

**Framework Freedom**: 
- Choose your decoder architecture (number of layers, channels)
- Decide whether to use skip connections
- Select training hyperparameters (learning rate, batch size)
- Design your visualization approach

**Testing Your Implementation**:
- Start with a small batch to verify dimensions
- Check that masks and predictions have matching shapes
- Ensure IoU values are reasonable (0-1 range)
- Visualize early to catch data pipeline issues

---

**Remember**: Segmentation extends classification to the pixel level. The pretrained encoder gives you powerful features—your job is to decode them back into a spatial mask. Focus on getting dimensions right and understanding how features flow through the network.
