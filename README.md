# 🐶🧁 Computer Vision Labs: Chihuahua vs Muffin

**ITAI 1378 · Computer Vision and AI · Labs** · Mourinho Hernanto

Two PyTorch notebooks that tackle a classic "look-alike" image problem: telling **chihuahuas** apart from **blueberry muffins**. The first builds a simple fully connected neural network; the second replaces it with a **Convolutional Neural Network (CNN)** and data augmentation.

| Notebook | What it covers | Result |
|---|---|---|
| [`L04_workshop_1.ipynb`](L04_workshop_1.ipynb) | Fully connected neural network, tensors, dataloaders, training loop, loss and optimizer | Validation accuracy **86.7 %** after 3 epochs (peak 90 % at epoch 2) |
| [`Lab05_CNN_Chihuahua_Muffin.ipynb`](Lab05_CNN_Chihuahua_Muffin.ipynb) | CNN with convolution + pooling layers, data augmentation (random flips and rotations), train/validation loop | Validation accuracy **90 %** |
| [`My_First_Notebook.ipynb`](My_First_Notebook.ipynb) | Getting started with Jupyter / Colab | – |

---

## The problem
Chihuahua faces and blueberry muffins share colors, round shapes and dark "dots". A model has to learn real visual features, not just color, to tell them apart. The dataset is small (120 training and 30 validation images), which makes overfitting a real risk.

## Approach
1. **Data loading:** `torchvision.datasets.ImageFolder` + `DataLoader`; images resized (64 × 64 in Lab 04, 224 × 224 in Lab 05) and normalized.
2. **Lab 04 – neural network:** images flattened into one vector and passed through fully connected layers.
3. **Lab 05 – CNN:**
   - Three convolution → ReLU → max-pooling blocks (32 → 64 → 128 filters) to learn local features such as edges and textures
   - Data augmentation on the training set only (random horizontal flip, random rotation ±10°)
   - `CrossEntropyLoss` + Adam optimizer (learning rate 0.001)
4. **Evaluation:** validation accuracy per epoch and a grid of predictions on validation images.

## Results
- The fully connected network reached **86.7 %** validation accuracy (peaking at 90 % in epoch 2), but it ignores where pixels are in the image.
- The CNN reached **90 %** validation accuracy while also using augmentation, so it is less likely to just memorize the 120 training images.
- With only 30 validation images, one image equals 3.3 percentage points, so these scores move a lot between runs.

**CNN predictions on the validation set** (red = wrong):

![CNN validation predictions](results/Lab05_cnn_validation_predictions.jpg)

More images in [`results/`](results/): sample training images and the neural network's validation predictions.

## Key Findings
- All 3 CNN mistakes were **muffins predicted as chihuahuas**; every chihuahua was classified correctly.
- Moving from a flat network to a CNN with augmentation kept validation accuracy at 90 % while making the model less dependent on memorizing the tiny training set.

## Technologies Used
- **Python 3**, Jupyter / Google Colab
- **PyTorch** and **torchvision** (datasets, transforms, CNN, training loop)
- **NumPy, matplotlib, PIL** (data handling and visualization)

## How to run
**Google Colab (recommended):** open a notebook in Colab and choose `Runtime → Run all`. The first cell downloads the data automatically.

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook Lab05_CNN_Chihuahua_Muffin.ipynb
```
A GPU is optional; the dataset is small enough for a laptop CPU.

## Data
The images are **not stored in this repo**. Each notebook clones them from the original workshop repository:
```bash
git clone https://github.com/patitimoner/workshop-chihuahua-vs-muffin.git
```
Layout: `data/train/{chihuahua,muffin}` (120 images) and `data/validation/{chihuahua,muffin}` (30 images).

## What I learned
- How PyTorch moves data: images → transforms → tensors → dataloaders → model.
- Why CNNs beat flat networks on images: convolution keeps spatial structure and shares weights.
- How data augmentation helps a tiny dataset generalize.
- Small validation sets make accuracy noisy; I now look at the number of images behind a percentage.

## Next steps
- Use transfer learning (e.g. a pretrained ResNet-18) and compare it with the CNN built from scratch.
- Add a confusion matrix and look at which images fool the model.
- These skills led to my ITAI 1378 final project, the [Smart Parking Availability Detector](https://github.com/Haryapandhita/parking-space-detection).

## Acknowledgments
Original workshop idea and starter code: [DeepSense.ai](https://deepsense.ai/keras-vs-pytorch-avp-transfer-learning/) and the [workshop-chihuahua-vs-muffin](https://github.com/patitimoner/workshop-chihuahua-vs-muffin) repository, modified by the course.
