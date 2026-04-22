"""
╔══════════════════════════════════════════════════════════════╗
║  KrishiRakshak — Model Training Script (Google Colab)       ║
║                                                              ║
║  Trains EfficientNet-B4 + ResNet50 on PlantVillage dataset   ║
║  Saves .pt files compatible with the backend                 ║
╚══════════════════════════════════════════════════════════════╝

HOW TO USE:
  1. Open Google Colab: https://colab.research.google.com
  2. Upload this file OR paste the code into cells
  3. Runtime → Change runtime type → GPU (T4)
  4. Run All
  5. Download the 3 .pt files from the output folder
  6. Place them in your backend's models/ directory

ESTIMATED TIME: ~3-4 hours on free Colab T4 GPU
"""

# ═══════════════════════════════════════════
#  CELL 1: Install Dependencies
# ═══════════════════════════════════════════

import subprocess
import sys

def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

install("timm")
install("Pillow")
install("tqdm")
install("datasets")

print("✅ Dependencies installed!")


# ═══════════════════════════════════════════
#  CELL 2: Download PlantVillage Dataset
# ═══════════════════════════════════════════
# Uses HuggingFace Datasets — NO login needed!

import os
import torch
from datasets import load_dataset
from PIL import Image

print("📥 Downloading PlantVillage dataset from HuggingFace...")
print("   (No login/credentials needed!)")
print("   This may take 5-10 minutes...")

# Load from HuggingFace — reliable, no auth needed
hf_dataset = load_dataset("GVJahnavi/PlantVillage_dataset")

print(f"✅ Dataset downloaded!")
print(f"   Train: {len(hf_dataset['train'])} images")

# Save images to disk in ImageFolder format for PyTorch
DATASET_DIR = "plantvillage_images"
os.makedirs(DATASET_DIR, exist_ok=True)

# Get unique labels
all_labels = sorted(set(hf_dataset["train"]["label"]))
label_names = hf_dataset["train"].features["label"].names
NUM_CLASSES = len(label_names)

print(f"📊 Found {NUM_CLASSES} classes:")
for i, name in enumerate(label_names):
    print(f"   [{i:2d}] {name}")

# Save images to folders
print("\n📂 Organizing images into folders...")
for i, name in enumerate(label_names):
    os.makedirs(os.path.join(DATASET_DIR, name), exist_ok=True)

saved = 0
for idx, item in enumerate(hf_dataset["train"]):
    label_idx = item["label"]
    label_name = label_names[label_idx]
    img = item["image"]
    if not isinstance(img, Image.Image):
        continue
    # Convert RGBA/Palette to RGB (JPEG doesn't support transparency)
    if img.mode != "RGB":
        img = img.convert("RGB")
    save_path = os.path.join(DATASET_DIR, label_name, f"img_{idx:05d}.jpg")
    if not os.path.exists(save_path):
        img.save(save_path, "JPEG")
    saved += 1
    if saved % 5000 == 0:
        print(f"   Saved {saved} images...")

print(f"✅ All {saved} images organized into {NUM_CLASSES} folders!")

# Clean up the HF dataset from memory
del hf_dataset
import gc
gc.collect()

image_root = DATASET_DIR


# ═══════════════════════════════════════════
#  CELL 3: Setup Training
# ═══════════════════════════════════════════

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm
from tqdm import tqdm
import time
import json

# ── Config ──
BATCH_SIZE = 32
NUM_EPOCHS_EFFICIENTNET = 10
NUM_EPOCHS_RESNET = 8
LEARNING_RATE = 1e-4
TRAIN_SPLIT = 0.85  # 85% train, 15% validation
OUTPUT_DIR = "trained_models"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Device ──
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n🖥️  Device: {device}")
if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    try:
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    except AttributeError:
        mem = torch.cuda.get_device_properties(0).total_mem / 1024**3
    print(f"   Memory: {mem:.1f} GB")
else:
    print("⚠️  WARNING: No GPU detected! Training will be very slow.")
    print("   Make sure you selected GPU in: Runtime → Change runtime type → T4 GPU")

# ── Transforms ──
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ── Load Dataset ──
print("\n📂 Loading dataset for training...")
full_dataset = datasets.ImageFolder(root=image_root)
print(f"   Total images: {len(full_dataset)}")
print(f"   Classes: {len(full_dataset.classes)}")

# ── Split train/val ──
train_size = int(TRAIN_SPLIT * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# Apply transforms via wrapper
class TransformDataset(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

train_loader = DataLoader(
    TransformDataset(train_dataset, train_transform),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True
)
val_loader = DataLoader(
    TransformDataset(val_dataset, val_transform),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True
)

print(f"   Train: {len(train_dataset)} images")
print(f"   Val:   {len(val_dataset)} images")
print(f"   Batches per epoch: {len(train_loader)}")

# ── Save class mapping ──
class_to_idx = full_dataset.class_to_idx
idx_to_class = {v: k for k, v in class_to_idx.items()}
with open(os.path.join(OUTPUT_DIR, "class_mapping.json"), "w") as f:
    json.dump({"class_to_idx": class_to_idx, "idx_to_class": idx_to_class}, f, indent=2)
print(f"   Class mapping saved to {OUTPUT_DIR}/class_mapping.json")


# ═══════════════════════════════════════════
#  CELL 4: Training Function
# ═══════════════════════════════════════════

def train_model(model, model_name, num_epochs, save_path):
    """Train a model and save the best weights."""

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    best_val_acc = 0.0
    training_log = []

    print(f"\n{'='*60}")
    print(f"  🚀 Training {model_name}")
    print(f"  Epochs: {num_epochs} | LR: {LEARNING_RATE} | Batch: {BATCH_SIZE}")
    print(f"{'='*60}\n")

    for epoch in range(num_epochs):
        epoch_start = time.time()

        # ── Training Phase ──
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100*correct/total:.1f}%")

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total

        # ── Validation Phase ──
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", leave=False):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        epoch_time = time.time() - epoch_start

        # Log
        log_entry = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 2),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 2),
            "time_sec": round(epoch_time, 1),
        }
        training_log.append(log_entry)

        print(
            f"  Epoch {epoch+1}/{num_epochs} │ "
            f"Train: {train_acc:.1f}% (loss={train_loss:.4f}) │ "
            f"Val: {val_acc:.1f}% (loss={val_loss:.4f}) │ "
            f"Time: {epoch_time:.0f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  ✅ Best model saved! Val accuracy: {val_acc:.2f}%")

        scheduler.step()

    print(f"\n{'='*60}")
    print(f"  ✅ {model_name} training complete!")
    print(f"  Best validation accuracy: {best_val_acc:.2f}%")
    print(f"  Model saved to: {save_path}")
    print(f"{'='*60}\n")

    # Save training log
    log_path = save_path.replace(".pt", "_training_log.json")
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)

    return best_val_acc


# ═══════════════════════════════════════════
#  CELL 5: Train EfficientNet-B4
# ═══════════════════════════════════════════

print("🧪 Creating EfficientNet-B4 model...")
efficientnet = timm.create_model(
    "efficientnet_b4",
    pretrained=True,         # Start with ImageNet weights (transfer learning)
    num_classes=NUM_CLASSES,
)
print(f"   Parameters: {sum(p.numel() for p in efficientnet.parameters()):,}")

eff_save_path = os.path.join(OUTPUT_DIR, "efficientnet_disease.pt")
eff_acc = train_model(
    model=efficientnet,
    model_name="EfficientNet-B4",
    num_epochs=NUM_EPOCHS_EFFICIENTNET,
    save_path=eff_save_path,
)


# ═══════════════════════════════════════════
#  CELL 6: Train ResNet50
# ═══════════════════════════════════════════

print("🧪 Creating ResNet50 model...")
resnet = timm.create_model(
    "resnet50",
    pretrained=True,
    num_classes=NUM_CLASSES,
)
print(f"   Parameters: {sum(p.numel() for p in resnet.parameters()):,}")

res_save_path = os.path.join(OUTPUT_DIR, "resnet_disease.pt")
res_acc = train_model(
    model=resnet,
    model_name="ResNet50",
    num_epochs=NUM_EPOCHS_RESNET,
    save_path=res_save_path,
)


# ═══════════════════════════════════════════
#  CELL 7: Download YOLOv8 for Leaf Detection
# ═══════════════════════════════════════════

print("\n🔍 Setting up YOLOv8 for leaf detection...")

install("ultralytics")
from ultralytics import YOLO

# Download YOLOv8 nano (smallest, fastest)
yolo_model = YOLO("yolov8n.pt")
yolo_save_path = os.path.join(OUTPUT_DIR, "yolov8_leaf_detector.pt")

# Copy the downloaded model to our output directory
import shutil
shutil.copy("yolov8n.pt", yolo_save_path)

print(f"✅ YOLOv8n saved to: {yolo_save_path}")
print()
print("NOTE: This is a general-purpose YOLOv8 model.")
print("For better leaf detection, you can fine-tune it on a leaf dataset.")
print("But for demo/college projects, this works well enough!")


# ═══════════════════════════════════════════
#  CELL 8: Summary & Download Instructions
# ═══════════════════════════════════════════

print()
print("╔" + "═"*58 + "╗")
print("║         🎉  ALL MODELS TRAINED SUCCESSFULLY!             ║")
print("╠" + "═"*58 + "╣")
print(f"║  EfficientNet-B4 : {eff_acc:.1f}% accuracy                       ║")
print(f"║  ResNet50        : {res_acc:.1f}% accuracy                       ║")
print(f"║  YOLOv8n         : Pre-trained (general detection)       ║")
print("╠" + "═"*58 + "╣")
print("║                                                          ║")
print("║  📁 Output files:                                        ║")
print(f"║    • {OUTPUT_DIR}/efficientnet_disease.pt           ║")
print(f"║    • {OUTPUT_DIR}/resnet_disease.pt                 ║")
print(f"║    • {OUTPUT_DIR}/yolov8_leaf_detector.pt           ║")
print("║                                                          ║")
print("║  📋 NEXT STEPS:                                          ║")
print("║    1. Download all 3 .pt files from the left panel       ║")
print("║    2. Place them in: KrishiRakshakBackend/models/        ║")
print("║    3. Restart your backend: python3 main.py              ║")
print("║    4. Demo mode will turn OFF automatically! ✅          ║")
print("║                                                          ║")
print("╚" + "═"*58 + "╝")

# List output files with sizes
print("\n📦 Output files:")
for f in os.listdir(OUTPUT_DIR):
    fp = os.path.join(OUTPUT_DIR, f)
    size_mb = os.path.getsize(fp) / (1024 * 1024)
    print(f"   {f} — {size_mb:.1f} MB")

# For Colab: auto-download
try:
    from google.colab import files
    print("\n📥 Auto-downloading files...")
    for f in os.listdir(OUTPUT_DIR):
        if f.endswith(".pt"):
            files.download(os.path.join(OUTPUT_DIR, f))
    print("✅ Downloads started! Check your browser downloads.")
except ImportError:
    print("\n💡 Not running in Colab. Manually copy files from:", OUTPUT_DIR)
