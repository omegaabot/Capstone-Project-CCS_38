# train.py
import os, time, math, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, roc_auc_score
from torchvision import models

# Speed boost on GPU (safe)
torch.backends.cudnn.benchmark = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# Utilities
# -------------------------
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def human_int(n: int) -> str:
    return f"{n:,}"

def count_images(folder: str):
    """Count images in folder/real and folder/fake."""
    real_dir = os.path.join(folder, "real")
    fake_dir = os.path.join(folder, "fake")

    def count_in(d):
        if not os.path.isdir(d):
            return 0
        return sum(1 for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))

    real = count_in(real_dir)
    fake = count_in(fake_dir)
    return real, fake, real + fake

# -------------------------
# Model: ResNet-18 (pretrained) -> 2-class head
# -------------------------
class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.backbone(x)

# -------------------------
# Dataset: expects subfolders real/ and fake/
# -------------------------
class DeepfakeDataset(Dataset):
    def __init__(self, folder):
        self.samples = []
        self.tf = A.Compose([
            A.SmallestMaxSize(max_size=256),
            A.CenterCrop(224, 224),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

        for cls in ["real", "fake"]:
            cls_path = os.path.join(folder, cls)
            label = 0 if cls.lower() == "real" else 1
            if not os.path.isdir(cls_path):
                raise FileNotFoundError(f"Missing folder: {cls_path}")
            for f in os.listdir(cls_path):
                if f.lower().endswith(IMG_EXTS):
                    self.samples.append((os.path.join(cls_path, f), label))

        if not self.samples:
            raise RuntimeError(f"No images found under {folder}/(real|fake)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        try:
            img = Image.open(p).convert("RGB")
            img = np.array(img)
        except Exception:
            # Fallback if image is unreadable/corrupt
            img = np.zeros((256, 256, 3), dtype=np.uint8)
        x = self.tf(image=img)["image"]
        return x, torch.tensor(y).long()

# -------------------------
# Train
# -------------------------
def train():
    # ⚠️ SET THIS to the folder that contains Train/, Validation/, Test/
    DATASET_PATH = r"C:\Users\aditya1\Desktop\deepfake_project\Dataset"

    train_folder = os.path.join(DATASET_PATH, "Train")
    val_folder   = os.path.join(DATASET_PATH, "Validation")
    test_folder  = os.path.join(DATASET_PATH, "Test")

    # ---- DATA SUMMARY ----
    print("\n========== DATASET SUMMARY ==========")
    tr_real, tr_fake, tr_total = count_images(train_folder)
    va_real, va_fake, va_total = count_images(val_folder)
    te_real, te_fake, te_total = count_images(test_folder)

    print("TRAIN:")
    print(f"  Real: {human_int(tr_real)}")
    print(f"  Fake: {human_int(tr_fake)}")
    print(f"  Total: {human_int(tr_total)}")

    print("\nVALIDATION:")
    print(f"  Real: {human_int(va_real)}")
    print(f"  Fake: {human_int(va_fake)}")
    print(f"  Total: {human_int(va_total)}")

    print("\nTEST (not used during training):")
    print(f"  Real: {human_int(te_real)}")
    print(f"  Fake: {human_int(te_fake)}")
    print(f"  Total: {human_int(te_total)}")

    # ---- TRAINING SETTINGS ----
    batch_size = 16  # good for 4GB VRAM; raise to 32 if memory allows
    epochs = 5
    lr = 1e-4
    img_size = 224

    print("\n---------- TRAINING SETTINGS ----------")
    print(f"Device: {DEVICE}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {img_size}x{img_size}")
    print(f"Epochs: {epochs}")
    print("Model: ResNet-18 (pretrained on ImageNet)")
    print(f"Optimizer: Adam (lr={lr})")
    print("---------------------------------------\n")

    # ---- Datasets & Loaders ----
    train_ds = DeepfakeDataset(train_folder)
    val_ds   = DeepfakeDataset(val_folder)

    pin = (DEVICE == "cuda")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    # ---- Model & Optimizer ----
    model = SimpleClassifier().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Param count info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: total={human_int(total_params)}, trainable={human_int(trainable_params)}")

    best_auc = -1.0
    start_time = time.time()

    for epoch in range(epochs):
        print(f"\n========== EPOCH {epoch+1}/{epochs} ==========")
        # ---- Train ----
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for imgs, labels in tqdm(train_loader, desc="Training", ncols=80):
            imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            logits = model(imgs)
            loss = F.cross_entropy(logits, labels)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()

        train_time = time.time() - t0
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Train Loss: {avg_loss:.4f} | Epoch time: {train_time:.1f}s")

        # ---- Validate ----
        model.eval()
        probs_fake, y_true = [], []
        v0 = time.time()
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Validating", ncols=80):
                imgs = imgs.to(DEVICE, non_blocking=True)
                logits = model(imgs)
                prob_fake = torch.softmax(logits, 1)[:, 1].cpu().numpy()
                probs_fake.extend(prob_fake.tolist())
                y_true.extend(labels.numpy().tolist())

        acc = accuracy_score(y_true, [1 if p >= 0.5 else 0 for p in probs_fake])
        auc = roc_auc_score(y_true, probs_fake)
        val_time = time.time() - v0

        print(f"Validation Accuracy: {acc:.4f}")
        print(f"Validation AUC:      {auc:.4f}")
        print(f"Validation time:     {val_time:.1f}s")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), "best_model.pth")
            print(f"✅ Saved new best model -> best_model.pth (AUC={best_auc:.4f})")

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time/60:.1f} minutes.")
    print("Next: you can evaluate on the TEST set or run the web app.")

if __name__ == "__main__":
    train()
