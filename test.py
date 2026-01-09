# test.py
import os, time, torch, numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from tqdm import tqdm

# Reuse classes/constants from train.py
from train import DeepfakeDataset, SimpleClassifier, DEVICE

# Try to import matplotlib for ROC; if unavailable, we'll skip plotting.
try:
    import matplotlib.pyplot as plt
    from sklearn.metrics import RocCurveDisplay
    HAS_MPL = True
except Exception:
    HAS_MPL = False


@torch.inference_mode()
def evaluate():
    # ⚠️ Set this to your dataset path (same as train.py)
    DATASET_PATH = r"C:\Users\aditya1\Desktop\deepfake_project\Dataset"
    test_folder  = os.path.join(DATASET_PATH, "Test")

    batch_size   = 64
    num_workers  = 0
    pin          = (DEVICE == "cuda")

    # ---- Dataset & Loader ----
    ds = DeepfakeDataset(test_folder)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=pin)

    # ---- Model ----
    model = SimpleClassifier().to(DEVICE)
    state = torch.load("best_model.pth", map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    # ---- Inference with progress bar ----
    probs, labels = [], []
    n_samples = len(ds)
    n_batches = len(dl)

    print("\n========== TEST EVALUATION ==========")
    print(f"Device: {DEVICE}")
    print(f"Samples: {n_samples:,} | Batch size: {batch_size} | Batches: {n_batches}")
    t0 = time.time()

    for x, y in tqdm(dl, desc="Evaluating", ncols=90, leave=True):
        x = x.to(DEVICE, non_blocking=True)
        logits = model(x)
        p_fake = torch.softmax(logits, 1)[:, 1].detach().cpu().numpy()
        probs.extend(p_fake.tolist())
        labels.extend(y.numpy().tolist())

    elapsed = time.time() - t0
    throughput = n_samples / max(1e-6, elapsed)

    # ---- Metrics ----
    probs = np.array(probs)
    labels = np.array(labels)
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, probs)
    cm  = confusion_matrix(labels, preds)

    print("\n---------- RESULTS ----------")
    print(f"TEST Accuracy: {acc:.4f}")
    print(f"TEST AUC:      {auc:.4f}")
    print("Confusion Matrix [tn fp; fn tp]:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(labels, preds, digits=4))
    print(f"\nTime: {elapsed:.2f}s | Throughput: {throughput:.2f} imgs/s")

    # ---- ROC Plot (optional) ----
    if HAS_MPL:
        RocCurveDisplay.from_predictions(labels, probs)
        plt.title("ROC Curve (Test)")
        plt.savefig("roc_test.png", dpi=150, bbox_inches="tight")
        print("Saved ROC curve -> roc_test.png")
    else:
        print("matplotlib not found: skipping ROC plot. Install with `pip install matplotlib`.")


if __name__ == "__main__":
    evaluate()
