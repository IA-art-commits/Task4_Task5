import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
# Configuration
# =========================

CSV_PATH = "network_data.csv"  # Kaggle CSV renamed/saved as this in the project folder

TEST_SIZE = 0.2        # 20% of data for test set
VAL_SIZE = 0.1         # 10% of training data for validation
BATCH_SIZE = 256
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3
RANDOM_STATE = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_SIZE = 9         # 9x9 images
N_EXAMPLE_IMAGES = 10  # how many PNGs per class to save
IMAGE_OUTPUT_DIR = "flow_images"
CORR_FIG_PATH = "feature_correlation_heatmap.png"
CM_FIG_PATH = "confusion_matrix_heatmap.png"
PREDICTIONS_CSV = "ddos_predictions.csv"


# =========================
# Dataset class for CNN
# =========================

class NetworkImageDataset(Dataset):
    """Wrap numeric feature vectors as small grayscale images for CNN input."""

    def __init__(self, X, y, image_size=9):
        """
        X: numpy array [num_samples, num_features] (already scaled)
        y: numpy array [num_samples] with labels 0 or 1
        """
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.image_size = image_size
        self.num_features = X.shape[1]
        self.num_pixels = image_size * image_size
        if self.num_pixels < self.num_features:
            raise ValueError(
                f"Image size {image_size}x{image_size}={self.num_pixels} "
                f"is smaller than number of features {self.num_features}"
            )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        features = self.X[idx]
        pad_len = self.num_pixels - self.num_features
        if pad_len > 0:
            features = np.pad(features, (0, pad_len), mode="constant")
        img = features.reshape(self.image_size, self.image_size)
        img = np.expand_dims(img, axis=0)  # [1, H, W]
        label = self.y[idx]
        return torch.from_numpy(img), torch.tensor(label)


# =========================
# CNN model
# =========================

class DDoSCNN(nn.Module):
    """Simple CNN for binary classification on 1x9x9 images."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),   # 9x9 -> 4x4
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)    # 4x4 -> 2x2
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x.view(-1)


# =========================
# Helpers
# =========================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * labels.size(0)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels, all_preds = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            running_loss += loss.item() * labels.size(0)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
    labels_concat = np.concatenate(all_labels) if all_labels else np.array([])
    preds_concat = np.concatenate(all_preds) if all_preds else np.array([])
    return running_loss / total, correct / total, labels_concat, preds_concat


def detect_label_column(df):
    candidates = [" Label", "Label"]
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(
        f"Could not find label column. Available columns: {list(df.columns)}; "
        f"expected one of {candidates}"
    )


def detect_flow_id_column(df):
    candidates = ["Flow ID", "Flow_ID", "FlowID"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def vector_to_image(vec, image_size=9):
    num_features = vec.shape[0]
    num_pixels = image_size * image_size
    if num_pixels < num_features:
        raise ValueError(
            f"Image size {image_size}x{image_size}={num_pixels} "
            f"is smaller than number of features {num_features}"
        )
    pad_len = num_pixels - num_features
    if pad_len > 0:
        vec = np.pad(vec, (0, pad_len), mode="constant")
    img = vec.reshape(image_size, image_size)
    return img


def save_example_images(X, y, output_dir, image_size=9, n_per_class=10):
    os.makedirs(output_dir, exist_ok=True)
    class_names = {0: "BENIGN", 1: "DDoS"}
    for class_label in [0, 1]:
        indices = np.where(y == class_label)[0]
        if len(indices) == 0:
            print(f"[WARN] No samples found for class {class_label}")
            continue
        if len(indices) > n_per_class:
            selected = np.random.choice(indices, size=n_per_class, replace=False)
        else:
            selected = indices
        for i, idx in enumerate(selected):
            vec = X[idx]
            img = vector_to_image(vec, image_size=image_size)
            vmin, vmax = img.min(), img.max()
            if vmax > vmin:
                img_norm = (img - vmin) / (vmax - vmin)
            else:
                img_norm = np.zeros_like(img)
            plt.figure(figsize=(2, 2))
            plt.imshow(img_norm, cmap="gray", interpolation="nearest")
            plt.axis("off")
            plt.title(f"{class_names[class_label]} (idx {idx})", fontsize=8)
            filename = f"{class_names[class_label].lower()}_{i:02d}.png"
            save_path = os.path.join(output_dir, filename)
            plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
            plt.close()
            print(f"[INFO] Saved {class_names[class_label]} image to: {save_path}")


def plot_feature_correlation(df, numeric_cols, out_path):
    print(f"[INFO] Plotting feature correlation heatmap to {out_path}")
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(10, 8))
    im = plt.imshow(corr, cmap="viridis", aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title("Feature Correlation Heatmap")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_confusion_matrix_heatmap(cm, out_path):
    plt.figure(figsize=(4, 4))
    im = plt.imshow(cm, cmap="Blues")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title("Confusion Matrix Heatmap")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    tick_labels = ["BENIGN", "DDoS"]
    plt.xticks([0, 1], tick_labels)
    plt.yticks([0, 1], tick_labels)
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# =========================
# Main
# =========================

def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"CSV file '{CSV_PATH}' not found. "
            "Save or rename the Kaggle 'network data' CSV to this name and put it next to this script."
        )

    print(f"[INFO] Loading data from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)

    label_col = detect_label_column(df)
    flow_id_col = detect_flow_id_column(df)
    print(f"[INFO] Using label column: {label_col!r}")
    if flow_id_col is not None:
        print(f"[INFO] Using flow-id column: {flow_id_col!r}")
        flow_ids = df[flow_id_col].astype(str).values
    else:
        print("[WARN] No flow-id column found; will not output Flow IDs.")
        flow_ids = np.array([str(i) for i in range(len(df))])

    # Labels
    labels_text = df[label_col].astype(str)
    y = (labels_text.str.strip() == "DDoS").astype("int64").to_numpy()

    # Numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if label_col in numeric_cols:
        numeric_cols.remove(label_col)

    df = df.replace([np.inf, -np.inf], np.nan)
    df[numeric_cols] = df[numeric_cols].fillna(0.0)
    X = df[numeric_cols].values

    # Feature correlation heatmap
    plot_feature_correlation(df, numeric_cols, CORR_FIG_PATH)

    # Class distribution
    unique, counts = np.unique(y, return_counts=True)
    class_dist = dict(zip(unique, counts))
    print(f"[INFO] Class distribution (0=BENIGN, 1=DDoS): {class_dist}")

    # Train/val/test split
    X_train, X_test, y_train, y_test, flow_ids_train, flow_ids_test = train_test_split(
        X, y, flow_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    print(f"[INFO] Train size: {len(X_train)}")
    print(f"[INFO] Val size:   {len(X_val)}")
    print(f"[INFO] Test size:  {len(X_test)}")

    # Standardization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X)

    # Save example images for documentation
    print(f"[INFO] Saving example PNG images to '{IMAGE_OUTPUT_DIR}'")
    save_example_images(X_train_scaled, y_train, IMAGE_OUTPUT_DIR,
                        image_size=IMAGE_SIZE, n_per_class=N_EXAMPLE_IMAGES)

    # Datasets & loaders
    train_ds = NetworkImageDataset(X_train_scaled, y_train, image_size=IMAGE_SIZE)
    val_ds = NetworkImageDataset(X_val_scaled, y_val, image_size=IMAGE_SIZE)
    test_ds = NetworkImageDataset(X_test_scaled, y_test, image_size=IMAGE_SIZE)
    all_ds = NetworkImageDataset(X_all_scaled, y, image_size=IMAGE_SIZE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    all_loader = DataLoader(all_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model setup
    model = DDoSCNN().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    best_state_dict = None

    print(f"[INFO] Training on device: {DEVICE}")
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        print(
            f"Epoch {epoch:02d}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state_dict = model.state_dict()

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # Evaluate on test set
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, DEVICE)
    print("======================================")
    print(f"[RESULT] Test loss:     {test_loss:.4f}")
    print(f"[RESULT] Test accuracy: {test_acc:.4f}")
    print("======================================")

    if y_true.size > 0:
        report = classification_report(y_true, y_pred, target_names=["BENIGN", "DDoS"])
        cm = confusion_matrix(y_true, y_pred)
    else:
        report = "No test samples."
        cm = np.zeros((2, 2), dtype=int)

    print("[RESULT] Classification report:\n", report)
    print("[RESULT] Confusion matrix:\n", cm)

    # Plot confusion matrix heatmap
    plot_confusion_matrix_heatmap(cm, CM_FIG_PATH)

    # DDoS recognition over entire dataset
    model.eval()
    all_preds = []
    with torch.no_grad():
        for imgs, labels in all_loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            all_preds.append(preds.cpu().numpy())
    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_preds_int = all_preds.astype(int)

    # find Flow IDs predicted as DDoS (1)
    ddos_indices = np.where(all_preds_int == 1)[0]
    ddos_flow_ids = [flow_ids[i] for i in ddos_indices]

    print("======================================")
    print(f"[RESULT] Total flows in dataset: {len(flow_ids)}")
    print(f"[RESULT] Total flows predicted as DDoS: {len(ddos_flow_ids)}")
    print("Sample of DDoS Flow IDs (first 20):")
    for fid in ddos_flow_ids[:20]:
        print("  ", fid)

    # Save predictions with Flow IDs
    pred_df = pd.DataFrame({
        "Flow ID": flow_ids,
        "TrueLabel": y,
        "PredictedLabel": all_preds_int
    })
    pred_df.to_csv(PREDICTIONS_CSV, index=False)
    print(f"[INFO] Saved all predictions to '{PREDICTIONS_CSV}'")

    # Save model & scaler & metrics
    torch.save(model.state_dict(), "ddos_cnn.pth")
    np.savez("scaler_stats.npz", mean=scaler.mean_, scale=scaler.scale_)

    with open("metrics.txt", "w") as f:
        f.write(f"Test loss: {test_loss:.4f}\n")
        f.write(f"Test accuracy: {test_acc:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(report + "\n")
        f.write("Confusion matrix:\n")
        f.write(str(cm) + "\n")
        f.write(f"Total flows: {len(flow_ids)}\n")
        f.write(f"Total predicted DDoS: {len(ddos_flow_ids)}\n")

    print("[INFO] Saved model to ddos_cnn.pth")
    print("[INFO] Saved scaler stats to scaler_stats.npz")
    print("[INFO] Saved metrics to metrics.txt")
    print(f"[INFO] Saved feature correlation heatmap to {CORR_FIG_PATH}")
    print(f"[INFO] Saved confusion matrix heatmap to {CM_FIG_PATH}")
    print(f"[INFO] Saved example PNG flow images to '{IMAGE_OUTPUT_DIR}'")
    print(f"[INFO] Saved predictions with Flow IDs to '{PREDICTIONS_CSV}'")


if __name__ == "__main__":
    main()
