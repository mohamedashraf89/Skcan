import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.metrics import classification_report
from PIL import Image
import argparse
import time
import numpy as np
from torch.utils.data import WeightedRandomSampler
import os

# CPU-only mode: removed GPU detection and selection
# Force CPU device
device = torch.device("cpu")
print("Using device: cpu (CPU-only mode)")

train_transforms = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(30),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

val_transforms = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

train_dataset = ImageFolder(root="dataset_new/train/", transform=train_transforms)
val_dataset = ImageFolder(root="dataset_new/val/", transform=val_transforms)
test_dataset = ImageFolder(root="dataset_new/test/", transform=val_transforms)


num_classes = len(train_dataset.classes)
print(f"Detected {num_classes} classes: {train_dataset.classes}")
# Debug prints: show dataset roots and classes for each split
print(
    f"Dataset roots: train={train_dataset.root}, val={val_dataset.root}, test={test_dataset.root}"
)
print(f"Train classes ({len(train_dataset.classes)}): {train_dataset.classes}")
print(f"Val classes ({len(val_dataset.classes)}): {val_dataset.classes}")
print(f"Test classes ({len(test_dataset.classes)}): {test_dataset.classes}")
missing_in_val = set(train_dataset.classes) - set(val_dataset.classes)
missing_in_test = set(train_dataset.classes) - set(test_dataset.classes)
if missing_in_val:
    print(
        f"WARNING: {len(missing_in_val)} classes present in train but missing in val: {sorted(missing_in_val)}"
    )
if missing_in_test:
    print(
        f"WARNING: {len(missing_in_test)} classes present in train but missing in test: {sorted(missing_in_test)}"
    )

from collections import Counter

train_counts = Counter(
    getattr(train_dataset, "targets", [s[1] for s in train_dataset.samples])
)
print("Train class distribution:")
for idx, cls in enumerate(train_dataset.classes):
    print(f"  {idx}: {cls} -> {train_counts.get(idx,0)} samples")

# compute class weights (inverse frequency) for imbalance handling
class_counts = [train_counts.get(i, 0) for i in range(len(train_dataset.classes))]
class_weights = None
if sum(class_counts) > 0:
    inv_freq = [1.0 / (c if c > 0 else 1.0) for c in class_counts]
    mean_inv = float(np.mean(inv_freq))
    class_weights = [float(x / mean_inv) for x in inv_freq]
    print(f"Computed class weights: {class_weights}")

# sample-level weights (for WeightedRandomSampler)
sample_weights = None
if class_weights is not None:
    sample_weights = [class_weights[sample[1]] for sample in train_dataset.samples]
    print(
        "Prepared sample-level weights for WeightedRandomSampler (use --use-sampler to enable)."
    )


train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True, pin_memory=(device.type == "cuda")
)
val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False, pin_memory=(device.type == "cuda")
)
test_loader = DataLoader(
    test_dataset, batch_size=32, shuffle=False, pin_memory=(device.type == "cuda")
)

print(
    f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}"
)

from collections import Counter as _Counter

val_counts = _Counter(
    getattr(val_dataset, "targets", [s[1] for s in val_dataset.samples])
)
test_counts = _Counter(
    getattr(test_dataset, "targets", [s[1] for s in test_dataset.samples])
)
print("Val class distribution:")
for idx, cls in enumerate(val_dataset.classes):
    print(f"  {idx}: {cls} -> {val_counts.get(idx,0)}")
print("Test class distribution:")
for idx, cls in enumerate(test_dataset.classes):
    print(f"  {idx}: {cls} -> {test_counts.get(idx,0)}")

# Additional debug info about dataloaders and sample counts
print(
    f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}"
)
print("Initial DataLoader details:")
print(f"  train_loader: {train_loader}")
print(f"  val_loader: {val_loader}")
print(f"  test_loader: {test_loader}")
print(f"Train sample counts (per class): {train_counts}")
print(f"Val sample counts (per class): {val_counts}")
print(f"Test sample counts (per class): {test_counts}")
if sample_weights is not None:
    print(
        f"Sample weights prepared: total={len(sample_weights)}, example={sample_weights[:5]}"
    )
# بناء النموذج (MobileNetV2 مع Transfer Learning)
model = models.mobilenet_v2(pretrained=True)
print("Loaded MobileNetV2 pretrained weights.")

total_params = sum(p.numel() for p in model.parameters())
print(f"Model total parameters: {total_params:,}")

# تجميد الطبقات الأساسية (Freeze base layers)
for param in model.parameters():
    param.requires_grad = False
print("Backbone parameters frozen.")

# Custom head for multi-class classification
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
print(f"Replaced classifier head with Linear({model.last_channel}, {num_classes})")

# show trainable param count after head replacement
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters after head replacement: {trainable_params:,}")

model.to(device)
print(f"Model moved to device: {device}")


def mixup_data(x, y, alpha=0.4):
    """Apply MixUp augmentation: blend two random samples"""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, preds, y_a, y_b, lam):
    """Compute MixUp loss"""
    return lam * criterion(preds, y_a) + (1 - lam) * criterion(preds, y_b)


def train_model(model, criterion, optimizer, num_epochs=50, args=None, scheduler=None):
    """Train the model with validation, early stopping, and checkpointing"""
    best_val_f1 = 0.0
    best_epoch = -1
    epochs_no_improve = 0
    patience = getattr(args, "patience", 5) if args is not None else 5

    def _format_time(s):
        s = int(s)
        h = s // 3600
        m = (s % 3600) // 60
        sec = s % 60
        if h > 0:
            return f"{h}h {m}m {sec}s"
        elif m > 0:
            return f"{m}m {sec}s"
        else:
            return f"{sec}s"

    training_start = time.time()

    for epoch in range(num_epochs):
        epoch_start = time.time()
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
        lrs = sorted({pg["lr"] for pg in optimizer.param_groups})
        print(f"Learning rates: {lrs}")
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(
                device, non_blocking=True
            )  # class indices for CrossEntropy

            optimizer.zero_grad()

            if args is not None and getattr(args, "mixup", False):
                inputs_m, targets_a, targets_b, lam = mixup_data(
                    inputs, labels, alpha=getattr(args, "mixup_alpha", 0.4)
                )
                outputs = model(inputs_m)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            loss.backward()
            if args is not None and getattr(args, "clip_norm", 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), getattr(args, "clip_norm", 2.0)
                )

            optimizer.step()

            running_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if batch_idx % 100 == 0 or batch_idx == len(train_loader):
                now = time.time()
                elapsed_this_epoch = now - epoch_start
                avg_batch_time = elapsed_this_epoch / batch_idx if batch_idx > 0 else 0
                remaining_batches = max(0, len(train_loader) - batch_idx)
                eta_epoch_sec = avg_batch_time * remaining_batches
                print(
                    f"Epoch {epoch+1} Batch {batch_idx}/{len(train_loader)} - batch_loss: {loss.item():.4f} - ETA this epoch: {_format_time(eta_epoch_sec)}"
                )

        train_acc = correct / total if total > 0 else 0.0
        avg_loss = running_loss / len(train_loader) if len(train_loader) > 0 else 0.0
        print(
            f"Epoch {epoch+1}/{num_epochs} completed. Avg Loss: {avg_loss:.4f}, Train Acc: {train_acc:.4f}"
        )

        # Validation
        print("Starting validation...")
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(inputs)
                loss_v = criterion(outputs, labels)
                val_loss += loss_v.item()
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = val_correct / val_total if val_total > 0 else 0.0
        val_loss = val_loss / (len(val_loader) if len(val_loader) > 0 else 1.0)
        val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        print(
            f"Validation completed. Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f}, Val F1 (macro): {val_f1:.4f}"
        )
        now = time.time()
        epoch_elapsed = now - epoch_start
        total_elapsed = now - training_start
        avg_epoch_time = total_elapsed / (epoch + 1)
        remaining_epochs = max(0, num_epochs - (epoch + 1))
        eta_total_sec = avg_epoch_time * remaining_epochs
        est_finish_ts = now + eta_total_sec
        print(
            f"Epoch {epoch+1} duration: {_format_time(epoch_elapsed)} | Avg epoch: {_format_time(avg_epoch_time)} | ETA remaining: {_format_time(eta_total_sec)} (approx finish at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(est_finish_ts))})"
        )

        if scheduler is not None:
            try:
                scheduler.step(val_loss)
            except Exception:
                pass

        # Early stopping & checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            epochs_no_improve = 0
            ckpt_path = f"models/best_model_epoch{best_epoch}_f1{best_val_f1:.4f}.pth"
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
            try:
                with open(
                    os.path.join("models", "classes.txt"), "w", encoding="utf-8"
                ) as f:
                    for cls in train_dataset.classes:
                        f.write(f"{cls}\n")
                print("Saved class labels to models/classes.txt")
            except Exception as e:
                print(f"Warning: failed to save class labels: {e}")
            print(f"New best model saved to {ckpt_path}")
        else:
            epochs_no_improve += 1
            print(
                f"No improvement for {epochs_no_improve} epochs (best F1: {best_val_f1:.4f})."
            )

        if epochs_no_improve >= patience:
            print(
                f"Early stopping: no improvement for {patience} epochs. Best Val F1: {best_val_f1:.4f} at epoch {best_epoch}."
            )
            break


# Evaluation
def evaluate_model(model, test_loader):
    """Evaluate model on test set and print metrics"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n--- Evaluation Metrics ---")
    print(f"Accuracy: {accuracy_score(all_labels, all_preds):.4f}")
    print(
        f"Precision (macro): {precision_score(all_labels, all_preds, average='macro', zero_division=0):.4f}"
    )
    print(
        f"Recall (macro): {recall_score(all_labels, all_preds, average='macro', zero_division=0):.4f}"
    )
    print(
        f"F1-Score (macro): {f1_score(all_labels, all_preds, average='macro', zero_division=0):.4f}"
    )
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))
    try:
        print("\nPer-class classification report:")
        print(
            classification_report(
                all_labels,
                all_preds,
                target_names=train_dataset.classes,
                zero_division=0,
            )
        )
    except Exception:
        pass


# Prediction
def predict_image(image_path, model, transform):
    """Predict class for a single image"""
    if not os.path.exists(image_path):
        print("Error: Image path does not exist!")
        return

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device, non_blocking=True)

    model.eval()
    with torch.no_grad():
        print(f"Predicting {image_path} on device {device}...")
        output = model(image)  # shape (1, num_classes)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        top_idx = int(probs.argmax())
        top_prob = probs[top_idx]
        class_name = None
        try:
            class_name = train_dataset.classes[top_idx]
        except Exception:
            class_name = str(top_idx)
        topk = sorted([(i, p) for i, p in enumerate(probs)], key=lambda x: -x[1])[:3]
        topk_str = ", ".join(
            [
                (
                    f"{train_dataset.classes[i]}:{p:.2f}"
                    if i < len(train_dataset.classes)
                    else f"{i}:{p:.2f}"
                )
                for i, p in topk
            ]
        )

    print(
        f"\nPrediction for {image_path}: {class_name} (Confidence: {top_prob:.2f}) - Top3: {topk_str}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train skin disease multiclass model with improved options"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--resume", action="store_true", help="Resume training from last checkpoint"
    )
    parser.add_argument(
        "--mixup", action="store_true", help="Enable MixUp augmentation"
    )
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    parser.add_argument(
        "--use-sampler",
        action="store_true",
        help="Use WeightedRandomSampler to combat imbalance",
    )
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Pass class weights to CrossEntropyLoss",
    )
    parser.add_argument(
        "--label-smoothing", type=float, default=0.0, help="Label smoothing factor"
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--clip-norm", type=float, default=2.0)
    parser.add_argument("--num-workers", type=int, default=2)
    # CPU-only mode: --gpu option removed

    args = parser.parse_args()
    print(f"Parsed args: {args}")
    # recreate loaders with args
    train_loader = None
    if getattr(args, "use_sampler", False) and sample_weights is not None:
        sampler = WeightedRandomSampler(
            sample_weights, num_samples=len(sample_weights), replacement=True
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        print("Using WeightedRandomSampler for training loader.")
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    class_weights_tensor = None
    if getattr(args, "use_class_weights", False) and class_weights is not None:
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
        class_weights_tensor = class_weights_tensor.to(device)

    try:
        if (
            class_weights_tensor is not None
            or getattr(args, "label_smoothing", 0.0) > 0.0
        ):
            criterion = nn.CrossEntropyLoss(
                weight=class_weights_tensor, label_smoothing=args.label_smoothing
            )
        else:
            criterion = nn.CrossEntropyLoss()
    except TypeError:
        # older PyTorch versions may not support label_smoothing arg
        if class_weights_tensor is not None:
            criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        else:
            criterion = nn.CrossEntropyLoss()

    if args.weight_decay > 0:
        optimizer = optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, args.patience // 2)
    )

    start_epoch = 0
    if getattr(args, "resume", False):
        # Find latest checkpoint
        best_model_files = [
            f for f in os.listdir("models") if f.startswith("best_model_epoch")
        ]
        if best_model_files:
            best_model_files.sort(
                key=lambda x: int(x.split("epoch")[1].split("_")[0]), reverse=True
            )
            latest_ckpt = os.path.join("models", best_model_files[0])
            print(f"Resuming from checkpoint: {latest_ckpt}")
            try:
                ckpt = torch.load(latest_ckpt, map_location=device)
                model.load_state_dict(ckpt)
                start_epoch = int(best_model_files[0].split("epoch")[1].split("_")[0])
                print(f"Loaded model from epoch {start_epoch}")
            except Exception as e:
                print(f"Warning: Could not load checkpoint: {e}")
                start_epoch = 0
        else:
            print("No checkpoint found, starting from scratch")

    # Training
    print("Starting Initial Training with enhancements...")
    train_model(
        model,
        criterion,
        optimizer,
        num_epochs=args.epochs,
        args=args,
        scheduler=scheduler,
    )

    # Fine-Tuning
    print("\nStarting Fine-Tuning...")
    unfreeze_blocks = 3
    print(f"Unfreezing last {unfreeze_blocks} feature blocks...")
    for param in model.features[-unfreeze_blocks:].parameters():
        param.requires_grad = True
    unfrozen = [name for name, p in model.named_parameters() if p.requires_grad]
    print(f"Unfrozen parameter count: {len(unfrozen)}. Example names: {unfrozen[:6]}")

    if args.weight_decay > 0:
        optimizer = optim.AdamW(
            [
                {
                    "params": model.features[-unfreeze_blocks:].parameters(),
                    "lr": args.lr * 0.1,
                },
                {"params": model.classifier.parameters(), "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = optim.Adam(
            [
                {
                    "params": list(model.features)[-unfreeze_blocks:].parameters(),
                    "lr": args.lr * 0.1,
                },
                {"params": model.classifier.parameters(), "lr": args.lr},
            ]
        )
    print(
        f"Optimizer re-created for fine-tuning with param groups: {[pg['lr'] for pg in optimizer.param_groups]}"
    )

    train_model(
        model,
        criterion,
        optimizer,
        num_epochs=max(3, args.epochs // 2),
        args=args,
        scheduler=scheduler,
    )

    # Save final model
    print("Saving model to models/skin_multiclass_model.pth ...")
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/skin_multiclass_model.pth")
    try:
        with open(os.path.join("models", "classes.txt"), "w", encoding="utf-8") as f:
            for cls in train_dataset.classes:
                f.write(f"{cls}\n")
        print("Saved class labels to models/classes.txt")
    except Exception as e:
        print(f"Warning: failed to save class labels: {e}")
    print("Model saved to models/skin_multiclass_model.pth")

    evaluate_model(model, test_loader)

    image_path = input(
        "\nEnter path to a new skin image for prediction (e.g., 'new_image.jpg'): "
    )
    predict_image(image_path, model, val_transforms)
