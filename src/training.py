# training.py

import argparse
import os
import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from data.dataset import HAM10000Dataset
from data.preprocessing import get_train_transforms, get_valid_transforms

from models.efficientnet import EfficientNetB0
from models.resnet import ResNet50


# ---------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return running_loss / len(loader), acc, f1


# ---------------------------------------------------------------
# Validation Loop
# ---------------------------------------------------------------
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    return running_loss / len(loader), acc, f1, all_labels, all_preds


# ---------------------------------------------------------------
# Save Confusion Matrix to MLflow
# ---------------------------------------------------------------
def log_confusion_matrix(labels, preds, class_names, save_path="artifacts/confusion_matrix.png"):
    os.makedirs("artifacts", exist_ok=True)

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    mlflow.log_artifact(save_path)


# ---------------------------------------------------------------
# Main Training Flow
# ---------------------------------------------------------------
def main(args):

    # MLflow setup
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("HAM10000 Classification")

    with mlflow.start_run(run_name=args.model):

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using device:", device)

        # -----------------------------
        # Load Datasets
        # -----------------------------
        train_ds = HAM10000Dataset(args.train_csv, transforms=get_train_transforms())
        val_ds = HAM10000Dataset(args.val_csv, transforms=get_valid_transforms())

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

        # -----------------------------
        # Select Model
        # -----------------------------
        if args.model == "efficientnet":
            model = EfficientNetB0(num_classes=7)
        elif args.model == "resnet":
            model = ResNet50(num_classes=7)
        else:
            raise ValueError("Model must be 'efficientnet' or 'resnet'")

        model = model.to(device)

        # -----------------------------
        # Loss & Optimizer
        # -----------------------------
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        # Log hyperparameters
        mlflow.log_params({
            "model": args.model,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "epochs": args.epochs
        })

        class_names = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

        # -----------------------------
        # Training Loop
        # -----------------------------
        best_val_acc = 0

        for epoch in range(args.epochs):
            print(f"\nEpoch {epoch+1}/{args.epochs}")

            train_loss, train_acc, train_f1 = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, val_acc, val_f1, labels, preds = validate(
                model, val_loader, criterion, device
            )

            print(f" Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
            print(f" Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")

            # MLflow logging
            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_f1": train_f1,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1
            }, step=epoch)

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                os.makedirs("models", exist_ok=True)

                model_path = f"models/{args.model}_best.pth"
                torch.save(model.state_dict(), model_path)
                mlflow.log_artifact(model_path)

                # Log confusion matrix
                log_confusion_matrix(labels, preds, class_names)

                print(f"🔥 Saved best model → {model_path}")

        # Save full MLflow model (for API deployment)
        mlflow.pytorch.log_model(model, "final_pytorch_model")

        print("\nTraining complete.")


# ---------------------------------------------------------------
# CLI Arguments
# ---------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, required=True,
                        help="efficientnet or resnet")
    parser.add_argument("--train_csv", type=str, default="data/train.csv")
    parser.add_argument("--val_csv", type=str, default="data/val.csv")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)

    args = parser.parse_args()

    main(args)