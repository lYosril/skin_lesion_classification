# evaluate.py

import argparse
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import mlflow
import mlflow.pytorch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

from data.dataset import HAM10000Dataset
from data.preprocessing import get_valid_transforms

from models.efficientnet import EfficientNetB0
from models.resnet import ResNet50


CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


# ---------------------------------------------------------------
# Create directory safely
# ---------------------------------------------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------
# Log & save confusion matrix
# ---------------------------------------------------------------
def save_confusion_matrix(labels, preds, model_name):
    ensure_dir("artifacts")

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    path = f"artifacts/cm_{model_name}.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    mlflow.log_artifact(path)
    print(f"[INFO] Saved confusion matrix → {path}")


# ---------------------------------------------------------------
# Log & save classification report
# ---------------------------------------------------------------
def save_classification_report(labels, preds, model_name):
    ensure_dir("artifacts")

    report = classification_report(labels, preds, target_names=CLASS_NAMES)
    path = f"artifacts/report_{model_name}.txt"

    with open(path, "w") as f:
        f.write(report)

    mlflow.log_artifact(path)
    print(f"[INFO] Saved classification report → {path}")


# ---------------------------------------------------------------
# Log ROC Curve
# ---------------------------------------------------------------
def save_roc_curve(model, loader, device, model_name):
    ensure_dir("artifacts")

    model.eval()
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)

            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    plt.figure(figsize=(8, 6))
    for i in range(len(CLASS_NAMES)):
        fpr, tpr, _ = roc_curve(all_labels == i, all_probs[:, i])
        auc_score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{CLASS_NAMES[i]} (AUC={auc_score:.2f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")

    path = f"artifacts/roc_{model_name}.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    mlflow.log_artifact(path)
    print(f"[INFO] Saved ROC curve → {path}")


# ---------------------------------------------------------------
# Evaluate a single model + log to MLflow
# ---------------------------------------------------------------
def evaluate_model(model_name, model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)

            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")

    print(f"\n===== {model_name.upper()} Evaluation =====")
    print(f"Accuracy:  {acc:.4f}")
    print(f"F1-score:  {f1:.4f}")

    # MLflow metrics
    mlflow.log_metric(f"{model_name}_accuracy", acc)
    mlflow.log_metric(f"{model_name}_f1", f1)

    # Save artifacts
    save_confusion_matrix(all_labels, all_preds, model_name)
    save_classification_report(all_labels, all_preds, model_name)
    save_roc_curve(model, loader, device, model_name)

    return acc, f1


# ---------------------------------------------------------------
# Overall comparison bar chart
# ---------------------------------------------------------------
def plot_comparison(results):
    ensure_dir("artifacts")

    names = list(results.keys())
    acc = [results[m][0] for m in names]
    f1 = [results[m][1] for m in names]

    x = np.arange(len(names))
    width = 0.35

    plt.figure(figsize=(7, 5))

    plt.bar(x - width/2, acc, width, label="Accuracy")
    plt.bar(x + width/2, f1, width, label="F1-score")

    plt.xticks(x, names)
    plt.ylabel("Score")
    plt.title("Model Comparison")
    plt.legend()

    path = "artifacts/comparison_barplot.png"
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    mlflow.log_artifact(path)
    print(f"[INFO] Saved comparison barplot → {path}")


# ---------------------------------------------------------------
# Main Evaluation Workflow
# ---------------------------------------------------------------
def main(args):

    mlflow.set_experiment("HAM10000 Evaluation")

    with mlflow.start_run(run_name="Model Comparison"):

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using device:", device)

        # Load validation dataset
        val_ds = HAM10000Dataset(args.val_csv, transforms=get_valid_transforms())
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        results = {}

        # -----------------------------------------------------------
        # EfficientNet
        # -----------------------------------------------------------
        eff_path = "models/efficientnet_best.pth"
        if os.path.exists(eff_path):
            eff_model = EfficientNetB0(num_classes=7).to(device)
            eff_model.load_state_dict(torch.load(eff_path, map_location=device))
            results["efficientnet"] = evaluate_model("efficientnet", eff_model, val_loader, device)
        else:
            print("[WARNING] efficientnet_best.pth not found!")

        # -----------------------------------------------------------
        # ResNet
        # -----------------------------------------------------------
        res_path = "models/resnet_best.pth"
        if os.path.exists(res_path):
            res_model = ResNet50(num_classes=7).to(device)
            res_model.load_state_dict(torch.load(res_path, map_location=device))
            results["resnet"] = evaluate_model("resnet", res_model, val_loader, device)
        else:
            print("[WARNING] resnet_best.pth not found!")

        # -----------------------------------------------------------
        # Summary + Comparison chart
        # -----------------------------------------------------------
        print("\n==================== SUMMARY ====================")
        for name, (acc, f1) in results.items():
            print(f"{name.upper()} → Accuracy: {acc:.4f} | F1: {f1:.4f}")
        print("=================================================\n")

        plot_comparison(results)

        # Log final summary to MLflow
        for name, (acc, f1) in results.items():
            mlflow.log_metric(f"{name}_acc_final", acc)
            mlflow.log_metric(f"{name}_f1_final", f1)


# ---------------------------------------------------------------
# CLI
# ---------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--val_csv", type=str, default="data/val.csv")
    parser.add_argument("--batch_size", type=int, default=32)

    args = parser.parse_args()

    main(args)
