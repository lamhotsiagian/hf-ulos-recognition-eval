import os
import json

import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    AutoConfig,
)
import evaluate
from tqdm import tqdm
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
    matthews_corrcoef,
    cohen_kappa_score,
    hamming_loss,
    top_k_accuracy_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt

# =============================
# CONFIG
# =============================
DATA_DIR = "data/ulos"

MODELS = {
    "CNN_ResNet50": "models/ulos-resnet-50",
    "ViT_Transformer": "models/ulos-vit",
}

PRINT_PER_SAMPLE = True  # set False if test set is huge
OUTPUT_DIR = "eval_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================
# HUGGING FACE METRICS
# =============================
accuracy_metric = evaluate.load("accuracy")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")
f1_metric = evaluate.load("f1")


# =============================
# DATASET INFO
# =============================
def print_dataset_info(dataset):
    print("\n=== DATASET INFO ===")
    for split in dataset.keys():
        print(f"{split}: {len(dataset[split])} samples")

    labels = dataset["train"].features["label"].names
    print("\nClass labels (index → name):")
    for i, label in enumerate(labels):
        print(f"{i}: {label}")

    print("\nTrain split class distribution:")
    counts = {}
    for ex in dataset["train"]:
        counts[ex["label"]] = counts.get(ex["label"], 0) + 1
    for idx, cnt in counts.items():
        print(f"{labels[idx]}: {cnt}")
    print("====================================\n")


# =============================
# MODEL DETAILS
# =============================
def print_model_details(model_path, model_name):
    config = AutoConfig.from_pretrained(model_path)

    print(f"\n==============================")
    print(f" MODEL DETAILS — {model_name}")
    print(f"==============================")

    print("\nModel Path     :", model_path)
    print("Model Type     :", config.model_type)
    print("Config Class   :", config.__class__.__name__)
    print("Hidden Size    :", getattr(config, "hidden_size", "N/A"))
    print("Num Layers     :", getattr(config, "num_hidden_layers", "N/A"))
    print("Num Heads      :", getattr(config, "num_attention_heads", "N/A"))
    print("Num Labels     :", getattr(config, "num_labels", "N/A"))
    print("Image Size     :", getattr(config, "image_size", "N/A"))
    print("Patch Size     :", getattr(config, "patch_size", "N/A"))
    print("ID2Label Map   :", getattr(config, "id2label", {}))

    model = AutoModelForImageClassification.from_pretrained(model_path)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\nTotal Parameters :", f"{total_params:,}")
    print("Trainable Params :", f"{trainable_params:,}")
    print("====================================\n")


# =============================
# CONFUSION MATRIX HEATMAP
# =============================
def save_confusion_heatmap(cm, labels, model_name):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion Matrix — {model_name}")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)

    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()

    safe_name = model_name.replace(" ", "_")
    out_path = os.path.join(OUTPUT_DIR, f"confusion_{safe_name}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix heatmap to: {out_path}")


# =============================
# EVALUATION FUNCTION
# =============================
def evaluate_model(model_path, model_name, dataset):
    test_ds = dataset["test"]
    labels = test_ds.features["label"].names
    num_classes = len(labels)

    processor = AutoImageProcessor.from_pretrained(model_path)
    model = AutoModelForImageClassification.from_pretrained(model_path)
    model.eval()

    y_true = []
    y_pred = []
    prob_list = []

    if PRINT_PER_SAMPLE:
        print(f"\n=== PER-SAMPLE RESULTS — {model_name} ===")
        print("(PASS = correct | FAIL = incorrect)\n")

    for i, sample in enumerate(tqdm(test_ds, desc=f"Evaluating {model_name}")):
        img = sample["image"].convert("RGB")
        true_label_idx = sample["label"]
        true_label_name = labels[true_label_idx]

        inputs = processor(img, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_name = labels[pred_idx]

        y_true.append(true_label_idx)
        y_pred.append(pred_idx)
        prob_list.append(probs)

        if PRINT_PER_SAMPLE:
            status = "PASS ✅" if pred_idx == true_label_idx else "FAIL ❌"
            print(
                f"Test #{i+1:03d} | True: {true_label_name:20s} | "
                f"Pred: {pred_name:20s} | {status}"
            )

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_proba = np.vstack(prob_list)

    # ---------------------------
    # HUGGING FACE METRICS
    # ---------------------------
    acc = accuracy_metric.compute(predictions=y_pred, references=y_true)["accuracy"]

    precision_macro = precision_metric.compute(
        predictions=y_pred, references=y_true, average="macro"
    )["precision"]
    precision_weighted = precision_metric.compute(
        predictions=y_pred, references=y_true, average="weighted"
    )["precision"]

    recall_macro = recall_metric.compute(
        predictions=y_pred, references=y_true, average="macro"
    )["recall"]
    recall_weighted = recall_metric.compute(
        predictions=y_pred, references=y_true, average="weighted"
    )["recall"]

    f1_macro = f1_metric.compute(
        predictions=y_pred, references=y_true, average="macro"
    )["f1"]
    f1_weighted = f1_metric.compute(
        predictions=y_pred, references=y_true, average="weighted"
    )["f1"]
    f1_per_class = f1_metric.compute(
        predictions=y_pred, references=y_true, average=None
    )["f1"]

    # ---------------------------
    # SKLEARN METRICS
    # ---------------------------
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    ham_loss = hamming_loss(y_true, y_pred)

    top3_acc = top_k_accuracy_score(y_true, y_proba, k=min(3, num_classes))
    top5_acc = top_k_accuracy_score(y_true, y_proba, k=min(5, num_classes))

    try:
        ll = log_loss(y_true, y_proba)
    except ValueError:
        ll = None

    try:
        y_true_bin = label_binarize(y_true, classes=np.arange(num_classes))
        roc_auc_macro = roc_auc_score(
            y_true_bin, y_proba, average="macro", multi_class="ovr"
        )
    except ValueError:
        roc_auc_macro = None

    cm = confusion_matrix(y_true, y_pred)
    cls_report = classification_report(
        y_true, y_pred, target_names=labels, digits=4
    )

    metrics = {
        "model_name": model_name,
        "accuracy": acc,
        "precision_macro": precision_macro,
        "precision_weighted": precision_weighted,
        "recall_macro": recall_macro,
        "recall_weighted": recall_weighted,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "f1_per_class": dict(zip(labels, f1_per_class)),
        "balanced_accuracy": balanced_acc,
        "mcc": mcc,
        "cohen_kappa": kappa,
        "hamming_loss": ham_loss,
        "top3_accuracy": top3_acc,
        "top5_accuracy": top5_acc,
        "log_loss": ll,
        "roc_auc_macro_ovr": roc_auc_macro,
        "labels": labels,
    }

    return metrics, cm, cls_report, labels


# =============================
# EXPORT HELPERS
# =============================
def export_metrics_json(all_metrics):
    out_path = os.path.join(OUTPUT_DIR, "results_metrics.json")
    with open(out_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Saved JSON metrics to: {out_path}")


def export_metrics_csv(all_metrics):
    # Flatten per-model metrics (excluding f1_per_class and labels)
    rows = []
    for model_name, m in all_metrics.items():
        row = {"model_name": model_name}
        for k, v in m.items():
            if k in ["f1_per_class", "labels"]:
                continue
            row[k] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, "results_metrics.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved CSV metrics to: {out_path}")

    # Also export per-class F1 for each model
    for model_name, m in all_metrics.items():
        f1_pc = m.get("f1_per_class", {})
        df_f1 = pd.DataFrame(
            {"class": list(f1_pc.keys()), "f1_score": list(f1_pc.values())}
        )
        safe_name = model_name.replace(" ", "_")
        out_f1 = os.path.join(OUTPUT_DIR, f"f1_per_class_{safe_name}.csv")
        df_f1.to_csv(out_f1, index=False)
        print(f"Saved per-class F1 CSV for {model_name} to: {out_f1}")


# =============================
# MAIN
# =============================
if __name__ == "__main__":
    dataset = load_dataset("imagefolder", data_dir=DATA_DIR)

    print_dataset_info(dataset)

    all_metrics = {}
    confusion_mats = {}
    reports = {}

    for model_name, model_path in MODELS.items():
        print_model_details(model_path, model_name)

        metrics, cm, cls_report, labels = evaluate_model(
            model_path, model_name, dataset
        )

        all_metrics[model_name] = metrics
        confusion_mats[model_name] = (cm, labels)
        reports[model_name] = cls_report

        print(f"\n======== SUMMARY METRICS — {model_name} ========\n")
        for k, v in metrics.items():
            if isinstance(v, dict):
                print(f"{k}:")
                for cls, val in v.items():
                    print(f"  {cls:20s}: {val:.4f}")
            elif k in ["labels", "model_name"]:
                print(f"{k}: {v}")
            elif v is None:
                print(f"{k}: N/A")
            else:
                print(f"{k}: {v:.4f}")

        print("\nConfusion Matrix (rows = true, cols = pred):")
        df_cm = pd.DataFrame(cm, index=labels, columns=labels)
        print(df_cm)

        print("\nClassification Report:")
        print(cls_report)

        # save heatmap
        save_confusion_heatmap(cm, labels, model_name)

        print("\n============================================\n")

    # Export JSON & CSV
    export_metrics_json(all_metrics)
    export_metrics_csv(all_metrics)
