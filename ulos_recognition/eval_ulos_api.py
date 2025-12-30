# ulos_recognition/eval_ulos_api.py

import os
from typing import List

from datasets import load_dataset
from huggingface_hub import InferenceClient
import evaluate
import numpy as np


MODEL_ID = "lamhots/ulos-vit-classifier"  # same as above
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")  # set your token


def main():
    # 1. Load test split (same folder structure)
    dataset = load_dataset("imagefolder", data_dir="data/ulos")
    test_ds = dataset["test"]

    label_names = test_ds.features["label"].names
    labelname_to_idx = {name: i for i, name in enumerate(label_names)}

    print("Label mapping:", labelname_to_idx)

    client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)

    def predict_label_idx(pil_image) -> int:
        """
        Uses HF Inference API for image classification.
        Returns integer label index consistent with dataset labels.
        """
        outputs = client.image_classification(pil_image)
        # outputs: [{'label': 'ulos_ragidup', 'score': 0.94}, ...]
        top = outputs[0]
        label_name = top["label"]
        return labelname_to_idx[label_name]

    y_true: List[int] = []
    y_pred: List[int] = []

    print("Running Ulos evaluation via HF Inference API...")

    # Limit to subset if large
    subset = test_ds.select(range(min(200, len(test_ds))))

    for i, example in enumerate(subset):
        img = example["image"]
        label_idx = example["label"]

        pred_idx = predict_label_idx(img)

        y_true.append(label_idx)
        y_pred.append(pred_idx)

        if (i + 1) % 20 == 0:
            print(f"...processed {i+1} images")

    # 2. HuggingFace Evaluate metrics
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    acc = accuracy_metric.compute(predictions=y_pred, references=y_true)
    f1 = f1_metric.compute(
        predictions=y_pred,
        references=y_true,
        average="weighted",
    )

    print("\n=== Ulos Recognition Evaluation (HF API) ===")
    print(f"Model   : {MODEL_ID}")
    print(f"Accuracy: {acc['accuracy']:.4f}")
    print(f"F1 (wgt): {f1['f1']:.4f}")


if __name__ == "__main__":
    main()
