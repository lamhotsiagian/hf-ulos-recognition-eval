# ulos_recognition/train_ulos_vit.py

import os
from dataclasses import dataclass
from typing import Dict

from datasets import load_dataset
from transformers import (
    AutoImageProcessor,
    ViTForImageClassification,
    TrainingArguments,
    Trainer,
)
import evaluate
import numpy as np


HF_REPO_ID = "lamhots/ulos-vit-classifier"  # <-- change this


@dataclass
class Config:
    data_dir: str = "data/ulos"      # root dir with /train and /test
    model_name: str = "google/vit-base-patch16-224-in21k"
    output_dir: str = "./ulos-vit-output"
    num_epochs: int = 5
    train_batch_size: int = 8
    eval_batch_size: int = 8
    lr: float = 5e-5
    seed: int = 42


def main():
    cfg = Config()

    # 1. Load dataset from image folders
    dataset = load_dataset(
        "imagefolder",
        data_dir=cfg.data_dir,
    )  # expects train/ and test/ inside

    train_ds = dataset["train"].shuffle(seed=cfg.seed)
    test_ds = dataset["test"].shuffle(seed=cfg.seed)

    # 2. Prepare labels
    labels = train_ds.features["label"].names
    num_labels = len(labels)
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}

    print("Classes:", labels)

    # 3. Load processor + model
    image_processor = AutoImageProcessor.from_pretrained(cfg.model_name)
    model = ViTForImageClassification.from_pretrained(
        cfg.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # 4. Preprocessing
    def transform(batch):
        images = [img.convert("RGB") for img in batch["image"]]
        inputs = image_processor(images=images, return_tensors="pt")
        return inputs

    train_ds = train_ds.with_transform(transform)
    test_ds = test_ds.with_transform(transform)

    # 5. Metrics with HuggingFace Evaluate
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(p) -> Dict[str, float]:
        logits, labels_np = p
        preds = np.argmax(logits, axis=-1)

        acc = accuracy_metric.compute(predictions=preds, references=labels_np)
        f1 = f1_metric.compute(
            predictions=preds,
            references=labels_np,
            average="weighted",
        )
        return {
            "accuracy": acc["accuracy"],
            "f1_weighted": f1["f1"],
        }

    # 6. Training args
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        num_train_epochs=cfg.num_epochs,
        weight_decay=0.01,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        push_to_hub=True,   # enable push at the end
        hub_model_id=HF_REPO_ID,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Final eval
    eval_res = trainer.evaluate()
    print("\n=== Final Ulos Evaluation (Local) ===")
    print(eval_res)

    # Push model + processor to HF Hub
    trainer.push_to_hub()
    image_processor.push_to_hub(HF_REPO_ID)


if __name__ == "__main__":
    main()
