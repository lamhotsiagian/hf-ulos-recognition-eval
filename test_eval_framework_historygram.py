"""
Tests and benchmarks for:
- Evaluation frameworks:
    * Hugging Face Evaluate
    * scikit-learn
    * TorchMetrics
- Models:
    * ResNet-50 (CNN) trained on Ulos
    * ViT-Base (Vision Transformer) trained on Ulos

Run all tests + benchmarks:
    pytest -q

Run only benchmarks:
    pytest -q --benchmark-only

To ALSO get per-benchmark histogram PNGs (saved in benchmark_hist/),
just run the same pytest command — this file will save histograms
whenever the benchmark fixture runs (if matplotlib is available).
"""

from pathlib import Path

import numpy as np
import pytest
import torch

import evaluate
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Optional dependency for plotting
try:
    import matplotlib.pyplot as plt

    _HAS_MPL = True
except Exception:  # pragma: no cover - plotting is optional
    _HAS_MPL = False


# -------------------------
# CONFIG
# -------------------------

DATA_DIR = "data/ulos"
RESNET_DIR = "models/ulos-resnet-50"
VIT_DIR = "models/ulos-vit"

DEVICE = "cpu"  # explicitly CPU to match your experiments

# Where to store histogram figures
HIST_DIR = Path("benchmark_hist")


# -------------------------
# HISTOGRAM HELPER
# -------------------------

def _save_benchmark_histogram(name: str, bench_result, bins: int = 20) -> None:
    """
    Save a histogram of raw benchmark timings for a given test.

    Parameters
    ----------
    name : str
        Logical name for the benchmark (used in filename and title).
    bench_result :
        The object returned by the pytest-benchmark fixture.
    bins : int
        Number of histogram bins.

    Notes
    -----
    pytest-benchmark keeps per-round timing data internally. In most
    versions this is exposed via `bench_result.stats["data"]`.
    As a fallback (if raw data is not available), we approximate the
    distribution using the mean and reported number of rounds.

    If matplotlib is not installed, this function is a no-op.
    """
    if not _HAS_MPL:
        return

    stats = getattr(bench_result, "stats", None)
    if stats is None:
        return

    # Try to get raw timing samples (best case)
    if isinstance(stats, dict) and "data" in stats:
        times = np.asarray(stats["data"], dtype=float)
    else:
        # Fallback: approximate using mean + rounds
        # (not ideal for shape, but avoids crashes and still gives
        #  a reproducible visual summary).
        mean = float(stats.get("mean", 0.0)) if isinstance(stats, dict) else 0.0
        rounds = int(stats.get("rounds", 1)) if isinstance(stats, dict) else 1
        times = np.full(shape=(rounds,), fill_value=mean, dtype=float)

    if times.size == 0:
        return

    HIST_DIR.mkdir(exist_ok=True)

    plt.figure()
    plt.hist(times, bins=bins)
    plt.xlabel("Time per round (seconds)")
    plt.ylabel("Frequency")
    plt.title(f"Execution time distribution: {name}")
    plt.tight_layout()
    out_path = HIST_DIR / f"{name}.png"
    plt.savefig(out_path)
    plt.close()


# -------------------------
# EVAL FRAMEWORK HELPERS
# -------------------------

def compute_hf_metrics(preds: np.ndarray, labels: np.ndarray):
    """Compute accuracy + macro-F1 using Hugging Face Evaluate."""
    acc_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    acc = acc_metric.compute(predictions=preds, references=labels)["accuracy"]
    macro_f1 = f1_metric.compute(
        predictions=preds,
        references=labels,
        average="macro",
    )["f1"]
    return acc, macro_f1


def compute_sklearn_metrics(preds: np.ndarray, labels: np.ndarray):
    """Compute accuracy + macro-F1 using scikit-learn."""
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    return acc, macro_f1


def compute_torchmetrics(preds: np.ndarray, labels: np.ndarray, num_classes: int):
    """Compute accuracy + macro-F1 using TorchMetrics."""
    preds_t = torch.tensor(preds)
    labels_t = torch.tensor(labels)

    acc_metric = MulticlassAccuracy(num_classes=num_classes, average="micro")
    f1_metric = MulticlassF1Score(num_classes=num_classes, average="macro")

    acc = acc_metric(preds_t, labels_t).item()
    macro_f1 = f1_metric(preds_t, labels_t).item()
    return acc, macro_f1


# -------------------------
# FIXTURES
# -------------------------

@pytest.fixture(scope="session")
def toy_labels_preds_perfect():
    """
    Tiny perfect dataset for correctness checks.
    preds == labels, so all frameworks should give:
      accuracy = 1.0, macro-F1 = 1.0
    """
    labels = np.array([0, 1, 2, 0, 1, 2])
    preds = np.array([0, 1, 2, 0, 1, 2])
    num_classes = 3
    return preds, labels, num_classes


@pytest.fixture(scope="session")
def synthetic_large_preds_labels():
    """
    Larger synthetic arrays for stress-testing eval speed.

    Increase n_samples if you want heavier benchmarks.
    """
    rng = np.random.default_rng(42)
    n_samples = 10000
    num_classes = 3
    labels = rng.integers(0, num_classes, size=n_samples)
    preds = rng.integers(0, num_classes, size=n_samples)
    return preds, labels, num_classes


@pytest.fixture(scope="session")
def ulos_test_split():
    """
    Load the Ulos test split using Hugging Face datasets (imagefolder).

    Directory structure (3 classes):
        data/ulos/
          ├── train/
          │   ├── ulos_mangiring/
          │   ├── ulos_ragihotang/
          │   └── ulos_ragiidup/
          ├── validation/
          │   ├── ulos_mangiring/
          │   ├── ulos_ragihotang/
          │   └── ulos_ragiidup/
          └── test/
              ├── ulos_mangiring/
              ├── ulos_ragihotang/
              └── ulos_ragiidup/
    """
    ds = load_dataset("imagefolder", data_dir=DATA_DIR)
    return ds["test"]


@pytest.fixture(scope="session")
def resnet_model_and_processor():
    """
    Load trained ResNet-50 model + processor from disk.
    """
    processor = AutoImageProcessor.from_pretrained(RESNET_DIR)
    model = AutoModelForImageClassification.from_pretrained(RESNET_DIR)
    model.to(DEVICE)
    model.eval()
    return model, processor


@pytest.fixture(scope="session")
def vit_model_and_processor():
    """
    Load trained ViT-Base model + processor from disk.
    """
    processor = AutoImageProcessor.from_pretrained(VIT_DIR)
    model = AutoModelForImageClassification.from_pretrained(VIT_DIR)
    model.to(DEVICE)
    model.eval()
    return model, processor


# -------------------------
# MODEL INFERENCE HELPERS
# -------------------------

def run_model_on_ulos_test(model, processor, ulos_test_split):
    """
    Run full inference on the Ulos test split and return:
      preds (np.ndarray[int]), labels (np.ndarray[int])
    """
    preds = []
    labels = []

    for sample in ulos_test_split:
        img = sample["image"].convert("RGB")
        label = sample["label"]

        inputs = processor(img, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            pred = int(torch.argmax(logits, dim=-1))

        preds.append(pred)
        labels.append(label)

    return np.array(preds), np.array(labels)


# -------------------------
# FUNCTIONAL TESTS: EVAL FRAMEWORKS
# -------------------------

def test_hf_metrics_correct_on_perfect_data(toy_labels_preds_perfect):
    preds, labels, _ = toy_labels_preds_perfect
    acc, macro_f1 = compute_hf_metrics(preds, labels)
    assert pytest.approx(acc, rel=1e-6) == 1.0
    assert pytest.approx(macro_f1, rel=1e-6) == 1.0


def test_sklearn_metrics_correct_on_perfect_data(toy_labels_preds_perfect):
    preds, labels, _ = toy_labels_preds_perfect
    acc, macro_f1 = compute_sklearn_metrics(preds, labels)
    assert pytest.approx(acc, rel=1e-6) == 1.0
    assert pytest.approx(macro_f1, rel=1e-6) == 1.0


def test_torchmetrics_correct_on_perfect_data(toy_labels_preds_perfect):
    preds, labels, num_classes = toy_labels_preds_perfect
    acc, macro_f1 = compute_torchmetrics(preds, labels, num_classes)
    assert pytest.approx(acc, rel=1e-6) == 1.0
    assert pytest.approx(macro_f1, rel=1e-6) == 1.0


# -------------------------
# FUNCTIONAL TESTS: MODELS
# -------------------------

def test_resnet_inference_runs_and_has_expected_shape(
    resnet_model_and_processor,
    ulos_test_split,
):
    model, processor = resnet_model_and_processor
    sample = ulos_test_split[0]
    img = sample["image"].convert("RGB")

    inputs = processor(img, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    assert logits.ndim == 2
    assert logits.shape[0] == 1
    num_labels = logits.shape[1]
    assert num_labels == 3  # we expect 3 Ulos classes


def test_vit_inference_runs_and_has_expected_shape(
    vit_model_and_processor,
    ulos_test_split,
):
    model, processor = vit_model_and_processor
    sample = ulos_test_split[0]
    img = sample["image"].convert("RGB")

    inputs = processor(img, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    assert logits.ndim == 2
    assert logits.shape[0] == 1
    num_labels = logits.shape[1]
    assert num_labels == 3  # we expect 3 Ulos classes


def test_vit_performance_not_worse_than_resnet(
    resnet_model_and_processor,
    vit_model_and_processor,
    ulos_test_split,
):
    """
    Soft functional assertion:
    On this dataset, ViT should perform at least as well as ResNet.
    """
    resnet_model, resnet_proc = resnet_model_and_processor
    vit_model, vit_proc = vit_model_and_processor

    resnet_preds, resnet_labels = run_model_on_ulos_test(
        resnet_model, resnet_proc, ulos_test_split
    )
    vit_preds, vit_labels = run_model_on_ulos_test(
        vit_model, vit_proc, ulos_test_split
    )

    assert np.array_equal(resnet_labels, vit_labels)

    resnet_acc = accuracy_score(resnet_labels, resnet_preds)
    vit_acc = accuracy_score(vit_labels, vit_preds)

    assert vit_acc >= resnet_acc


# -------------------------
# BENCHMARKS: EVAL FRAMEWORKS
# -------------------------

def test_benchmark_hf_metrics(synthetic_large_preds_labels, benchmark):
    preds, labels, _ = synthetic_large_preds_labels

    def _run():
        compute_hf_metrics(preds, labels)

    result = benchmark(_run)
    _save_benchmark_histogram("hf_metrics", result)


def test_benchmark_sklearn_metrics(synthetic_large_preds_labels, benchmark):
    preds, labels, _ = synthetic_large_preds_labels

    def _run():
        compute_sklearn_metrics(preds, labels)

    result = benchmark(_run)
    _save_benchmark_histogram("sklearn_metrics", result)


def test_benchmark_torchmetrics(synthetic_large_preds_labels, benchmark):
    preds, labels, num_classes = synthetic_large_preds_labels

    def _run():
        compute_torchmetrics(preds, labels, num_classes)

    result = benchmark(_run)
    _save_benchmark_histogram("torchmetrics_metrics", result)


# -------------------------
# BENCHMARKS: FULL MODEL INFERENCE
# -------------------------

def test_benchmark_resnet_inference(
    resnet_model_and_processor,
    ulos_test_split,
    benchmark,
):
    model, processor = resnet_model_and_processor

    def _run():
        run_model_on_ulos_test(model, processor, ulos_test_split)

    result = benchmark(_run)
    _save_benchmark_histogram("resnet_inference", result)


def test_benchmark_vit_inference(
    vit_model_and_processor,
    ulos_test_split,
    benchmark,
):
    model, processor = vit_model_and_processor

    def _run():
        run_model_on_ulos_test(model, processor, ulos_test_split)

    result = benchmark(_run)
    _save_benchmark_histogram("vit_inference", result)
