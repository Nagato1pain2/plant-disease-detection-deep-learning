from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import callbacks, layers, metrics, models, regularizers


DEFAULT_IMAGE_SIZE = (224, 224)
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


def set_reproducibility(seed: int = DEFAULT_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_data_augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.12),
            layers.RandomTranslation(0.08, 0.08),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )


def prepare_dataset(dataset: tf.data.Dataset, training: bool, cache: bool = False) -> tf.data.Dataset:
    if training:
        dataset = dataset.shuffle(1024, seed=DEFAULT_SEED, reshuffle_each_iteration=True)
    if cache:
        dataset = dataset.cache()
    return dataset.prefetch(AUTOTUNE)


def load_datasets(
    train_dir: str | Path,
    valid_dir: Optional[str | Path] = None,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_split: float = 0.2,
    seed: int = DEFAULT_SEED,
    cache: bool = False,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    train_dir = Path(train_dir)
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    if valid_dir is not None and Path(valid_dir).exists():
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="categorical",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
        )
        valid_ds = tf.keras.utils.image_dataset_from_directory(
            valid_dir,
            labels="inferred",
            label_mode="categorical",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False,
        )
        class_names = train_ds.class_names
        if class_names != valid_ds.class_names:
            raise ValueError("Train and validation folders have different class names/order.")
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="categorical",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
            validation_split=validation_split,
            subset="training",
        )
        valid_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="categorical",
            image_size=image_size,
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
            validation_split=validation_split,
            subset="validation",
        )
        class_names = train_ds.class_names

    return (
        prepare_dataset(train_ds, training=True, cache=cache),
        prepare_dataset(valid_ds, training=False, cache=cache),
        class_names,
    )


def load_labeled_dataset(
    data_dir: str | Path,
    class_names: Sequence[str],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    cache: bool = False,
) -> tf.data.Dataset:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=list(class_names),
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )
    return prepare_dataset(dataset, training=False, cache=cache)


def build_model(
    num_classes: int,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    dropout_rate: float = 0.35,
    l2_strength: float = 1e-4,
) -> tf.keras.Model:
    inputs = layers.Input(shape=(image_size[0], image_size[1], 3), name="input_image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    x = build_data_augmentation()(x)

    for filters, block_dropout in [(32, 0.10), (64, 0.15), (128, 0.20), (256, 0.25)]:
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizers.l2(l2_strength),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizers.l2(l2_strength),
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(pool_size=2)(x)
        x = layers.Dropout(block_dropout)(x)

    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_strength),
        name="classifier_dense",
    )(x)
    x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="plant_disease_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            metrics.Precision(name="precision"),
            metrics.Recall(name="recall"),
        ],
    )
    return model


def get_training_callbacks(
    checkpoint_path: str | Path,
    patience: int = 8,
) -> List[callbacks.Callback]:
    checkpoint_path = str(checkpoint_path)
    return [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def train_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    valid_ds: tf.data.Dataset,
    checkpoint_path: str | Path,
    epochs: int = 50,
    patience: int = 8,
) -> tf.keras.callbacks.History:
    return model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=epochs,
        callbacks=get_training_callbacks(checkpoint_path=checkpoint_path, patience=patience),
        verbose=1,
    )


def collect_predictions(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true_batches = []
    y_prob_batches = []
    for images, labels in dataset:
        y_true_batches.append(np.argmax(labels.numpy(), axis=1))
        y_prob_batches.append(model.predict(images, verbose=0))
    y_true = np.concatenate(y_true_batches)
    y_probs = np.concatenate(y_prob_batches)
    y_pred = np.argmax(y_probs, axis=1)
    return y_true, y_pred, y_probs


def evaluate_dataset(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    class_names: Sequence[str],
    output_dir: str | Path,
    split_name: str = "validation",
) -> Dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_values = model.evaluate(dataset, verbose=0)
    metric_names = model.metrics_names
    metrics_dict = {name: float(value) for name, value in zip(metric_names, eval_values)}

    y_true, y_pred, _ = collect_predictions(model, dataset)
    report = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(max(12, len(class_names) * 0.35), max(10, len(class_names) * 0.35)))
    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        annot=False,
        fmt="d",
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {split_name}")
    plt.tight_layout()
    plt.savefig(output_dir / f"{split_name}_confusion_matrix.png", dpi=200)
    plt.close()

    (output_dir / f"{split_name}_classification_report.txt").write_text(report_text, encoding="utf-8")

    return {
        "metrics": metrics_dict,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def plot_training_history(history: tf.keras.callbacks.History, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Validation Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def save_class_names(class_names: Sequence[str], output_path: str | Path) -> None:
    Path(output_path).write_text(
        json.dumps(list(class_names), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_class_names(path: str | Path) -> List[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def preprocess_image_for_prediction(
    image_path: str | Path,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image = image.resize(image_size, Image.Resampling.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32)

    return np.expand_dims(image_array, axis=0)


def predict_image(
    model: tf.keras.Model,
    image_path: str | Path,
    class_names: Sequence[str],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    top_k: int = 3,
) -> Dict[str, object]:
    image_batch = preprocess_image_for_prediction(image_path=image_path, image_size=image_size)
    probabilities = model.predict(image_batch, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][:top_k]

    predictions = [
        {
            "class_name": class_names[index],
            "confidence": float(probabilities[index]),
        }
        for index in top_indices
    ]

    return {
        "predicted_class": predictions[0]["class_name"],
        "confidence": predictions[0]["confidence"],
        "top_k_predictions": predictions,
    }


def predict_directory(
    model: tf.keras.Model,
    image_dir: str | Path,
    class_names: Sequence[str],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    top_k: int = 3,
    allowed_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp"),
) -> List[Dict[str, object]]:
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    image_paths = sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed_extensions
    )

    return [
        {
            "image_path": str(path),
            **predict_image(
                model=model,
                image_path=path,
                class_names=class_names,
                image_size=image_size,
                top_k=top_k,
            ),
        }
        for path in image_paths
    ]


def run_training_pipeline(
    train_dir: str | Path,
    valid_dir: Optional[str | Path] = None,
    output_dir: str | Path = "artifacts",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    epochs: int = 50,
    patience: int = 8,
    seed: int = DEFAULT_SEED,
    test_dir: Optional[str | Path] = None,
    unlabeled_test_dir: Optional[str | Path] = None,
    cache_datasets: bool = False,
) -> Tuple[tf.keras.Model, List[str], Dict[str, object]]:
    set_reproducibility(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, valid_ds, class_names = load_datasets(
        train_dir=train_dir,
        valid_dir=valid_dir,
        image_size=image_size,
        batch_size=batch_size,
        seed=seed,
        cache=cache_datasets,
    )

    model = build_model(num_classes=len(class_names), image_size=image_size)
    history = train_model(
        model=model,
        train_ds=train_ds,
        valid_ds=valid_ds,
        checkpoint_path=output_dir / "best_model.keras",
        epochs=epochs,
        patience=patience,
    )

    model = tf.keras.models.load_model(output_dir / "best_model.keras")
    plot_training_history(history, output_dir / "training_history.png")
    save_class_names(class_names, output_dir / "class_names.json")

    evaluation = {
        "train": evaluate_dataset(model, train_ds, class_names, output_dir, split_name="train"),
        "validation": evaluate_dataset(model, valid_ds, class_names, output_dir, split_name="validation"),
    }

    if test_dir is not None:
        test_ds = load_labeled_dataset(
            data_dir=test_dir,
            class_names=class_names,
            image_size=image_size,
            batch_size=batch_size,
            cache=cache_datasets,
        )
        evaluation["test"] = evaluate_dataset(model, test_ds, class_names, output_dir, split_name="test")

    if unlabeled_test_dir is not None:
        sample_predictions = predict_directory(
            model=model,
            image_dir=unlabeled_test_dir,
            class_names=class_names,
            image_size=image_size,
            top_k=3,
        )
        (output_dir / "unlabeled_test_predictions.json").write_text(
            json.dumps(sample_predictions, indent=2),
            encoding="utf-8",
        )

    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(evaluation, indent=2),
        encoding="utf-8",
    )

    return model, class_names, evaluation
