import json
import os
import random
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split


IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS_HEAD = 8
EPOCHS_FINE_TUNE = 6

TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

K_FOLDS = 3  # Increase to 5 for more robust CV.
RANDOM_TRIALS = 5  # Increase for stronger hyperparameter search.
SEED = 42

OUTPUT_MODEL_PATH = "stroke_model.h5"
OUTPUT_CLASS_INDICES_PATH = "class_indices.json"
OUTPUT_MODEL_META_PATH = "model_meta.json"
OUTPUT_REPORT_JSON_PATH = "training_report.json"
OUTPUT_CONF_MATRIX_PNG_PATH = "confusion_matrix.png"


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def list_image_files(base_dir: str) -> tuple[list[str], list[str]]:
    class_names = sorted(
        [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    )
    if not class_names:
        raise FileNotFoundError(f"No class folders found under {base_dir}.")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    file_paths = []
    labels = []
    for cls in class_names:
        cls_dir = os.path.join(base_dir, cls)
        for name in os.listdir(cls_dir):
            ext = os.path.splitext(name)[1].lower()
            if ext in exts:
                file_paths.append(os.path.join(cls_dir, name))
                labels.append(cls)
    return file_paths, labels


@dataclass(frozen=True)
class HyperParams:
    dense_units: int
    dropout_rate: float
    learning_rate: float
    label_smoothing: float
    fine_tune_at: float


def pick_random_hparams(rng: random.Random) -> HyperParams:
    dense_units = rng.choice([128, 192, 256, 384])
    dropout_rate = rng.choice([0.25, 0.35, 0.45, 0.55])
    learning_rate = rng.choice([1e-4, 2e-4, 3e-4])
    label_smoothing = rng.choice([0.0, 0.05, 0.1])
    fine_tune_at = rng.choice([0.7, 0.8, 0.9])
    return HyperParams(
        dense_units=dense_units,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
        label_smoothing=label_smoothing,
        fine_tune_at=fine_tune_at,
    )


def get_mobilenet_preprocess():
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    return preprocess_input


def build_model(num_classes: int, hp: HyperParams) -> tuple[tf.keras.Model, tf.keras.Model]:
    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(
        hp.dense_units,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
    )(x)
    x = tf.keras.layers.Dropout(hp.dropout_rate)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=hp.label_smoothing)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=hp.learning_rate),
        loss=loss,
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    return model, base_model


def build_datasets(
    file_paths: list[str],
    labels_int: np.ndarray,
    num_classes: int,
    batch_size: int,
    augment: bool,
    balanced_oversampling: bool,
    shuffle: bool = True,
):
    preprocess_input = get_mobilenet_preprocess()

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="ct_augmentation",
    )

    def _decode_image(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_image(img_bytes, channels=3, expand_animations=False)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = tf.cast(img, tf.float32)
        if augment:
            img = augmentation(img, training=True)
        img = preprocess_input(img)
        y = tf.one_hot(label, depth=num_classes)
        return img, y

    file_paths_tf = tf.constant(file_paths)
    labels_tf = tf.constant(labels_int, dtype=tf.int32)

    base_ds = tf.data.Dataset.from_tensor_slices((file_paths_tf, labels_tf))
    if shuffle:
        base_ds = base_ds.shuffle(
            min(len(file_paths), 2048),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    if not balanced_oversampling:
        ds = base_ds.map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), len(file_paths)

    class_counts = []
    class_datasets = []
    for c in range(num_classes):
        c_mask = labels_int == c
        c_paths = np.array(file_paths, dtype=object)[c_mask]
        class_counts.append(len(c_paths))
        if len(c_paths) == 0:
            continue
        c_labels = np.full(len(c_paths), c, dtype=np.int32)
        c_ds = tf.data.Dataset.from_tensor_slices((tf.constant(c_paths), tf.constant(c_labels)))
        c_ds = c_ds.shuffle(min(len(c_paths), 2048), seed=SEED, reshuffle_each_iteration=True)
        c_ds = c_ds.repeat()
        c_ds = c_ds.map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE)
        class_datasets.append(c_ds)

    # If any class is missing in this split, skip oversampling to avoid empty datasets.
    if any(count == 0 for count in class_counts):
        ds = base_ds.map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), len(file_paths)

    total_to_take = int(max(class_counts) * num_classes)
    ds = tf.data.Dataset.sample_from_datasets(
        class_datasets,
        weights=[1.0 / num_classes] * num_classes,
        stop_on_empty=False,
    ).take(total_to_take)
    if shuffle:
        ds = ds.shuffle(
            min(total_to_take, 2048),
            seed=SEED,
            reshuffle_each_iteration=True,
        )
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, total_to_take


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    from sklearn.metrics import f1_score, precision_score, recall_score

    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(report_dict["accuracy"]),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def train_one_fold(
    hp: HyperParams,
    fold_train_paths: list[str],
    fold_train_labels_int: np.ndarray,
    fold_val_paths: list[str],
    fold_val_labels_int: np.ndarray,
    num_classes: int,
    class_names: list[str],
):
    model, base_model = build_model(num_classes=num_classes, hp=hp)

    train_ds, train_samples = build_datasets(
        fold_train_paths,
        fold_train_labels_int,
        num_classes,
        batch_size=BATCH_SIZE,
        augment=True,
        balanced_oversampling=True,
        shuffle=True,
    )
    val_ds, _ = build_datasets(
        fold_val_paths,
        fold_val_labels_int,
        num_classes,
        batch_size=BATCH_SIZE,
        augment=False,
        balanced_oversampling=False,
        shuffle=False,
    )
    steps_per_epoch = max(1, train_samples // BATCH_SIZE)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4, patience=2),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    # Fine-tune: unfreeze a tail portion.
    num_layers = len(base_model.layers)
    unfreeze_start = int(num_layers * hp.fine_tune_at)
    for i, layer in enumerate(base_model.layers):
        layer.trainable = i >= unfreeze_start
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=hp.learning_rate * 0.2),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=hp.label_smoothing),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE_TUNE,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    pred_probs = model.predict(val_ds, verbose=0)
    y_pred = np.argmax(pred_probs, axis=1)
    metrics = evaluate_predictions(fold_val_labels_int, y_pred, class_names)
    return metrics


def estimate_temperature(probs: np.ndarray, y_true_int: np.ndarray, temps: list[float]) -> float:
    """
    Temperature scaling for calibrated confidence.

    We treat model outputs as probabilities, convert them to pseudo-logits via log(p),
    then optimize scalar temperature to minimize negative log-likelihood on val data.
    """
    probs = np.clip(probs, 1e-7, 1.0)
    y_true_int = y_true_int.astype(int)

    logits = np.log(probs)  # (N, C)
    nll_best = None
    t_best = 1.0

    for t in temps:
        scaled_logits = logits / float(t)
        scaled_logits = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
        exp_scaled = np.exp(scaled_logits)
        probs_scaled = exp_scaled / np.sum(exp_scaled, axis=1, keepdims=True)

        correct = probs_scaled[np.arange(len(y_true_int)), y_true_int]
        nll = -np.mean(np.log(np.clip(correct, 1e-7, 1.0)))
        if nll_best is None or nll < nll_best:
            nll_best = nll
            t_best = t

    return float(t_best)


def main():
    set_seeds(SEED)

    train_paths, train_labels = list_image_files(TRAIN_DIR)
    test_paths, test_labels = list_image_files(TEST_DIR)

    class_names = sorted(list({*train_labels, *test_labels}))
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    num_classes = len(class_names)

    train_labels_int = np.array([class_to_idx[x] for x in train_labels], dtype=np.int32)
    test_labels_int = np.array([class_to_idx[x] for x in test_labels], dtype=np.int32)

    rng = random.Random(SEED)
    trials = [pick_random_hparams(rng) for _ in range(RANDOM_TRIALS)]

    cv_results = []
    best_hp = None
    best_score = -1.0

    train_paths_np = np.array(train_paths, dtype=object)
    train_labels_int_np = np.array(train_labels_int, dtype=np.int32)

    for trial_idx, hp in enumerate(trials, start=1):
        print(f"\n================ Trial {trial_idx}/{len(trials)} ================")
        print(hp)

        skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
        fold_macro_f1 = []

        for fold, (tr_idx, va_idx) in enumerate(skf.split(train_paths_np, train_labels_int_np), start=1):
            print(f"\n--- Fold {fold}/{K_FOLDS} ---")
            fold_train_paths = train_paths_np[tr_idx].tolist()
            fold_train_labels_int = train_labels_int_np[tr_idx]
            fold_val_paths = train_paths_np[va_idx].tolist()
            fold_val_labels_int = train_labels_int_np[va_idx]

            metrics = train_one_fold(
                hp=hp,
                fold_train_paths=fold_train_paths,
                fold_train_labels_int=fold_train_labels_int,
                fold_val_paths=fold_val_paths,
                fold_val_labels_int=fold_val_labels_int,
                num_classes=num_classes,
                class_names=class_names,
            )
            print("Fold metrics:", metrics)
            fold_macro_f1.append(metrics["macro_f1"])

        mean_macro_f1 = float(np.mean(fold_macro_f1))
        cv_results.append(
            {
                "hyperparams": hp.__dict__,
                "fold_macro_f1": fold_macro_f1,
                "mean_macro_f1": mean_macro_f1,
            }
        )
        print(f"Trial mean macro F1: {mean_macro_f1:.4f}")

        if mean_macro_f1 > best_score:
            best_score = mean_macro_f1
            best_hp = hp

    print("\n================ Best hyperparameters ================")
    print(best_hp)

    tr_paths, va_paths, tr_labels, va_labels = train_test_split(
        train_paths_np,
        train_labels_int_np,
        test_size=0.1,
        stratify=train_labels_int_np,
        random_state=SEED,
    )

    model, base_model = build_model(num_classes=num_classes, hp=best_hp)

    train_ds, train_samples = build_datasets(
        tr_paths.tolist(),
        tr_labels,
        num_classes,
        batch_size=BATCH_SIZE,
        augment=True,
        balanced_oversampling=True,
        shuffle=True,
    )
    val_ds, _ = build_datasets(
        va_paths.tolist(),
        va_labels,
        num_classes,
        batch_size=BATCH_SIZE,
        augment=False,
        balanced_oversampling=False,
        shuffle=False,
    )
    steps_per_epoch = max(1, train_samples // BATCH_SIZE)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.4, patience=2),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    num_layers = len(base_model.layers)
    unfreeze_start = int(num_layers * best_hp.fine_tune_at)
    for i, layer in enumerate(base_model.layers):
        layer.trainable = i >= unfreeze_start
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=best_hp.learning_rate * 0.2),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=best_hp.label_smoothing),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE_TUNE,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=1,
    )

    # Calibrate probabilities (confidence) using the validation split.
    try:
        val_probs = model.predict(val_ds, verbose=0)
        temps = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
        temperature = estimate_temperature(val_probs, va_labels, temps)
    except Exception as e:
        print("Temperature scaling failed; falling back to T=1.0:", e)
        temperature = 1.0

    idx_to_class = {str(i): c for c, i in class_to_idx.items()}
    with open(OUTPUT_CLASS_INDICES_PATH, "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, indent=2)

    # This meta file allows `app.py` to match the exact preprocessing used during training.
    with open(OUTPUT_MODEL_META_PATH, "w", encoding="utf-8") as f:
        json.dump({"preprocess_mode": "mobilenet_v2", "temperature": temperature}, f, indent=2)

    model.save(OUTPUT_MODEL_PATH)
    print(f"Saved model to {OUTPUT_MODEL_PATH}")

    test_ds, _ = build_datasets(
        test_paths,
        test_labels_int,
        num_classes,
        batch_size=BATCH_SIZE,
        augment=False,
        balanced_oversampling=False,
        shuffle=False,
    )
    pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(pred_probs, axis=1)

    report_dict = classification_report(
        test_labels_int,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    conf_mat = confusion_matrix(test_labels_int, y_pred)

    # Plot confusion matrix
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(conf_mat, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(num_classes),
            yticks=np.arange(num_classes),
            xticklabels=class_names,
            yticklabels=class_names,
            ylabel="True label",
            xlabel="Predicted label",
            title="Confusion Matrix",
        )

        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        thresh = conf_mat.max() / 2.0 if conf_mat.max() else 0
        for i in range(conf_mat.shape[0]):
            for j in range(conf_mat.shape[1]):
                ax.text(
                    j,
                    i,
                    format(conf_mat[i, j], "d"),
                    ha="center",
                    va="center",
                    color="white" if conf_mat[i, j] > thresh else "black",
                )
        fig.tight_layout()
        plt.savefig(OUTPUT_CONF_MATRIX_PNG_PATH)
        plt.close(fig)
    except Exception as e:
        print("Could not write confusion matrix plot:", e)

    full_report = {
        "class_names": class_names,
        "best_hyperparams": best_hp.__dict__,
        "cv_results": cv_results,
        "test_classification_report": report_dict,
        "test_confusion_matrix": conf_mat.tolist(),
    }
    with open(OUTPUT_REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print("\n================ Test metrics ================")
    print("Test accuracy:", report_dict.get("accuracy"))
    if "macro avg" in report_dict:
        print(
            "Macro precision/recall/F1:",
            report_dict["macro avg"]["precision"],
            report_dict["macro avg"]["recall"],
            report_dict["macro avg"]["f1-score"],
        )


if __name__ == "__main__":
    main()

