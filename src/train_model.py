
from pathlib import Path
import json
import tensorflow as tf
import tensorflow_datasets as tfds

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "tfds"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 128
EPOCHS = 10
NUM_CLASSES = 47


def prepare_image(image, label):
    # EMNIST images need to be transposed
    image = tf.transpose(image, perm=[1, 0, 2])
    image = tf.cast(image, tf.float32) / 255.0
    label = tf.cast(label, tf.int64)
    return image, label


def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),

        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    print("=" * 55)
    print("TRAINING HANDWRITTEN CHARACTER RECOGNITION MODEL")
    print("=" * 55)

    builder = tfds.builder(
        "emnist/balanced",
        data_dir=str(DATA_DIR)
    )

    info = builder.info
    class_names = info.features["label"].names

    with open(REPORT_DIR / "class_names.json", "w") as file:
        json.dump(class_names, file, indent=4)

    print("Classes:", len(class_names))
    print("Training images:", info.splits["train"].num_examples)
    print("Testing images:", info.splits["test"].num_examples)

    train_ds = builder.as_dataset(
        split="train[:90%]",
        as_supervised=True
    )

    val_ds = builder.as_dataset(
        split="train[90%:]",
        as_supervised=True
    )

    test_ds = builder.as_dataset(
        split="test",
        as_supervised=True
    )

    train_ds = (
        train_ds
        .map(prepare_image, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(10000)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        val_ds
        .map(prepare_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_ds = (
        test_ds
        .map(prepare_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model()
    model.summary()

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    )

    print("\nStarting model training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stopping]
    )

    print("\nEvaluating model on test dataset...")

    test_loss, test_accuracy = model.evaluate(test_ds)

    model_path = MODEL_DIR / "emnist_cnn.keras"
    model.save(model_path)

    results = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "epochs_completed": len(history.history["loss"]),
        "classes": NUM_CLASSES
    }

    with open(REPORT_DIR / "training_results.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nTraining completed!")
    print("Test accuracy:", round(test_accuracy * 100, 2), "%")
    print("Model saved to:", model_path)


if __name__ == "__main__":
    main()
