
from pathlib import Path
import tensorflow_datasets as tfds

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "tfds"


def download_emnist():
    print("=" * 55)
    print("HANDWRITTEN CHARACTER RECOGNITION")
    print("Downloading EMNIST Balanced Dataset")
    print("=" * 55)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare and download the dataset
    builder = tfds.builder(
        "emnist/balanced",
        data_dir=str(DATA_DIR)
    )

    builder.download_and_prepare()

    # Dataset information
    info = builder.info

    print("\nDataset downloaded successfully!")
    print("Dataset:", info.name)
    print("Training images:", info.splits["train"].num_examples)
    print("Testing images:", info.splits["test"].num_examples)
    print("Number of classes:", info.features["label"].num_classes)

    print("\nDataset location:", DATA_DIR)

    # Display one sample
    train_dataset = builder.as_dataset(
        split="train",
        as_supervised=True
    )

    image, label = next(iter(train_dataset.take(1)))

    print("\nSample image shape:", image.shape)
    print("Sample label:", label.numpy())

    print("\nDataset preparation completed!")


if __name__ == "__main__":
    download_emnist()
