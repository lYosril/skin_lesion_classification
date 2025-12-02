# train_val_split.py

import pandas as pd
import os
from sklearn.model_selection import train_test_split

RAW_DATA_DIR = "data/raw"  # Folder where HAM10000 is stored

# Map lesion type to integer label
LABEL_MAP = {
    "akiec": 0,
    "bcc":   1,
    "bkl":   2,
    "df":    3,
    "mel":   4,
    "nv":    5,
    "vasc":  6,
}

def build_image_path(image_id):
    """
    Returns the correct full path for an image.
    The HAM10000 dataset splits images into:
        HAM10000_images_part_1/
        HAM10000_images_part_2/
    We check which folder the image exists in.
    """
    part1 = os.path.join(RAW_DATA_DIR, "HAM10000_images_part_1", image_id + ".jpg")
    part2 = os.path.join(RAW_DATA_DIR, "HAM10000_images_part_2", image_id + ".jpg")

    if os.path.exists(part1):
        return part1
    elif os.path.exists(part2):
        return part2
    else:
        raise FileNotFoundError(f"Image not found: {image_id}")


def main():
    metadata_path = os.path.join(RAW_DATA_DIR, "HAM10000_metadata.csv")

    print("Loading metadata...")
    df = pd.read_csv(metadata_path)

    print("Building image paths...")
    df["image_path"] = df["image_id"].apply(build_image_path)

    print("Encoding labels...")
    df["label"] = df["dx"].map(LABEL_MAP)

    # Keep only what we need
    df_final = df[["image_path", "label"]]

    print("Splitting into train/val sets...")
    train_df, val_df = train_test_split(
        df_final,
        test_size=0.20,
        random_state=42,
        stratify=df_final["label"]
    )

    os.makedirs("data", exist_ok=True)

    print("Saving train.csv and val.csv...")
    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/val.csv", index=False)

    print("\n🎉 Done!")
    print("→ data/train.csv")
    print("→ data/val.csv")


if __name__ == "__main__":
    main()