"""
Dataset preparation utilities for training YOLOv8 on the road hazard dataset.

Expects a YOLO-format dataset directory containing paired ``<name>.jpg`` /
``<name>.txt`` (bounding-box annotation) files, e.g. an exported OpenCV
annotation ("obj") folder. Splits the data into train/val sets and writes
out a ``data.yaml`` config for Ultralytics.
"""

import glob
import os
import random


def identify_classes(dataset_path):
    """Scan all ``.txt`` annotation files and return the sorted list of class ids present."""
    class_ids = set()
    for anno_file in glob.glob(os.path.join(dataset_path, "*.txt")):
        with open(anno_file, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    class_ids.add(int(line.split()[0]))
    return sorted(class_ids)


def split_and_prepare_dataset(dataset_path, output_dir="dataset_prepared", train_ratio=0.8, seed=42):
    """
    Split a flat image+label directory into train/val subsets under
    ``output_dir/images/{train,val}`` and ``output_dir/labels/{train,val}``,
    and write ``output_dir/data.yaml`` for Ultralytics training.

    Args:
        dataset_path (str): Directory containing ``*.jpg`` images and matching ``*.txt`` labels.
        output_dir (str): Destination directory for the prepared dataset.
        train_ratio (float): Fraction of images assigned to the training split.
        seed (int): Random seed for reproducible shuffling.

    Returns:
        str: Path to the generated ``data.yaml`` file.
    """
    class_names = identify_classes(dataset_path)
    num_classes = len(class_names)

    image_files = sorted(glob.glob(os.path.join(dataset_path, "*.jpg")))
    random.seed(seed)
    random.shuffle(image_files)

    split_index = int(len(image_files) * train_ratio)
    train_files, val_files = image_files[:split_index], image_files[split_index:]

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(output_dir, sub), exist_ok=True)

    def copy_files(file_list, image_dest, label_dest):
        for img_path in file_list:
            img_name = os.path.basename(img_path)
            label_name = img_name.replace(".jpg", ".txt")
            label_path = os.path.join(dataset_path, label_name)

            if os.path.exists(label_path):
                os.rename(img_path, os.path.join(image_dest, img_name))
                os.rename(label_path, os.path.join(label_dest, label_name))
            else:
                print(f"Warning: skipping {img_name}, missing annotation {label_name}")

    copy_files(train_files, os.path.join(output_dir, "images/train"), os.path.join(output_dir, "labels/train"))
    copy_files(val_files, os.path.join(output_dir, "images/val"), os.path.join(output_dir, "labels/val"))

    data_yaml_path = os.path.join(output_dir, "data.yaml")
    data_yaml_content = f"""# YOLOv8 dataset config
train: {output_dir}/images/train
val: {output_dir}/images/val

nc: {num_classes}  # number of classes
names: {class_names}  # class names
"""
    with open(data_yaml_path, "w") as f:
        f.write(data_yaml_content)

    print(f"Prepared dataset: {len(train_files)} train / {len(val_files)} val images -> {data_yaml_path}")
    return data_yaml_path
