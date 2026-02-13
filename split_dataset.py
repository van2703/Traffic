import os
import random
import shutil

image_dir = "images"
label_dir = "labels"
output_dir = "dataset"

train_ratio = 0.8

images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
random.shuffle(images)

train_size = int(len(images) * train_ratio)
train_images = images[:train_size]
val_images = images[train_size:]

for split, split_images in zip(['train', 'val'], [train_images, val_images]):
    os.makedirs(f"{output_dir}/images/{split}", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/{split}", exist_ok=True)

    for img in split_images:
        shutil.copy(f"{image_dir}/{img}", f"{output_dir}/images/{split}/{img}")
        label = img.rsplit('.', 1)[0] + ".txt"
        shutil.copy(f"{label_dir}/{label}", f"{output_dir}/labels/{split}/{label}")

print("Chia dataset xong")