
import numpy as np
from PIL import Image
from .config import IMAGE_SIZE


def resize_area(image):
    """Resize a 28x28 image to 14x14 using 2x2 area averaging."""

    image = np.asarray(image, dtype=np.uint8)

    if image.shape == (28, 28):
        blocks = image.reshape(14, 2, 14, 2)
        resized = np.rint(blocks.mean(axis=(1, 3)))
        return resized.astype(np.uint8)

    pil_image = Image.fromarray(image)
    pil_image = pil_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BOX
    )

    return np.asarray(pil_image, dtype=np.uint8)


def preprocess_images(pixel_rows):
    """Preprocess Fashion MNIST pixel rows."""

    images = np.asarray(
        pixel_rows, dtype=np.uint8
    ).reshape(-1, 28, 28)

    resized = np.array([
        resize_area(image) for image in images
    ])

    features = resized.astype(np.float32) / 255.0

    return features.reshape(len(features), -1)


def preprocess_uploaded_image(image_path):
    """Preprocess an uploaded clothing image."""

    image = Image.open(image_path).convert("L")
    image = np.asarray(image, dtype=np.uint8)

    if image.mean() > 127:
        image = 255 - image

    mask = image > 20

    if mask.any():
        rows, cols = np.where(mask)

        image = image[
            rows.min():rows.max() + 1,
            cols.min():cols.max() + 1
        ]

    height, width = image.shape
    side = max(height, width)

    square = np.zeros(
        (side, side), dtype=np.uint8
    )

    y_offset = (side - height) // 2
    x_offset = (side - width) // 2

    square[
        y_offset:y_offset + height,
        x_offset:x_offset + width
    ] = image

    resized = resize_area(square)

    features = resized.astype(np.float32) / 255.0

    return features.reshape(1, -1)
