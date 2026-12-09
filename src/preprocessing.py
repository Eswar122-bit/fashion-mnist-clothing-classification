import cv2
import numpy as np
from .config import IMAGE_SIZE

def preprocess_images(pixel_rows):
    """
    Convert flattened 28x28 Fashion-MNIST pixels into normalized,
    flattened IMAGE_SIZE x IMAGE_SIZE images.
    """
    images = np.asarray(pixel_rows, dtype=np.uint8).reshape(-1, 28, 28)

    resized_images = np.empty(
        (len(images), IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8
    )

    for index, image in enumerate(images):
        resized_images[index] = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

    # KNN works with numeric feature vectors; scale pixels to 0..1.
    features = resized_images.astype(np.float32) / 255.0
    return features.reshape(len(features), -1)

def preprocess_uploaded_image(image_path):
    """
    Basic preprocessing for a user-uploaded clothing photo.
    Fashion-MNIST is a centered, grayscale dataset, so results on
    ordinary photos may be less reliable without a plain background.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Fashion-MNIST clothing pixels are generally bright on a dark background.
    # Invert a mostly bright-background photo to approximate that convention.
    if image.mean() > 127:
        image = 255 - image

    # Crop around visible foreground pixels.
    _, mask = cv2.threshold(image, 20, 255, cv2.THRESH_BINARY)
    points = cv2.findNonZero(mask)
    if points is not None:
        x, y, width, height = cv2.boundingRect(points)
        image = image[y:y + height, x:x + width]

    height, width = image.shape
    side = max(height, width)
    square = np.zeros((side, side), dtype=np.uint8)
    y_offset = (side - height) // 2
    x_offset = (side - width) // 2
    square[y_offset:y_offset + height, x_offset:x_offset + width] = image

    resized = cv2.resize(
        square, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA
    )
    return (resized.astype(np.float32) / 255.0).reshape(1, -1)
