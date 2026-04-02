import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import efficientnet

# EfficientNetB4 native input resolution (as used during training)
IMG_SIZE = 380

def preprocess_image(pil_image):
    """
    Preprocess a PIL Image for EfficientNetB4 inference.

    Pipeline:
      1. Convert PIL Image → float32 numpy array
      2. Resize to 380×380 using tf.image.resize (bilinear, matches training)
      3. Apply efficientnet.preprocess_input()  (rescales to [-1, 1])
      4. Add batch dimension → shape (1, 380, 380, 3)

    Args:
        pil_image (PIL.Image): RGB image opened from upload.

    Returns:
        np.ndarray: shape (1, 380, 380, 3), dtype float32, ready for model.predict()
    """
    # 1. PIL Image → numpy array (HxWx3, uint8)
    img_array = np.array(pil_image, dtype=np.float32)  # float32 before resize

    # 2. Resize to 380×380 using TF bilinear (same method used during training)
    img_resized = tf.image.resize(
        img_array,
        [IMG_SIZE, IMG_SIZE],
        method='bilinear'
    ).numpy()  # back to numpy for preprocess_input

    # 3. Apply EfficientNet standard preprocessing (matches training Lambda layer)
    img_preprocessed = efficientnet.preprocess_input(img_resized)

    # 4. Add batch dimension
    img_batch = np.expand_dims(img_preprocessed, axis=0)  # (1, 380, 380, 3)

    return img_batch
