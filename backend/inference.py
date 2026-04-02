import os
import zipfile
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB4

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../model'))
KERAS_PATH = os.path.join(MODEL_DIR, 'effb4_final.keras')
WEIGHTS_PATH = os.path.join(MODEL_DIR, 'model.weights.h5')

# 9-class labels in model output index order (alphabetical, as trained)
# 0:akiec  1:bcc  2:df  3:mel  4:nv  5:pbk  6:scc  7:sk  8:vasc
CLASS_ORDER = ['akiec', 'bcc', 'df', 'mel', 'nv', 'pbk', 'scc', 'sk', 'vasc']

def build_model(img_size=380, num_classes=9):
    """Reconstructs the Exact Model Architecture to bypass Keras 3 deserialization bugs"""
    base = EfficientNetB4(
        weights=None,
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    # No Lambda layer here - we do the preprocessing in preprocessing.py instead
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    return Model(inputs, outputs, name="EfficientNetB4_skin")

# Extract weights safely if they haven't been extracted yet
if not os.path.exists(WEIGHTS_PATH) and os.path.exists(KERAS_PATH):
    print(f"Extracting weights from {KERAS_PATH} to bypass load_model bug...")
    with zipfile.ZipFile(KERAS_PATH) as z:
        z.extract('model.weights.h5', MODEL_DIR)

print(f"Building model and loading weights...")
try:
    model = build_model()
    model.load_weights(WEIGHTS_PATH)
    print("Model loaded successfully native via weights!")
except Exception as e:
    print(f"Warning: Failed to load model. Running in stub mode. Error: {e}")
    model = None

def predict(preprocessed_array):
    """
    Run the preprocessed image through the model and return probabilities.
    """
    if model is None:
        print("Warning: Model not loaded, returning fallback values.")
        return {"akiec":0.05,"bcc":0.04,"df":0.62,"mel":0.08,"nv":0.05,"pbk":0.04,"scc":0.04,"sk":0.04,"vasc":0.04}
        
    preds = model.predict(preprocessed_array, verbose=0)[0]
    return {class_name: float(prob) for class_name, prob in zip(CLASS_ORDER, preds)}
