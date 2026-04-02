import io
import base64
import numpy as np
import tensorflow as tf
from PIL import Image

def get_gradcam_heatmap(model, img_array, class_index):
    """
    Generate Native Grad-CAM Heatmap using tf.GradientTape.
    """
    # 1. We extract the spatial convolutional feature map. 
    # Because EfficientNetB4 is encapsulated in 'efficientnetb4', its output is exactly what we want.
    try:
        last_conv_layer = model.get_layer('efficientnetb4')
    except ValueError:
        return None # In case model is a stub
        
    # 2. To get gradients through the keras layers properly, we have to manually
    # execute the forward pass starting from the feature map.
    post_layers = model.layers[2:] # 0=Input, 1=efficientnetb4
    
    # 3. Use GradientTape to compute gradients of the target class w.r.t the feature map
    with tf.GradientTape() as tape:
        # Get base model output
        conv_outputs = last_conv_layer(img_array, training=False)
        tape.watch(conv_outputs)
        
        # Pass through the rest of the model manually (up to the last Dense layer)
        x = conv_outputs
        for layer in post_layers[:-1]:
            x = layer(x, training=False)
        
        # Manually compute the pre-softmax logits for the final Dense layer
        # Grad-CAM MUST be computed on logits. If computed on softmax, the gradients squash to near-zero and scatter.
        last_dense = post_layers[-1]
        weights, biases = last_dense.get_weights()
        logits = tf.matmul(x, weights) + biases
        
        loss = logits[:, class_index]
        
    # 4. Process gradients
    grads = tape.gradient(loss, conv_outputs)
    # Average gradients spatially
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # 5. Multiply each channel in the feature map by its importance (pooled_grads)
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # 6. Normalize the heatmap (ReLU + scaling)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
        
    return heatmap.numpy()

def generate(preprocessed_array, class_index, original_pil_image):
    """
    Generate a blended heatmap image and return it as a base64 string.
    Since we need the model object, we import it inside the function 
    to prevent circular loops since inference.py imports this.
    """
    from inference import model
    
    if model is None:
        return None
        
    heatmap = get_gradcam_heatmap(model, preprocessed_array, class_index)
    if heatmap is None:
        return None
        
    # --- BLEND WITH ORIGINAL IMAGE ---
    # Apply JET colormap to heatmap
    import matplotlib.cm as cm
    jet = cm.get_cmap("jet")
    
    # The heatmap is 7x7 for B4, we resize it to the original image dimensions
    heatmap_pil = Image.fromarray(np.uint8(255 * heatmap))
    heatmap_pil = heatmap_pil.resize(original_pil_image.size, Image.Resampling.LANCZOS)
    
    # Apply color map
    heatmap_mapped = jet(np.array(heatmap_pil) / 255.0)[:, :, :3]
    heatmap_img = Image.fromarray(np.uint8(heatmap_mapped * 255))
    
    # Blend images: 0.6 original, 0.4 heatmap
    blended = Image.blend(original_pil_image.convert("RGBA"), heatmap_img.convert("RGBA"), alpha=0.4)
    
    # Export to base64
    buffered = io.BytesIO()
    blended.convert("RGB").save(buffered, format="JPEG", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    return f"data:image/jpeg;base64,{img_str}"
