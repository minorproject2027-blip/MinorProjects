import base64

import numpy as np
import tensorflow as tf


def find_last_conv2d_layer_name(model: tf.keras.Model) -> str:
    """
    Finds the last Conv2D layer in the model for Grad-CAM.
    Works for typical CNN backbones (e.g., MobileNetV2).
    """
    last_name = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_name = layer.name
    if not last_name:
        raise ValueError("No Conv2D layers found in the provided model.")
    return last_name


def compute_gradcam_heatmap(
    img_tensor: tf.Tensor,
    model: tf.keras.Model,
    class_index: int,
    conv_layer_name: str | None = None,
) -> np.ndarray:
    """
    Returns a normalized Grad-CAM heatmap as a float array in [0, 1].
    img_tensor shape: (1, H, W, C)
    """
    if conv_layer_name is None:
        conv_layer_name = find_last_conv2d_layer_name(model)

    conv_layer = model.get_layer(conv_layer_name)
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError("Failed to compute gradients for Grad-CAM.")

    weights = tf.reduce_mean(grads, axis=(1, 2))  # (1, channels)
    conv_outputs = conv_outputs[0]  # (h, w, channels)
    weights = weights[0]  # (channels,)

    cam = tf.reduce_sum(tf.multiply(conv_outputs, weights), axis=-1)  # (h, w)
    cam = tf.nn.relu(cam)

    heatmap = cam.numpy().astype(np.float32)
    denom = np.max(heatmap) - np.min(heatmap)
    if denom < 1e-8:
        return np.zeros_like(heatmap, dtype=np.float32)
    heatmap = (heatmap - np.min(heatmap)) / denom
    heatmap = np.clip(heatmap, 0.0, 1.0)
    return heatmap


def heatmap_to_base64_png(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = 2,
) -> str:
    """
    Blends a heatmap over an original RGB image and returns base64-encoded PNG.

    original_rgb: uint8 array shape (H, W, 3)
    heatmap: float array normalized to [0, 1] with shape (h, w)
    """
    import cv2  # local import: only needed when heatmap generation is invoked

    if original_rgb.dtype != np.uint8:
        raise ValueError("original_rgb must be uint8.")

    h, w = original_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.uint8(255.0 * heatmap_resized)

    color_map = cv2.applyColorMap(heatmap_uint8, colormap)  # BGR
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(original_rgb, 1.0 - alpha, color_map, alpha, 0)

    ok, buf = cv2.imencode(".png", cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode heatmap overlay PNG.")

    return base64.b64encode(buf.tobytes()).decode("utf-8")

