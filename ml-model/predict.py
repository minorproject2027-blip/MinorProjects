import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# ========================
# LOAD MODEL
# ========================
model = tf.keras.models.load_model("stroke_model.h5")

# ========================
# CLASS NAMES
# ========================
classes = ["hemorrhagic", "ischemic", "normal"]

# ========================
# IMAGE PATH (YOUR IMAGE)
# ========================
img_path = "C:/Users/sreev/stroke-project/ml-model/dataset/train/hemorrhagic/Manjula SWI-36.jpg_Haemorrhagic_118.png"

# ========================
# CHECK FILE EXISTS
# ========================
if not os.path.exists(img_path):
    print(f"❌ File not found: {img_path}")
    exit()

print(f"\n📂 Using image: {img_path}")

# ========================
# LOAD & PREPROCESS IMAGE
# ========================
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# ========================
# PREDICT
# ========================
prediction = model.predict(img_array)

pred_index = np.argmax(prediction)
pred_class = classes[pred_index]
confidence = float(np.max(prediction))

# ========================
# OUTPUT
# ========================
print("\n🧠 Prediction Results:")
for i, cls in enumerate(classes):
    print(f"{cls}: {prediction[0][i]:.4f}")

print(f"\n✅ Final Prediction: {pred_class}")
print(f"🔥 Confidence: {confidence:.4f}")