import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# -----------------------------
# 1. Load trained model
# -----------------------------
model_path = r"C:\Users\apoor\Downloads\Deepfake_detection\deepfake_image_model_1500.h5"
model = load_model(model_path)
print("✅ Model loaded successfully!")

# -----------------------------
# 2. Test dataset root
# -----------------------------
test_root = r"C:\Users\apoor\Downloads\Deepfake_detection\image_dataset\Dataset\Test"

# -----------------------------
# 3. Settings
# -----------------------------
IMAGE_SIZE = (224, 224)
MAX_TEST_IMAGES = 1500   # manual cap (for your requirement)

count = 0

# -----------------------------
# 4. Walk & predict
# -----------------------------
for root, dirs, files in os.walk(test_root):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):

            if count >= MAX_TEST_IMAGES:
                print(f"\n🛑 Stopped after testing {MAX_TEST_IMAGES} images")
                exit()

            img_path = os.path.join(root, file)

            # Load image
            img = image.load_img(img_path, target_size=IMAGE_SIZE)
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)

            # ✅ CORRECT preprocessing
            img_array = preprocess_input(img_array)

            # Predict
            preds = model.predict(img_array, verbose=0)[0]

            predicted_index = np.argmax(preds)
            confidence = preds[predicted_index]

            label = "Fake" if predicted_index == 0 else "Real"

            print(f"📸 {img_path}")
            print(f"➡️ Prediction: {label}")
            print(f"🔢 Confidence: {confidence:.4f}")
            print("-" * 60)

            count += 1
