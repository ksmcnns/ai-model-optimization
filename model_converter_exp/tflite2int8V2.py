import tensorflow as tf
import numpy as np
import cv2
import os

# 📌 SavedModel Yolu (Hatalı olan `.tflite` yerine burası kullanılacak!)
saved_model_dir = r'C:\Users\ksmcn\PycharmProjects\modelConverter\bestv11n_saved_model'
int8_tflite_model_path = r"C:\Users\ksmcn\PycharmProjects\modelConverter\bestv11n_saved_model\int8_model.tflite"
dataset = r'C:\Users\ksmcn\OneDrive\Masaüstü\military-object-dataset\val\images'


# 📌 Representative Dataset Fonksiyonu (Kalibrasyon için)
def representative_dataset():
    image_size = (640, 640)  # Model giriş boyutu
    for filename in os.listdir(dataset):
        file_path = os.path.join(dataset, filename)

        # 📌 Sadece resim dosyalarını oku
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            img = cv2.imread(file_path)

            # 📌 Hata Kontrolü: Dosya okunamazsa atla
            if img is None:
                print(f"⚠️ Uyarı: '{file_path}' dosyası yüklenemedi, atlanıyor...")
                continue

            img = cv2.resize(img, image_size)  # Boyutlandır
            img = img.astype(np.float32) / 255.0  # Normalize et
            img = np.expand_dims(img, axis=0)  # Batch dimension ekle
            yield [img]


# 📌 TFLite Modelini INT8'e Dönüştürme
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)  # 🟢 Doğru yöntem
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

# 📌 INT8 Modeli Kaydet
tflite_model = converter.convert()
with open(int8_tflite_model_path, "wb") as f:
    f.write(tflite_model)

print(f"✅ INT8 model başarıyla oluşturuldu: {int8_tflite_model_path}")
