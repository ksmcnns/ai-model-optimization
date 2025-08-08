import ncnn
import cv2
import numpy as np

# Model yolunu belirtin
param_path = "C:\\Users\\ksmcn\\PycharmProjects\\modelConverter\\bestv11n_ncnn_model\\model.ncnn.param"
bin_path = "C:\\Users\\ksmcn\\PycharmProjects\\modelConverter\\bestv11n_ncnn_model\\model.ncnn.bin"

# NCNN modelini yükle
net = ncnn.Net()
net.load_param(param_path)
net.load_model(bin_path)

# Giriş ve çıkış katmanlarının adları
input_layer = "in0"
output_layer = "out0"

# Sınıf isimlerini belirleyin
class_names = [
    'Aircraft-Carrier',
    'Bulkers',
    'Car-Carrier',
    'Container-Ship',
    'Cruise',
    'Warship',
    'Recreational',
    'Sailboat',
    'Submarine',
    'Tug',
    'Uav',
    'Helicopter',
    'Fighter',
    'Bomber',
    'Strategic-Aircraft',
    'Civil Aircraft',
    'Armoured-Vehicle',
    'Artillery',
    'Tank',
    'Military-Truck',
    'Soldier',
    'Civil'
]

# Webcam veya video kaynağını aç
video_source = 0  # Webcam için 0 kullanın
cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print(f"Error: Could not open video source: {video_source}")
    exit()

print("Object detection started...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read the frame.")
        break

    # Görüntüyü yeniden boyutlandır
    img_resized = cv2.resize(frame, (640, 640))  # NCNN için boyut 640x640
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    # NCNN giriş formatına dönüştür
    mat_in = ncnn.Mat.from_pixels(img_rgb, ncnn.Mat.PixelType.PIXEL_RGB, 640, 640)

    # NCNN inference
    extractor = net.create_extractor()
    extractor.input(input_layer, mat_in)  # Giriş katmanı adı burada
    ret, mat_out = extractor.extract(output_layer)  # Çıkış katmanı adı burada

    # Çıktıyı işleme
    detections = np.array(mat_out)
    for detection in detections:
        x1, y1, x2, y2, conf, cls_id = detection[:6]

        # Güven skor eşiğini düşürün ve sınıf kontrolü yapın
        if conf > 0.3:  # Güven skor eşiği (düşürüldü)
            if 0 <= int(cls_id) < len(class_names):
                label = f"{class_names[int(cls_id)]} {conf:.2f}"
            else:
                label = f"Unknown {conf:.2f}"

            # Koordinatları kontrol edin
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            # Kutu ve etiket çiz
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    # Sonuçları göster
    cv2.imshow("YOLOv11 NCNN Object Detection", frame)

    # Enter tuşuna basıldığında döngüyü durdur
    if cv2.waitKey(1) & 0xFF == 13:
        break

# Kaynakları serbest bırak ve pencereleri kapat
cap.release()
cv2.destroyAllWindows()
