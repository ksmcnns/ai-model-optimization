import onnxruntime
import numpy as np
import cv2
import time
import multiprocessing
from queue import Empty
from deep_sort_realtime.deepsort_tracker import DeepSort  # DeepSORT ile takip ekledik


def preprocessor(frame):
    """Görüntüyü modelin giriş formatına uygun hale getirir"""
    x = cv2.resize(frame, (640, 640))
    image_data = np.array(x).astype(np.float32) / 255.0  # Normalize (0-1 aralığına getir)
    image_data = np.transpose(image_data, (2, 0, 1))  # (H, W, C) -> (C, H, W)
    image_data = np.expand_dims(image_data, axis=0)  # Batch dimension ekle
    return image_data


class ObjectTracker:
    def __init__(self, model_path):
        """YOLO Modeli ve DeepSORT Takip Algoritmasını Başlatır"""
        self.session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.tracker = DeepSort(max_age=30)  # Takip edilecek nesnelerin max ömrü

        self.input_width = 640
        self.input_height = 640

        # COCO Nesne Sınıfları
        self.classes = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck',
            9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 13: 'bench', 15: 'cat', 16: 'dog',
            19: 'cow', 20: 'elephant', 21: 'bear', 23: 'giraffe', 24: 'backpack', 25: 'umbrella',
            27: 'tie', 28: 'suitcase', 31: 'snowboard', 32: 'sports ball', 36: 'skateboard', 39: 'bottle',
            41: 'cup', 56: 'chair', 57: 'couch', 62: 'tv', 63: 'laptop', 64: 'mouse', 67: 'cell phone',
            73: 'book', 74: 'clock', 77: 'teddy bear'
        }
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))

    def detector(self, image_data):
        """YOLO Modelini Kullanarak Nesne Tespiti Yapar"""
        return self.session.run(["output0"], {"images": image_data})

    def track_objects(self, results, frame):
        """Nesneleri YOLO ve DeepSORT Kullanarak Takip Eder"""
        img_height, img_width = frame.shape[:2]
        outputs = np.transpose(np.squeeze(results[0]))  # Model çıktısını düzenle
        rows = outputs.shape[0]

        detections = []
        for i in range(rows):
            classes_scores = outputs[i][4:]
            max_score = np.amax(classes_scores)
            if max_score >= 0.35:  # Minimum güvenilirlik skoru
                class_id = np.argmax(classes_scores)
                x, y, w, h = outputs[i][:4]

                left = int((x - w / 2) * img_width / self.input_width)
                top = int((y - h / 2) * img_height / self.input_height)
                width = int(w * img_width / self.input_width)
                height = int(h * img_height / self.input_height)

                detections.append(([left, top, width, height], max_score, class_id))

        tracked_objects = self.tracker.update_tracks(detections, frame=frame)

        for track in tracked_objects:
            if not track.is_confirmed():
                continue
            track_id = int(track.track_id)  # **Burada int dönüşümü yapıldı!**
            left, top, width, height = track.to_tlbr()

            class_name = self.classes.get(track.det_class, "Unknown")
            frame = self.draw_detections(frame, (left, top, width, height), track_id, class_name)

        return frame

    def draw_detections(self, img, box, track_id, class_name):
        """Takip edilen nesneleri çizer ve etiket ekler"""
        x1, y1, x2, y2 = map(int, box)
        color = self.color_palette[int(track_id) % len(self.classes)]  # **Hata düzeltilmiş hali!**

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f'{class_name} ID:{track_id}'
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        return img


def frame_reader(frame_queue, video_source):
    """Webcam'den görüntü alıp kuyruğa ekler"""
    cap = cv2.VideoCapture(video_source)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_queue.put(frame)
    cap.release()


def object_tracking(frame_queue, result_queue, model_path):
    """Webcam'den gelen görüntüleri işleyerek nesne takibi yapar"""
    tracker = ObjectTracker(model_path)

    while True:
        try:
            frame = frame_queue.get(timeout=1)
        except Empty:
            continue

        image_data = preprocessor(frame)
        results = tracker.detector(image_data)
        tracked_frame = tracker.track_objects(results, frame)

        result_queue.put(tracked_frame)


def display_results(result_queue):
    """İşlenmiş görüntüleri ekrana gösterir"""
    prev_time = time.time()
    frame_count = 0
    total_fps = 0

    while True:
        try:
            frame = result_queue.get(timeout=1)
        except Empty:
            continue

        # FPS Hesaplama
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        frame_count += 1
        total_fps += fps
        avg_fps = total_fps / frame_count

        # FPS Bilgisi Ekle
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(frame, f"Avg FPS: {avg_fps:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Object Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    model_path = "static_quantized.onnx"  # Model dosya yolunu buraya yaz
    video_source = 0  # Webcam

    frame_queue = multiprocessing.Queue(maxsize=5)
    result_queue = multiprocessing.Queue(maxsize=5)

    p1 = multiprocessing.Process(target=frame_reader, args=(frame_queue, video_source))
    p2 = multiprocessing.Process(target=object_tracking, args=(frame_queue, result_queue, model_path))
    p3 = multiprocessing.Process(target=display_results, args=(result_queue,))

    p1.start()
    p2.start()
    p3.start()

    p1.join()
    p2.join()
    p3.join()
