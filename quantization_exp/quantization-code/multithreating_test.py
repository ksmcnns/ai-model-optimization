import onnxruntime
import numpy as np
import cv2
import time
import threading
from queue import Queue


def preprocessor(frame):
    """ Görüntüyü modelin giriş formatına uygun hale getirir """
    x = cv2.resize(frame, (640, 640))
    image_data = np.array(x).astype(np.float32) / 255.0  # Normalize to [0, 1] range
    image_data = np.transpose(image_data, (2, 0, 1))  # (H, W, C) -> (C, H, W)
    image_data = np.expand_dims(image_data, axis=0)  # Add batch dimension
    return image_data


class Inference:
    def __init__(self, model_path):
        """ YOLO modelini yükler ve sınıf isimlerini tanımlar """
        self.session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])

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

        # Sınıf başına rastgele renk paleti
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))

    def detector(self, image_data):
        """ ONNX modelini çalıştırarak tahminleri döndürür """
        return self.session.run(["output0"], {"images": image_data})

    def postprocessor(self, results, frame, confidence=0.35, iou=0.35):
        """ Tahminleri işler, bounding box çizer ve Non-Maximum Suppression uygular """
        img_height, img_width = frame.shape[:2]
        outputs = np.transpose(np.squeeze(results[0]))  # Modelin çıktısını düzenle
        rows = outputs.shape[0]

        boxes, scores, class_ids = [], [], []
        x_factor, y_factor = img_width / self.input_width, img_height / self.input_height

        for i in range(rows):
            classes_scores = outputs[i][4:]  # Sınıf skorlarını al
            max_score = np.amax(classes_scores)
            if max_score >= confidence:
                class_id = np.argmax(classes_scores)
                x, y, w, h = outputs[i][:4]

                # Bounding box hesapla
                left = int((x - w / 2) * x_factor)
                top = int((y - h / 2) * y_factor)
                width, height = int(w * x_factor), int(h * y_factor)

                class_ids.append(class_id)
                scores.append(max_score)
                boxes.append([left, top, width, height])

        # Non-Maximum Suppression (NMS)
        indices = cv2.dnn.NMSBoxes(boxes, scores, confidence, iou)

        for i in indices:
            box, score, class_id = boxes[i], scores[i], class_ids[i]
            frame = self.draw_detections(frame, box, score, class_id)

        return frame

    def draw_detections(self, img, box, score, class_id):
        """ Tespit edilen nesneleri çiz ve etiket ekle """
        x1, y1, w, h = box
        color = self.color_palette[class_id % len(self.classes)]
        class_name = self.classes.get(class_id, "Unknown")

        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color, 2)
        label = f'{class_name}: {score:.2f}'
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        return img

    def pipeline(self, frame):
        """ Ön işleme, tahmin yapma ve bounding box çizme işlemlerini sırayla uygula """
        frame = self.postprocessor(self.detector(preprocessor(frame)), frame)
        return frame


def frame_reader(frame_queue, video_source):
    """ Kameradan frame alıp kuyruğa ekler """
    cap = cv2.VideoCapture(video_source)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_queue.put(frame)
    cap.release()


def yolo_inference(frame_queue, prediction_queue, model_path):
    """ YOLO tahmini yapar ve tahminleri kuyruğa ekler """
    yolo = Inference(model_path)

    while True:
        frame = frame_queue.get()
        prediction_queue.put((yolo.pipeline(frame), frame))


def display_results(prediction_queue):
    """ Bounding box çizer ve ekrana gösterir """
    prev_time = 0
    frame_count = 0
    total_fps = 0

    while True:
        frame, _ = prediction_queue.get()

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

        # Görüntüyü ekranda göster
        cv2.imshow("YOLO Output", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    model_path = "./static_quantized.onnx"
    video_source = 0  # Kamera

    frame_queue = Queue(1)
    prediction_queue = Queue(1)

    t1 = threading.Thread(target=frame_reader, args=(frame_queue, video_source))
    t2 = threading.Thread(target=yolo_inference, args=(frame_queue, prediction_queue, model_path))
    t3 = threading.Thread(target=display_results, args=(prediction_queue,))

    t1.start()
    t2.start()
    t3.start()

    t1.join()
    t2.join()
    t3.join()
