import onnxruntime
import numpy as np
import cv2
import time
from multiprocessing import Process, Queue


def preprocessor(frame):
    x = cv2.resize(frame, (640, 640))
    image_data = np.array(x).astype(np.float32) / 255.0  # Normalize to [0, 1] range
    image_data = np.transpose(image_data, (2, 0, 1))  # (H, W, C) -> (C, H, W)
    image_data = np.expand_dims(image_data, axis=0)  # Add batch dimension
    return image_data


class Inference:
    def __init__(self, model):
        self.session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
        self.classes = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle'}
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))

    def detector(self, image_data):
        return self.session.run(["output0"], {"images": image_data})

    def draw_detections(self, img, box, score, class_id):
        x1, y1, w, h = box
        color = self.color_palette[class_id]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color, 2)
        label = f'{self.classes.get(class_id, "unknown")}: {score:.2f}'
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return img

def frame_reader(frame_queue, video_source):
    cap = cv2.VideoCapture(video_source)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_queue.put(frame)
    cap.release()


def yolo_inference(frame_queue, prediction_queue, model_path):
    yolo = Inference(model_path)
    while True:
        frame = frame_queue.get()
        image_data = preprocessor(frame)
        predictions = yolo.detector(image_data)
        prediction_queue.put((predictions, frame))


def postprocess_results(prediction_queue, processed_queue, model_path):
    """ YOLO tahminlerini işleyerek bounding box'ları çizer ve kuyruğa ekler """
    # Yeni bir model nesnesi oluştur (farklı işlem içinde)
    model = Inference(model_path)
    while True:
        predictions, frame = prediction_queue.get()

        for pred in predictions[0]:
            if len(pred) < 6:
                continue
            x, y, w, h, score, class_id = pred[:6]
            # Hata düzeltilmiş hali:
            if float(score) > 0.3:  # veya score.item() > 0.3
                x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
                frame = model.draw_detections(frame, (x1, y1, x2 - x1, y2 - y1), score, int(class_id))
        processed_queue.put(frame)


def display_results(processed_queue):
    while True:
        frame = processed_queue.get()
        cv2.imshow("YOLO Output", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    model_path = "./static_quantized.onnx"

    # Queue'ları oluştur
    frame_queue = Queue()
    prediction_queue = Queue()
    processed_queue = Queue()

    # İşlemleri başlat
    p1 = Process(target=frame_reader, args=(frame_queue, 0))
    p2 = Process(target=yolo_inference, args=(frame_queue, prediction_queue, model_path))
    p3 = Process(target=postprocess_results, args=(prediction_queue, processed_queue, model_path))
    p4 = Process(target=display_results, args=(processed_queue,))

    # İşlemleri başlat
    p1.start()
    p2.start()
    p3.start()
    p4.start()

    # İşlemlerin tamamlanmasını bekle
    p1.join()
    p2.join()
    p3.join()
    p4.join()

