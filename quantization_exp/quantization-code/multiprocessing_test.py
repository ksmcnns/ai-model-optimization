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
        model_inputs = self.session.get_inputs()
        input_shape = model_inputs[0].shape
        self.input_width = input_shape[2]
        self.input_height = input_shape[3]

    def detector(self, image_data):
        ort = onnxruntime.OrtValue.ortvalue_from_numpy(image_data)
        return self.session.run(["output0"], {"images": ort})


def frame_reader(frame_queue, video_source):
    """ Video kaynağından çerçeveleri alıp kuyruğa ekler """
    cap = cv2.VideoCapture(video_source)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_queue.put(frame)

    cap.release()


def yolo_inference(frame_queue, prediction_queue, model_path):
    """ Frame kuyruğundan görüntüleri alıp YOLO tahmini yapar """
    yolo = Inference(model_path)

    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()
            image_data = preprocessor(frame)
            predictions = yolo.detector(image_data)
            prediction_queue.put((predictions, frame))


def postprocess_results(prediction_queue, processed_queue):
    """ YOLO tahminlerini işleyerek bounding box'ları çizer ve kuyruğa ekler """
    while True:
        if not prediction_queue.empty():
            predictions, frame = prediction_queue.get()

            # Basit NMS ve Bounding Box çizimi
            for i, pred in enumerate(predictions[0][0]):
                x, y, w, h, score = pred[:5]
                if score > 0.3:
                    x1, y1 = int(x - w / 2), int(y - h / 2)
                    x2, y2 = int(x1 + w), int(y1 + h)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            processed_queue.put(frame)


def display_results(processed_queue):
    """ İşlenmiş sonuçları ekrana gösterir ve FPS hesaplar """
    prev_time = 0
    frame_count = 0
    total_fps = 0

    while True:
        if not processed_queue.empty():
            frame = processed_queue.get()

            # FPS Hesaplama
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time else 0
            prev_time = curr_time

            frame_count += 1
            total_fps += fps
            avg_fps = total_fps / frame_count

            # FPS bilgisini ekrana yaz
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            cv2.putText(frame, f"Avg FPS: {avg_fps:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            cv2.imshow("YOLO Output", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    model_path = "./static_quantized.onnx"
    video_source = 0  # Kamera

    frame_queue = Queue()
    prediction_queue = Queue()
    processed_queue = Queue()

    p1 = Process(target=frame_reader, args=(frame_queue, video_source))
    p2 = Process(target=yolo_inference, args=(frame_queue, prediction_queue, model_path))
    p3 = Process(target=postprocess_results, args=(prediction_queue, processed_queue))
    p4 = Process(target=display_results, args=(processed_queue,))

    p1.start()
    p2.start()
    p3.start()
    p4.start()

    p1.join()
    p2.join()
    p3.join()
    p4.join()
