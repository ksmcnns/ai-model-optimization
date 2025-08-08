import onnxruntime
import numpy as np
import cv2
import time
from multiprocessing import Process, shared_memory, Lock, Value, Array


def preprocessor(frame):
    """Prepares image for ONNX model."""
    x = cv2.resize(frame, (640, 640))
    image_data = np.array(x, dtype=np.float32) / 255.0
    image_data = np.transpose(image_data, (2, 0, 1))
    return np.expand_dims(image_data, axis=0)


class Inference:
    def __init__(self, model_path):
        """ Loads the YOLO model. """
        self.session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.classes = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck',
            9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 13: 'bench', 15: 'cat', 16: 'dog',
            19: 'cow', 20: 'elephant', 21: 'bear', 23: 'giraffe', 24: 'backpack', 25: 'umbrella',
            27: 'tie', 28: 'suitcase', 31: 'snowboard', 32: 'sports ball', 36: 'skateboard', 39: 'bottle',
            41: 'cup', 56: 'chair', 57: 'couch', 62: 'tv', 63: 'laptop', 64: 'mouse', 67: 'cell phone',
            73: 'book', 74: 'clock', 77: 'teddy bear'
        }
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))
        self.frame_count = 0
        self.frames_in_last_second = 0
        self.start_time = time.time()
        self.last_fps_time = time.time()

    def detector(self, image_data):
        """Runs ONNX model."""
        return self.session.run(["output0"], {"images": image_data})

    def pipeline(self, frame):
        results = self.detector(preprocessor(frame))
        return self.postprocessor(results, frame)

    def postprocessor(self, results, frame, confidence=0.35, iou=0.35):
        """Processes predictions and applies NMS."""
        outputs = np.transpose(np.squeeze(results[0]))
        img_height, img_width = frame.shape[:2]
        boxes, scores, class_ids = [], [], []
        detected_objects = set()
        x_factor, y_factor = img_width / 640, img_height / 640

        for i in range(outputs.shape[0]):
            max_score = np.amax(outputs[i][4:])
            if max_score >= confidence:
                class_id = np.argmax(outputs[i][4:])
                x, y, w, h = outputs[i][:4]
                left, top = int((x - w / 2) * x_factor), int((y - h / 2) * y_factor)
                width, height = int(w * x_factor), int(h * y_factor)
                class_ids.append(class_id)
                scores.append(max_score)
                boxes.append([left, top, width, height])
                detected_objects.add(self.classes.get(class_id, "Unknown"))

        indices = cv2.dnn.NMSBoxes(boxes, scores, confidence, iou)
        self.frame_count += 1
        self.frames_in_last_second += 1
        fps = self.calculate_fps()

        if indices is not None and len(indices) > 0:
            for i in indices.flatten():
                frame = self.draw_detections(frame, boxes[i], scores[i], class_ids[i])

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        return frame.astype(np.uint8), fps, list(detected_objects)

    def draw_detections(self, img, box, score, class_id):
        x1, y1, w, h = box
        color = self.color_palette[class_id % len(self.classes)]
        class_name = self.classes.get(class_id, "Unknown")
        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color, 2)
        label = f'{class_name}: {score:.2f}'
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return img

    def calculate_fps(self):
        current_time = time.time()
        elapsed_time = current_time - self.last_fps_time
        if elapsed_time >= 1.0:
            fps = self.frames_in_last_second / elapsed_time
            self.frames_in_last_second = 0
            self.last_fps_time = current_time
            return fps
        return self.frames_in_last_second / max(elapsed_time, 1e-5)


def display(shm_name, shape, dtype, lock, stop_flag, fps_val, detected_objects):
    """Displays processed frames."""
    shm = shared_memory.SharedMemory(name=shm_name)
    plot_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    while True:
        if stop_flag.value == 1:
            break
        with lock:
            frame = plot_array.copy()
        print(f"Detected Objects: {', '.join(detected_objects[:])} | FPS: {fps_val.value:.2f}")
        cv2.imshow("YOLO Output", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()


def yolo_inference(in_shm_name, out_shm_name, shape, dtype, in_lock, out_lock, stop_flag, fps_val, detected_objects):
    """YOLO Inference Process."""
    yolo = Inference("./static_quantized.onnx")
    in_shm = shared_memory.SharedMemory(name=in_shm_name)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=in_shm.buf)
    out_shm = shared_memory.SharedMemory(name=out_shm_name)
    plot_array = np.ndarray(shape, dtype=dtype, buffer=out_shm.buf)

    while True:
        if stop_flag.value == 1:
            break
        with in_lock:
            frame = frame_array.copy()
        processed_frame, fps, detected = yolo.pipeline(frame)
        with out_lock:
            np.copyto(plot_array, processed_frame)
        fps_val.value = fps
        detected_objects[:len(detected)] = detected

def frame_reader(shm_name, shape, dtype, lock, stop_flag):
    """Reads frames from camera and writes to shared memory."""
    cap = cv2.VideoCapture(0)
    shm = shared_memory.SharedMemory(name=shm_name)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    while cap.isOpened():
        if stop_flag.value == 1:
            break
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (640, 640))
        with lock:
            np.copyto(frame_array, frame)
    cap.release()
    shm.close()


if __name__ == "__main__":
    shape = (640, 640, 3)
    dtype = np.uint8
    in_shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape) * np.dtype(dtype).itemsize))
    out_shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape) * np.dtype(dtype).itemsize))
    in_lock, out_lock = Lock(), Lock()
    stop_flag = Value("i", 0)
    p1 = Process(target=frame_reader, args=(in_shm.name, shape, dtype, in_lock, stop_flag))
    p2 = Process(target=yolo_inference, args=(in_shm.name, out_shm.name, shape, dtype, in_lock, out_lock, stop_flag))
    p3 = Process(target=display, args=(out_shm.name, shape, dtype, out_lock, stop_flag))

    try:
        p1.start()
        p2.start()
        p3.start()
        p1.join()
        p2.join()
        p3.join()
    finally:
        in_shm.close()
        out_shm.close()
        in_shm.unlink()
        out_shm.unlink()
