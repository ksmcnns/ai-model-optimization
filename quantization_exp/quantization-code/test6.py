import onnxruntime
import numpy as np
import cv2
import time
from multiprocessing import Process, shared_memory, Lock, Value

def preprocessor(frame):
    """Prepares image for ONNX model."""
    x = cv2.resize(frame, (640, 640))  # Ensure correct input size
    image_data = np.array(x, dtype=np.float32) / 255.0
    image_data = np.transpose(image_data, (2, 0, 1))  # (H, W, C) -> (C, H, W)
    return np.expand_dims(image_data, axis=0)  # Add batch dimension

class Inference:
    def __init__(self, model_path):
        self.session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_width = 640
        self.input_height = 640
        self.start_time = time.time()
        self.last_fps_time = time.time()
        self.frame_count = 0
        self.frames_in_last_second = 0
        # COCO object classes
        self.classes = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck',
            9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 13: 'bench', 15: 'cat', 16: 'dog',
            19: 'cow', 20: 'elephant', 21: 'bear', 23: 'giraffe', 24: 'backpack', 25: 'umbrella',
            27: 'tie', 28: 'suitcase', 31: 'snowboard', 32: 'sports ball', 36: 'skateboard', 39: 'bottle',
            41: 'cup', 56: 'chair', 57: 'couch', 62: 'tv', 63: 'laptop', 64: 'mouse', 67: 'cell phone',
            73: 'book', 74: 'clock', 77: 'teddy bear'
        }

        # Random color palette per class
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))

    def detector(self, image_data):
        """Runs ONNX model."""
        return self.session.run(["output0"], {"images": image_data})

    def pipeline(self, frame):
        frame = self.postprocessor(self.detector(preprocessor(frame)), frame)
        return frame

    def postprocessor(self, results, frame, confidence=0.35, iou=0.35):
        """Processes predictions with optimized NMS and returns FPS & detected objects."""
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

        if len(boxes) > 0:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            scores_tensor = torch.tensor(scores, dtype=torch.float32)
            keep_indices = nms(boxes_tensor, scores_tensor, iou_threshold=iou).numpy()
            for i in keep_indices:
                frame = self.draw_detections(frame, boxes[i], scores[i], class_ids[i])

        self.frame_count += 1
        self.frames_in_last_second += 1
        fps = self.calculate_fps()

        return frame.astype(np.uint8), fps, list(detected_objects)

    def draw_detections(self, img, box, score, class_id):
        """ Draw and label detected objects """
        x1, y1, w, h = box
        color = self.color_palette[class_id % len(self.classes)]
        class_name = self.classes.get(class_id, "Unknown")
        # Draw BBox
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

def frame_reader(shm_name, shape, dtype, lock, stop_flag):
    """Reads frames from camera and writes to shared memory."""
    source = 0
    cap = cv2.VideoCapture(source)
    shm = shared_memory.SharedMemory(name=shm_name)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue  # Eğer çerçeve alınamazsa, tekrar dene
        # Eğer stop_flag 1 olduysa döngüden çık
        if stop_flag.value == 1:
            break
        frame = cv2.resize(frame, (640, 640))  # Ensure correct resolution

        with lock:
            np.copyto(frame_array, frame)

    cap.release()
    shm.close()

def yolo_inference(in_shm_name, out_shm_name, shape, dtype, in_lock, out_lock, stop_flag):
    """Runs YOLO inference and writes output to shared memory."""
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

        processed_frame = yolo.pipeline(frame)

        with out_lock:
            np.copyto(plot_array, processed_frame.astype(np.uint8))  # Ensure uint8

def display(shm_name, shape, dtype, lock, stop_flag):
    """Displays frames from shared memory."""
    shm = shared_memory.SharedMemory(name=shm_name)
    plot_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    prev_time = time.time()
    frame_count = 0
    fps_list = []
    webcam = cv2.VideoCapture(0)


    while webcam.isOpened():
        if stop_flag.value == 1:
            break

        with lock:
            frame = plot_array.copy()
            # FPS Calculating
            curr_time = time.time()
            fps = 1 / max((curr_time - prev_time), 1e-5)  # Avoid division by zero
            prev_time = curr_time

            fps_list.append(fps)
            if len(fps_list) > 30:  # Keep last 30 FPS values for a smoother result
                fps_list.pop(0)

            avg_fps = sum(fps_list) / len(fps_list)

            # FPS bilgisini ekrana yaz
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            cv2.putText(frame, f"Avg FPS: {avg_fps:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            cv2.imshow("YOLO Output", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cv2.destroyAllWindows()
    shm.close()

if __name__ == "__main__":
    shape = (640, 640, 3)  # Fix resolution mismatch
    dtype = np.uint8

    in_shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape) * np.dtype(dtype).itemsize))
    in_lock = Lock()

    out_shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape) * np.dtype(dtype).itemsize))
    out_lock = Lock()

    stop_flag = Value("i", 0)

    p1 = Process(target=frame_reader, args=(in_shm.name, shape, dtype, in_lock, stop_flag))
    p2 = Process(target=yolo_inference, args=(in_shm.name, out_shm.name, shape, dtype, in_lock, out_lock, stop_flag))
    p3 = Process(target=display, args=(out_shm.name, shape, dtype, out_lock, stop_flag))

    try:
        for p in (p1, p2, p3):
            p.start()

        for p in (p1, p2, p3):
            p.join()
    finally:
        for shm in (in_shm, out_shm):
            shm.close()
            shm.unlink()
