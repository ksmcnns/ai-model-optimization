import onnxruntime
import numpy as np
import cv2
import time
from multiprocessing import Process, shared_memory

def preprocessor(frame):
    """Prepares image for ONNX model."""
    x = cv2.resize(frame, (640, 640))
    image_data = np.array(x, dtype=np.float32) / 255.0  # Normalize
    image_data = np.transpose(image_data, (2, 0, 1))  # (H, W, C) -> (C, H, W)
    return np.expand_dims(image_data, axis=0)  # Add batch dimension


class Inference:
    def __init__(self, model_path):
        """Loads the YOLO model with optimized NMS enabled."""
        self.session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_width = 640
        self.input_height = 640

        # COCO classes
        self.classes = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck',
            9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 13: 'bench', 15: 'cat', 16: 'dog'
        }
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))

    def detector(self, image_data):
        """Runs ONNX model with NMS enabled."""
        return self.session.run(["output0"], {"images": image_data}, {"nms": True})

    def postprocessor(self, results, frame, confidence=0.35, iou=0.35):
        """ Processes predictions, draws bounding boxes, and applies Non-Maximum Suppression """
        img_height, img_width = frame.shape[:2]
        outputs = np.transpose(np.squeeze(results[0]))  # Edit the output of the model
        rows = outputs.shape[0]

        boxes = []
        scores = []
        class_ids = []

        x_factor = img_width / self.input_width
        y_factor = img_height / self.input_height

        for i in range(rows):
            classes_scores = outputs[i][4:]
            max_score = np.amax(classes_scores)
            if max_score >= confidence:
                class_id = np.argmax(classes_scores)
                x, y, w, h = outputs[i][:4]

                left = int((x - w / 2) * x_factor)
                top = int((y - h / 2) * y_factor)
                width = int(w * x_factor)
                height = int(h * y_factor)

                class_ids.append(class_id)
                scores.append(max_score)
                boxes.append([left, top, width, height])

        # Non-Maximum Suppression (NMS)
        indices = cv2.dnn.NMSBoxes(boxes, scores, confidence, iou)

        for i in indices.flatten():  # Ensure it's a list of values
            frame = self.draw_detections(frame, boxes[i], scores[i], class_ids[i])

        return frame

    def draw_detections(self, img, box, score, class_id):
        """ Draw and label detected objects """
        x1, y1, w, h = box
        color = self.color_palette[class_id % len(self.classes)]
        class_name = self.classes.get(class_id, "Unknown")

        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color.tolist(), 2)

        label = f'{class_name}: {score:.2f}'
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

        return img

    def pipeline(self, frame):
        return self.postprocessor(self.detector(preprocessor(frame)), frame)


def frame_reader(shm_name, shape, dtype, video_source):
    """Reads frames and writes to shared memory."""
    cap = cv2.VideoCapture(video_source)
    shm = shared_memory.SharedMemory(name=shm_name)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_array[:] = frame  # Write frame to shared memory
    cap.release()
    shm.close()


def yolo_inference(shm_name, shape, dtype, model_path):
    """Runs YOLO inference using SharedMemory."""
    yolo = Inference(model_path)
    shm = shared_memory.SharedMemory(name=shm_name)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    while True:
        frame = frame_array.copy()  # Read frame from shared memory
        processed_frame = yolo.pipeline(frame)  # Apply object detection
        frame_array[:] = processed_frame  # Write back to shared memory


def display_results(shm_name, shape, dtype):
    """Displays frames with FPS overlay."""
    shm = shared_memory.SharedMemory(name=shm_name)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    prev_time = time.time()
    fps_list = []

    while True:
        frame = frame_array.copy()  # Read frame from shared memory

        # FPS Calculation
        curr_time = time.time()
        fps = 1 / max(curr_time - prev_time, 1e-5)  # Avoid div-by-zero
        prev_time = curr_time

        fps_list.append(fps)
        if len(fps_list) > 30:
            fps_list.pop(0)
        avg_fps = sum(fps_list) / len(fps_list)

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(frame, f"Avg FPS: {avg_fps:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("YOLO Output", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    shm.close()


if __name__ == "__main__":
    model_path = "./static_quantized.onnx"
    video_source = 0  # Webcam

    cap = cv2.VideoCapture(video_source)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("Error: Unable to capture initial frame.")
        exit(1)

    shape, dtype = frame.shape, frame.dtype
    shm = shared_memory.SharedMemory(create=True, size=frame.nbytes)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    frame_array[:] = frame  # Store first frame

    p1 = Process(target=frame_reader, args=(shm.name, shape, dtype, video_source))
    p2 = Process(target=yolo_inference, args=(shm.name, shape, dtype, model_path))
    p3 = Process(target=display_results, args=(shm.name, shape, dtype))

    p1.start()
    p2.start()
    p3.start()

    p1.join()
    p2.join()
    p3.join()

    shm.close()
    shm.unlink()
