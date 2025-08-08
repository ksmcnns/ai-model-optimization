import onnxruntime
import numpy as np
import cv2
import time
from multiprocessing import Process, Queue

def preprocessor(frame):
    x = cv2.resize(frame, (640, 640))
    image_data = np.array(x).astype(np.float32) / 255.0
    image_data = np.transpose(image_data, (2, 0, 1))
    image_data = np.expand_dims(image_data, axis=0)
    return image_data

class Inference:
    def __init__(self, model_path):
        self.session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.start_time = time.time()
        self.last_fps_time = time.time()
        self.frame_count = 0
        self.frames_in_last_second = 0
        self.input_width = 640
        self.input_height = 640
        self.classes = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck',
                        9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 13: 'bench', 15: 'cat', 16: 'dog',
                        19: 'cow', 20: 'elephant', 21: 'bear', 23: 'giraffe', 24: 'backpack', 25: 'umbrella',
                        27: 'tie', 28: 'suitcase', 31: 'snowboard', 32: 'sports ball', 36: 'skateboard', 39: 'bottle',
                        41: 'cup', 56: 'chair', 57: 'couch', 62: 'tv', 63: 'laptop', 64: 'mouse', 67: 'cell phone',
                        73: 'book', 74: 'clock', 77: 'teddy bear'}
        self.color_palette = np.random.uniform(0, 255, size=(len(self.classes), 3))

    def detector(self, image_data):
        return self.session.run(["output0"], {"images": image_data})

    def postprocessor(self, results, frame, prediction_queue, confidence=0.35, iou=0.35):
        img_height, img_width = frame.shape[:2]
        outputs = np.transpose(np.squeeze(results[0]))
        rows = outputs.shape[0]

        boxes = []
        scores = []
        class_ids = []
        detected_objects = set()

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
                detected_objects.add(self.classes.get(class_id, "Unknown"))

        indices = cv2.dnn.NMSBoxes(boxes, scores, confidence, iou)
        self.frame_count += 1
        self.frames_in_last_second += 1
        fps = self.calculate_fps()

        for i in indices:
            box = boxes[i]
            score = scores[i]
            class_id = class_ids[i]
            frame = self.draw_detections(frame, box, score, class_id)

        prediction_queue.put((frame, fps, tuple(detected_objects)))

    def draw_detections(self, img, box, score, class_id):
        x1, y1, w, h = box
        color = self.color_palette[class_id % len(self.classes)]
        class_name = self.classes.get(class_id, "Unknown")
        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color, 2)
        label = f'{class_name}: {score:.2f}'
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return img

    def pipeline(self, frame, prediction_queue):
        self.postprocessor(self.detector(preprocessor(frame)), frame, prediction_queue)

    def calculate_fps(self):
        """Calculates FPS based on frames processed in the last second."""
        current_time = time.time()
        elapsed_time = current_time - self.last_fps_time

        # Increment the frame count
        self.frames_in_last_second += 1

        # If more than 1 second has passed, calculate FPS
        if elapsed_time >= 1.0:
            fps = self.frames_in_last_second / elapsed_time
            self.frames_in_last_second = 0  # Reset the frame count
            self.last_fps_time = current_time  # Reset the last FPS time
            return fps

        # If less than 1 second has passed, return the current FPS estimate
        return self.frames_in_last_second / elapsed_time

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
        yolo.pipeline(frame, prediction_queue)

def display_results(prediction_queue):
    while True:
        frame, fps, detected_objects = prediction_queue.get()
        info_text = f"FPS: {fps:.2f} | Objects: {', '.join(detected_objects)}"
        print(info_text)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    model_path = "./static_quantized.onnx"
    video_source = 0  # Webcam

    frame_queue = Queue(1)
    prediction_queue = Queue(1)

    p1 = Process(target=frame_reader, args=(frame_queue, video_source))
    p2 = Process(target=yolo_inference, args=(frame_queue, prediction_queue, model_path))
    p3 = Process(target=display_results, args=(prediction_queue,))

    p1.start()
    p2.start()
    p3.start()

    p1.join()
    p2.join()
    p3.join()
