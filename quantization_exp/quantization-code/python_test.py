import cv2
import time
from opencv_multiThreating import CapMultiThreading as cm  # CapMultiThreading sınıfını import ettik.

def test_video_capture(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Error: Unable to open video source with cv2.VideoCapture")
        return

    prev_time = time.time()
    frame_count = 0
    fps = 0  # FPS değerini saklamak için başlangıç değeri

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        current_time = time.time()
        elapsed_time = current_time - prev_time

        # FPS'yi sürekli güncelle
        if elapsed_time >= 1.0:
            fps = frame_count / elapsed_time
            prev_time = current_time
            frame_count = 0

        # FPS'yi her kareye yazdır
        cv2.putText(frame, f"cv2 FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("cv2.VideoCapture", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def test_multithreading_capture(source):
    cap = cm(source)
    if not cap.isOpened():
        print("Error: Unable to open video source with CapMultiThreading")
        return

    prev_time = time.time()
    frame_count = 0
    fps = 0  # FPS değerini saklamak için başlangıç değeri

    while True:
        frame = cap.read()
        if frame is None:
            continue

        frame_count += 1
        current_time = time.time()
        elapsed_time = current_time - prev_time

        # FPS'yi sürekli güncelle
        if elapsed_time >= 1.0:
            fps = frame_count / elapsed_time
            prev_time = current_time
            frame_count = 0

        # FPS'yi her kareye yazdır
        cv2.putText(frame, f"MultiThread FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow("CapMultiThreading", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    source = r"C:\Users\ksmcn\PycharmProjects\quantization\vid (1).mp4"  # Dosya yolunu buraya ekleyin.

    print("\nTesting cv2.VideoCapture...")
    test_video_capture(source)

    print("\nTesting CapMultiThreading...")
    test_multithreading_capture(source)
