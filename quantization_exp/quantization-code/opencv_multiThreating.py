import cv2
import threading
import time


class CapMultiThreading:
    def __init__(self, cap_id):
        """
        Optimized Multi-threaded OpenCV Video Capture class.
        """
        assert cap_id is not None, "Please insert a camera ID (integer or string)."

        self.cap = cv2.VideoCapture(cap_id)
        if not self.cap.isOpened():
            print(f"Error: Unable to open video source {cap_id}")
            self.cap = None  # Eğer açılmazsa None yap
            return

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Buffer'ı minimuma düşürüyoruz!

        self.latest_frame = None
        self.ended = False
        self.lock = threading.Lock()

        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        """
        Continuously capture frames and store only the latest frame.
        """
        while not self.ended:
            success, frame = self.cap.read()
            if not success:  # Video bittiğinde thread'i durdur
                self.ended = True
                break

            with self.lock:
                self.latest_frame = frame  # En son okunan frame'i sakla

    def read(self):
        """
        Get the latest frame.
        """
        with self.lock:
            return self.latest_frame  # Direkt olarak son frame'i döndür

    def isOpened(self):
        """
        Check if the video capture is successfully opened.
        """
        return self.cap is not None and self.cap.isOpened()

    def release(self):
        """
        Release the video capture and stop the thread.
        """
        self.ended = True  # Döngüyü durdur
        time.sleep(0.1)  # Küçük bir bekleme süresi, thread'in kapanmasını sağlar

        # Thread kapanmasını bekle
        while self.thread.is_alive():
            self.thread.join(timeout=0.1)

        if self.cap is not None:
            self.cap.release()
            self.cap = None
            print("CapMultiThreading: Video Capture released successfully!")


# Usage example:
if __name__ == "__main__":
    source = r'C:\Users\ksmcn\PycharmProjects\quantization\vid (1).mp4'  # Dosya yolunu buraya ekleyin.
    cap = CapMultiThreading(source)

    if not cap.isOpened():
        print("Failed to open video source. Exiting.")
        exit()  # Eğer video açılmazsa programı durdur.

    prev_time = time.time()
    frame_count = 0

    while True:
        frame = cap.read()
        if frame is None:  # Eğer video bittiğinde frame None dönerse çıkış yap
            print("Video ended. Releasing resources...")
            break

        frame_count += 1
        current_time = time.time()
        elapsed_time = current_time - prev_time

        if elapsed_time >= 1.0:
            fps = frame_count / elapsed_time
            prev_time = current_time
            frame_count = 0

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Optimized Multithreaded Video", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):  # Kullanıcı 'q' tuşuna basarsa çıkış yap
            print("Exit requested. Releasing resources...")
            break

    cap.release()  # Video bitince düzgünce kapanmasını sağlıyoruz.
    cv2.destroyAllWindows()
