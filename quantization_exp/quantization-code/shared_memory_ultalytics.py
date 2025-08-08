import cv2
import numpy as np
import multiprocessing
from multiprocessing import shared_memory, Lock, Value


def frame_grabber(shm_name, shape, dtype, lock, stop_flag):
    shm = shared_memory.SharedMemory(name=shm_name)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    cap = cv2.VideoCapture(0)

    while True:
        if stop_flag.value == 1:
            break

        ret, frame = cap.read()
        if not ret:
            continue

        with lock:
            np.copyto(frame_array, frame)


def inference(in_shm_name, out_shm_name, shape, dtype, in_lock, out_lock, stop_flag):
    from ultralytics import YOLO
    # yolo export model=yolo11n.pt format=openvino int8=True data=coco128.yaml nms=True
    model = './static_quantized.onnx'

    in_shm = shared_memory.SharedMemory(name=in_shm_name)
    frame_array = np.ndarray(shape, dtype=dtype, buffer=in_shm.buf)
    out_shm = shared_memory.SharedMemory(name=out_shm_name)
    plot_array = np.ndarray(shape, dtype=dtype, buffer=out_shm.buf)

    while True:
        if stop_flag.value == 1:
            break

        with in_lock:
            frame = frame_array.copy()
        results = model(frame, verbose=False)

        with out_lock:
            np.copyto(plot_array, results[0].plot())


def display(shm_name, shape, dtype, lock, stop_flag):
    shm = shared_memory.SharedMemory(name=shm_name)
    plot_array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

    while True:
        if stop_flag.value == 1:
            break

        with lock:
            plot = plot_array.copy()

        cv2.imshow("Infer", plot)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop_flag.value = 1
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    shape = (640, 640, 3)  # input shape; change accordingly
    dtype = np.uint8

    in_shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape) * np.dtype(dtype).itemsize))
    in_lock = Lock()

    out_shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape) * np.dtype(dtype).itemsize))
    out_lock = Lock()

    stop_flag = Value("i", 0)  # 0 = running, 1 = stop

    p1 = multiprocessing.Process(target=frame_grabber, args=(in_shm.name, shape, dtype, in_lock, stop_flag))
    p2 = multiprocessing.Process(
        target=inference, args=(in_shm.name, out_shm.name, shape, dtype, in_lock, out_lock, stop_flag)
    )
    p3 = multiprocessing.Process(target=display, args=(out_shm.name, shape, dtype, out_lock, stop_flag))

    try:
        for p in (p1, p2, p3):
            p.start()

        for p in (p1, p2, p3):
            p.join()
    finally:
        for shm in (in_shm, out_shm):
            shm.close()
            shm.unlink()

