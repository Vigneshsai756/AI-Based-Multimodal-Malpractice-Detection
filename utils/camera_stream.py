import cv2
import threading
import time
import config


class ThreadedCamera:
    """
    Decoupled camera capture thread for real-time video streaming in OpenCV.
    
    Addresses Camera Buffering / Video Lag:
    - Runs camera capture (cap.read()) continuously in a dedicated background thread.
    - Stores ONLY the latest available frame (protected by a Lock).
    - Drops stale frames when inference (YOLO + MediaPipe) takes longer than camera FPS.
    - Sets cv2.CAP_PROP_BUFFERSIZE = 1 so OpenCV driver buffers do not queue old frames.
    - Forces standard 640x480 resolution to reduce downstream processing overhead.
    """
    def __init__(self, src=0, width=config.CAMERA_WIDTH, height=config.CAMERA_HEIGHT):
        self.src = src
        self.width = width
        self.height = height

        # Try DirectShow on Windows for lowest latency, fallback to default backend
        self.cap = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.src)

        # Tell OpenCV to keep only buffer_size frame in buffer
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, config.CAMERA_BUFFER_SIZE)

        # Enforce standard capture resolution
        if self.width and self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self.ret, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.stopped = False
        self.thread = None

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return self
        self.stopped = False
        self.thread = threading.Thread(
            target=self._capture_worker,
            name="CameraCaptureWorker",
            daemon=True
        )
        self.thread.start()
        if config.DEBUG:
            print(f"[Camera] Threaded capture started (Resolution: {self.width}x{self.height}, Buffer: {config.CAMERA_BUFFER_SIZE}, Decoupled Thread: Active)")
        return self

    def _capture_worker(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.005)
                continue
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        """
        Retrieves the latest available frame immediately without waiting on buffer queues.
        """
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def isOpened(self):
        return self.cap.isOpened()

    def stop(self):
        self.stopped = True
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap.isOpened():
            self.cap.release()
        print("[Camera] Threaded capture stopped and camera released.")

    def release(self):
        self.stop()
