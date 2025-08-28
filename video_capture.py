import cv2
import threading
import time
from config import Config

class VideoCapture:
    def __init__(self, config: Config):
        self.config = config
        self.source = config.get('camera.source')
        self.width = config.get('camera.width')
        self.height = config.get('camera.height')
        self.fps = config.get('camera.fps')
        
        self.cap = None
        self.frame = None
        self.running = False
        self.thread = None
        
    def start(self):
        try:
            self.cap = cv2.VideoCapture(self.source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            if not self.cap.isOpened():
                raise Exception(f"Cannot open camera source: {self.source}")
            
            self.running = True
            self.thread = threading.Thread(target=self._update_frame)
            self.thread.daemon = True
            self.thread.start()
            
            print(f"Video capture started: {self.source}")
            return True
            
        except Exception as e:
            print(f"Failed to start video capture: {e}")
            return False
    
    def _update_frame(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame
            else:
                print("Failed to read frame from camera")
                time.sleep(0.1)
    
    def get_frame(self):
        if self.frame is not None:
            return self.frame.copy()
        return None
    
    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()
    
    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        print("Video capture stopped")
    
    def __del__(self):
        self.stop()