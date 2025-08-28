import cv2
import numpy as np
from config import Config
from udp_sender import UDPSender

class DoorDetector:
    def __init__(self, config: Config, udp_sender: UDPSender):
        self.config = config
        self.udp_sender = udp_sender
        self.threshold = config.get('detection.door_threshold')
        self.roi = config.get('detection.roi')
        
        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=True
        )
        
        # Door state tracking
        self.door_open = False
        self.last_door_state = None
        self.state_change_frames = 0
        self.min_frames_for_change = 10  # Minimum frames to confirm state change
        
        # Background reference frame
        self.background_frame = None
        self.frame_count = 0
        
    def extract_roi(self, frame):
        if self.roi:
            x, y, w, h = self.roi['x'], self.roi['y'], self.roi['width'], self.roi['height']
            return frame[y:y+h, x:x+w]
        return frame
    
    def initialize_background(self, frame):
        roi_frame = self.extract_roi(frame)
        self.background_frame = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        self.background_frame = cv2.GaussianBlur(self.background_frame, (21, 21), 0)
    
    def detect_door_change(self, frame):
        self.frame_count += 1
        roi_frame = self.extract_roi(frame)
        
        # Initialize background on first frame
        if self.background_frame is None:
            self.initialize_background(frame)
            return False
        
        # Convert to grayscale and blur
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # Compute absolute difference between background and current frame
        frame_diff = cv2.absdiff(self.background_frame, gray)
        
        # Apply threshold to get binary image
        _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
        
        # Dilate the thresholded image to fill in holes
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Calculate the percentage of changed pixels
        change_ratio = np.sum(thresh > 0) / thresh.size
        
        # Determine door state based on change ratio
        current_door_open = change_ratio > self.threshold
        
        # State change detection with stability check
        if self.last_door_state is None:
            self.last_door_state = current_door_open
            self.door_open = current_door_open
        elif self.last_door_state != current_door_open:
            self.state_change_frames += 1
            if self.state_change_frames >= self.min_frames_for_change:
                # Confirmed state change
                self.door_open = current_door_open
                self.last_door_state = current_door_open
                self.state_change_frames = 0
                
                # Send UDP notification
                self.udp_sender.send_door_event(self.door_open)
                
                return True
        else:
            self.state_change_frames = 0
        
        # Update background periodically for slow changes
        if self.frame_count % 100 == 0:
            alpha = 0.1
            self.background_frame = cv2.addWeighted(
                self.background_frame, 1-alpha, gray, alpha, 0
            )
            print(f"🔄 背景模型更新 (Frame: {self.frame_count})")
        
        return False
    
    def get_debug_frame(self, frame):
        roi_frame = self.extract_roi(frame)
        
        if self.background_frame is None:
            return roi_frame
        
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        frame_diff = cv2.absdiff(self.background_frame, gray)
        _, thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)
        
        # Convert back to BGR for display
        debug_frame = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
        
        # Add door state text
        state_text = "OPEN" if self.door_open else "CLOSED"
        cv2.putText(debug_frame, f"Door: {state_text}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return debug_frame
    
    def reset_background(self, frame):
        print("🔄 手动重置背景模型")
        self.initialize_background(frame)
        self.frame_count = 0
        print("✅ 背景模型重置完成")