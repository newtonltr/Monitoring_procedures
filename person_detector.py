from ultralytics import YOLO
import cv2
import numpy as np
from config import Config
from udp_sender import UDPSender

class PersonDetector:
    def __init__(self, config: Config, udp_sender: UDPSender):
        self.config = config
        self.udp_sender = udp_sender
        self.confidence_threshold = config.get('detection.person_confidence')
        self.roi = config.get('detection.roi')
        
        # Load YOLO model
        model_path = config.get('yolo.model_path')
        device = config.get('yolo.device')
        
        try:
            self.model = YOLO(model_path)
            self.model.to(device)
            print(f"YOLO model loaded: {model_path} on {device}")
        except Exception as e:
            print(f"Failed to load YOLO model: {e}")
            self.model = None
        
        # Person tracking
        self.person_detected = False
        self.person_entered = False
        self.detection_frames = 0
        self.min_detection_frames = 5
        self.last_person_center = None
        self.entry_threshold = 0.7  # Person must move this much into ROI to be "entered"
        
    def detect_persons(self, frame):
        if self.model is None:
            return []
        
        try:
            # Run YOLO detection
            results = self.model(frame, verbose=False)
            persons = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Check if detection is a person (class 0 in COCO dataset)
                        if int(box.cls[0]) == 0:
                            confidence = float(box.conf[0])
                            if confidence >= self.confidence_threshold:
                                # Get bounding box coordinates
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                persons.append({
                                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                    'confidence': confidence,
                                    'center': [(x1 + x2) / 2, (y1 + y2) / 2]
                                })
            
            return persons
            
        except Exception as e:
            print(f"Error in person detection: {e}")
            return []
    
    def is_person_in_roi(self, person):
        if not self.roi:
            return True
            
        center_x, center_y = person['center']
        roi_x, roi_y = self.roi['x'], self.roi['y']
        roi_w, roi_h = self.roi['width'], self.roi['height']
        
        return (roi_x <= center_x <= roi_x + roi_w and 
                roi_y <= center_y <= roi_y + roi_h)
    
    def detect_person_entry(self, frame):
        persons = self.detect_persons(frame)
        
        # Filter persons in ROI
        persons_in_roi = [p for p in persons if self.is_person_in_roi(p)]
        
        current_person_detected = len(persons_in_roi) > 0
        
        # Person detection state management
        if current_person_detected:
            self.detection_frames += 1
            
            if not self.person_detected and self.detection_frames >= self.min_detection_frames:
                # New person detected
                self.person_detected = True
                best_person = max(persons_in_roi, key=lambda x: x['confidence'])
                self.udp_sender.send_person_event(best_person, entered=False)
            
            # Check for person entry based on movement
            if self.person_detected and not self.person_entered:
                best_person = max(persons_in_roi, key=lambda x: x['confidence'])
                current_center = best_person['center']
                
                if self.last_person_center is not None:
                    # Calculate movement towards door area
                    movement = self._calculate_entry_movement(
                        self.last_person_center, current_center
                    )
                    
                    if movement > self.entry_threshold:
                        self.person_entered = True
                        self.udp_sender.send_person_event(best_person, entered=True)
                
                self.last_person_center = current_center
        else:
            self.detection_frames = 0
            if self.person_detected:
                # Person left the area
                self.person_detected = False
                self.person_entered = False
                self.last_person_center = None
        
        return persons_in_roi
    
    def _calculate_entry_movement(self, prev_center, current_center):
        if not self.roi:
            return 0
        
        # Calculate movement towards the center of ROI
        roi_center_x = self.roi['x'] + self.roi['width'] / 2
        roi_center_y = self.roi['y'] + self.roi['height'] / 2
        
        prev_distance = np.sqrt((prev_center[0] - roi_center_x)**2 + 
                               (prev_center[1] - roi_center_y)**2)
        current_distance = np.sqrt((current_center[0] - roi_center_x)**2 + 
                                 (current_center[1] - roi_center_y)**2)
        
        # Return normalized movement (0-1 scale)
        max_distance = np.sqrt(self.roi['width']**2 + self.roi['height']**2)
        movement = (prev_distance - current_distance) / max_distance
        return max(0, movement)
    
    def draw_detections(self, frame, persons):
        debug_frame = frame.copy()
        
        # Draw ROI
        if self.roi:
            x, y, w, h = self.roi['x'], self.roi['y'], self.roi['width'], self.roi['height']
            cv2.rectangle(debug_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(debug_frame, "Door ROI", (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Draw person detections
        for person in persons:
            x1, y1, x2, y2 = person['bbox']
            confidence = person['confidence']
            
            # Draw bounding box
            cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw confidence
            label = f"Person: {confidence:.2f}"
            cv2.putText(debug_frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw center point
            center_x, center_y = int(person['center'][0]), int(person['center'][1])
            cv2.circle(debug_frame, (center_x, center_y), 5, (0, 255, 0), -1)
        
        # Draw status
        status_text = []
        if self.person_detected:
            status_text.append("Person Detected")
        if self.person_entered:
            status_text.append("Person Entered")
        
        for i, text in enumerate(status_text):
            cv2.putText(debug_frame, text, (10, 30 + i * 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return debug_frame