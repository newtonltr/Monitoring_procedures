import yaml
import os

class Config:
    def __init__(self, config_file='config.yaml'):
        self.config_file = config_file
        self.config = self.load_config()
    
    def load_config(self):
        default_config = {
            'camera': {
                'source': 0,  # 0 for webcam, or URL/path for IP camera
                'width': 640,
                'height': 480,
                'fps': 30
            },
            'detection': {
                'door_threshold': 0.3,  # Sensitivity for door change detection
                'person_confidence': 0.5,  # Minimum confidence for person detection
                'roi': {  # Region of Interest (door area)
                    'x': 200,
                    'y': 150,
                    'width': 200,
                    'height': 300
                }
            },
            'yolo': {
                'model_path': 'yolov8n.pt',  # YOLO model file
                'device': 'cpu'  # 'cpu' or 'cuda'
            },
            'udp': {
                'host': 'localhost',
                'port': 8888
            },
            'events': {
                'door_open': 'DOOR_OPENED',
                'door_close': 'DOOR_CLOSED',
                'person_detected': 'PERSON_DETECTED',
                'person_entered': 'PERSON_ENTERED'
            }
        }
        
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                # Merge with defaults
                return self._merge_config(default_config, config)
        else:
            # Create default config file
            with open(self.config_file, 'w', encoding='utf-8') as f:
                yaml.dump(default_config, f, default_flow_style=False, allow_unicode=True)
            return default_config
    
    def _merge_config(self, default, custom):
        for key, value in custom.items():
            if isinstance(value, dict) and key in default:
                default[key] = self._merge_config(default[key], value)
            else:
                default[key] = value
        return default
    
    def get(self, key_path):
        keys = key_path.split('.')
        value = self.config
        for key in keys:
            value = value.get(key)
            if value is None:
                return None
        return value