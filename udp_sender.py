import socket
import json
import time
from datetime import datetime
from config import Config

class UDPSender:
    def __init__(self, config: Config):
        self.host = config.get('udp.host')
        self.port = config.get('udp.port')
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        
    def send_event(self, event_type, data=None):
        timestamp = datetime.now().isoformat()
        
        try:
            message = {
                'timestamp': timestamp,
                'event_type': event_type,
                'data': data or {}
            }
            
            json_message = json.dumps(message, ensure_ascii=False)
            self.sock.sendto(json_message.encode('utf-8'), (self.host, self.port))
            
            # 详细的终端打印
            print(f"\n{'='*50}")
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 事件触发")
            print(f"事件类型: {event_type}")
            print(f"事件数据: {json.dumps(data or {}, ensure_ascii=False, indent=2)}")
            print(f"UDP发送: {self.host}:{self.port}")
            print(f"{'='*50}\n")
            
            return True
            
        except Exception as e:
            print(f"\n[错误] UDP消息发送失败: {e}")
            print(f"事件类型: {event_type}")
            print(f"时间戳: {timestamp}")
            return False
    
    def send_door_event(self, is_open):
        event_type = "DOOR_OPENED" if is_open else "DOOR_CLOSED"
        return self.send_event(event_type, {'door_open': is_open})
    
    def send_person_event(self, detected, entered=False):
        if entered:
            event_type = "PERSON_ENTERED"
            data = {'person_entered': True, 'confidence': detected.get('confidence', 0)}
        else:
            event_type = "PERSON_DETECTED"
            data = {'person_detected': True, 'confidence': detected.get('confidence', 0)}
        
        return self.send_event(event_type, data)
    
    def close(self):
        self.sock.close()