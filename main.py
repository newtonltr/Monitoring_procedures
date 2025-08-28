#!/usr/bin/env python3
import cv2
import time
import signal
import sys
import argparse
from datetime import datetime

from config import Config
from video_capture import VideoCapture
from door_detector import DoorDetector
from person_detector import PersonDetector
from udp_sender import UDPSender

class DoorMonitoringSystem:
    def __init__(self, config_file='config.yaml'):
        print("🚀 初始化门监控系统...")
        
        # Load configuration
        self.config = Config(config_file)
        print(f"📝 配置文件加载完成: {config_file}")
        
        # Initialize components
        self.udp_sender = UDPSender(self.config)
        print(f"📡 UDP发送器初始化完成: {self.config.get('udp.host')}:{self.config.get('udp.port')}")
        
        self.video_capture = VideoCapture(self.config)
        print(f"📷 视频捕获模块初始化完成: {self.config.get('camera.source')}")
        
        self.door_detector = DoorDetector(self.config, self.udp_sender)
        print(f"🚪 门检测模块初始化完成 (阈值: {self.config.get('detection.door_threshold')})")
        
        self.person_detector = PersonDetector(self.config, self.udp_sender)
        print(f"👤 人员检测模块初始化完成 (模型: {self.config.get('yolo.model_path')})")
        
        # System state
        self.running = False
        self.display_enabled = False
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        print("✅ 门监控系统初始化完成")
    
    def _signal_handler(self, signum, frame):
        print(f"\nReceived signal {signum}, shutting down gracefully...")
        self.stop()
        sys.exit(0)
    
    def start(self, display=False, debug=False):
        print("🎬 启动监控系统...")
        self.display_enabled = display
        
        # Start video capture
        if not self.video_capture.start():
            print("❌ 视频捕获启动失败")
            return False
        
        # Wait for camera to initialize
        print("⏳ 等待摄像头初始化...")
        time.sleep(2)
        
        self.running = True
        print("✅ 门监控系统启动成功!")
        print("📊 系统状态:")
        print(f"   - 摄像头: {self.config.get('camera.source')}")
        print(f"   - 分辨率: {self.config.get('camera.width')}x{self.config.get('camera.height')}")
        print(f"   - UDP服务器: {self.config.get('udp.host')}:{self.config.get('udp.port')}")
        print(f"   - 检测区域: {self.config.get('detection.roi')}")
        print("⌨️  按 Ctrl+C 停止监控")
        
        if display:
            print("🖥️  显示模式已启用 - 按 'q' 退出, 'r' 重置背景")
        
        try:
            self._main_loop(debug)
        except KeyboardInterrupt:
            print("\n⌨️  接收到键盘中断")
        except Exception as e:
            print(f"❌ 主循环错误: {e}")
        finally:
            self.stop()
        
        return True
    
    def _main_loop(self, debug=False):
        fps_counter = 0
        fps_start_time = time.time()
        
        while self.running:
            frame = self.video_capture.get_frame()
            if frame is None:
                print("No frame received from camera")
                time.sleep(0.1)
                continue
            
            # Process door detection
            door_changed = self.door_detector.detect_door_change(frame)
            
            # Process person detection
            persons = self.person_detector.detect_person_entry(frame)
            
            # Display debug information if enabled
            if self.display_enabled:
                display_frame = frame.copy()
                
                if debug:
                    # Show door detection debug
                    door_debug = self.door_detector.get_debug_frame(frame)
                    display_frame = cv2.hconcat([display_frame, door_debug])
                
                # Draw person detections
                display_frame = self.person_detector.draw_detections(display_frame, persons)
                
                # Add timestamp
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cv2.putText(display_frame, timestamp, (10, display_frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show FPS
                fps_counter += 1
                if fps_counter % 30 == 0:
                    current_time = time.time()
                    fps = 30 / (current_time - fps_start_time)
                    fps_start_time = current_time
                
                if fps_counter > 30:
                    cv2.putText(display_frame, f"FPS: {fps:.1f}", 
                               (display_frame.shape[1] - 120, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('Door Monitor', display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Quit command received")
                    break
                elif key == ord('r'):
                    print("Resetting background model")
                    self.door_detector.reset_background(frame)
                elif key == ord('d'):
                    debug = not debug
                    print(f"Debug mode: {'ON' if debug else 'OFF'}")
            else:
                # Small delay to prevent excessive CPU usage
                time.sleep(0.03)
            
            # Log events with detailed information
            if door_changed:
                state = "开启" if self.door_detector.door_open else "关闭"
                print(f"\n🚪 [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 门状态变化")
                print(f"   状态: {state}")
                print(f"   检测区域: ROI({self.config.get('detection.roi')})")
            
            # Enhanced person detection logging
            if persons:
                if self.person_detector.person_detected and not hasattr(self, '_person_logged'):
                    best_person = max(persons, key=lambda x: x['confidence'])
                    print(f"\n👤 [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 人员检测")
                    print(f"   置信度: {best_person['confidence']:.2f}")
                    print(f"   位置: ({int(best_person['center'][0])}, {int(best_person['center'][1])})")
                    print(f"   边界框: {best_person['bbox']}")
                    self._person_logged = True
                elif not self.person_detector.person_detected:
                    if hasattr(self, '_person_logged') and self._person_logged:
                        print(f"\n👤 [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 人员离开监控区域")
                    self._person_logged = False
            
            # Log person entry event
            if hasattr(self.person_detector, 'person_entered') and self.person_detector.person_entered:
                if not hasattr(self, '_entry_logged') or not self._entry_logged:
                    print(f"\n🏃 [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 人员进入门区域!")
                    print(f"   检测区域: ROI({self.config.get('detection.roi')})")
                    self._entry_logged = True
            elif hasattr(self.person_detector, 'person_entered') and not self.person_detector.person_entered:
                self._entry_logged = False
    
    def stop(self):
        print("\n🛑 正在停止监控系统...")
        self.running = False
        
        # Stop components
        self.video_capture.stop()
        self.udp_sender.close()
        
        if self.display_enabled:
            cv2.destroyAllWindows()
        
        print("✅ 门监控系统已停止")
    
    def get_status(self):
        return {
            'running': self.running,
            'camera_opened': self.video_capture.is_opened(),
            'door_open': self.door_detector.door_open,
            'person_detected': self.person_detector.person_detected,
            'person_entered': self.person_detector.person_entered
        }

def main():
    parser = argparse.ArgumentParser(description='Door Monitoring System')
    parser.add_argument('--config', default='config.yaml',
                       help='Configuration file path (default: config.yaml)')
    parser.add_argument('--display', action='store_true',
                       help='Enable display window')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug visualization')
    parser.add_argument('--test-udp', action='store_true',
                       help='Test UDP connection and exit')
    
    args = parser.parse_args()
    
    if args.test_udp:
        print("Testing UDP connection...")
        config = Config(args.config)
        udp_sender = UDPSender(config)
        
        success = udp_sender.send_event("SYSTEM_TEST", {"message": "Test connection"})
        if success:
            print("UDP test successful")
        else:
            print("UDP test failed")
        
        udp_sender.close()
        return
    
    # Create and start monitoring system
    monitor = DoorMonitoringSystem(args.config)
    
    try:
        monitor.start(display=args.display, debug=args.debug)
    except Exception as e:
        print(f"Failed to start monitoring system: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())