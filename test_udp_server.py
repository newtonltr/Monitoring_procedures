#!/usr/bin/env python3
import socket
import json
import threading
import time
from datetime import datetime

class UDPTestServer:
    def __init__(self, host='localhost', port=8888):
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.running = False
        self.thread = None
        
    def start(self):
        try:
            self.sock.bind((self.host, self.port))
            print(f"UDP Test Server listening on {self.host}:{self.port}")
            print("Waiting for door monitoring events...")
            print("-" * 50)
            
            self.running = True
            self.thread = threading.Thread(target=self._listen)
            self.thread.daemon = True
            self.thread.start()
            
            # Keep main thread alive
            try:
                while self.running:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\nShutting down server...")
                self.stop()
                
        except Exception as e:
            print(f"Failed to start UDP server: {e}")
    
    def _listen(self):
        while self.running:
            try:
                data, addr = self.sock.recvfrom(1024)
                message = data.decode('utf-8')
                
                try:
                    event = json.loads(message)
                    self._print_event(event, addr)
                except json.JSONDecodeError:
                    print(f"Received invalid JSON from {addr}: {message}")
                    
            except Exception as e:
                if self.running:
                    print(f"Error receiving data: {e}")
    
    def _print_event(self, event, addr):
        timestamp = event.get('timestamp', 'Unknown')
        event_type = event.get('event_type', 'Unknown')
        data = event.get('data', {})
        
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Event from {addr[0]}:{addr[1]}")
        print(f"  Type: {event_type}")
        print(f"  Timestamp: {timestamp}")
        print(f"  Data: {data}")
        print("-" * 50)
    
    def stop(self):
        self.running = False
        if self.sock:
            self.sock.close()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='UDP Test Server for Door Monitor')
    parser.add_argument('--host', default='localhost', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8888, help='Port to bind to')
    
    args = parser.parse_args()
    
    server = UDPTestServer(args.host, args.port)
    server.start()