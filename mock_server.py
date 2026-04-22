import socket
import struct
import time
import threading

# 模拟参数
HOST = '127.0.0.1'  # 本地测试
PORT = 8888         

def create_packet(api_id, value):
    """打包数据: Length(4) + ID(2) + Value(N)"""
    if isinstance(value, bool):
        payload = struct.pack('!?', value)
    elif isinstance(value, (int, float)):
        payload = struct.pack('!f', float(value))
    
    msg_len = 2 + len(payload)
    header = struct.pack('!IH', msg_len, api_id)
    return header + payload

def run_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind((HOST, PORT))
    server.listen(1)
    print(f"Mock Server listening on {HOST}:{PORT}...")
    
    conn, addr = server.accept()
    print(f"Connected by {addr}")
    
    angle = 0.0
    direction = 1  # 1: 增加, -1: 减小
    
    try:
        while True:
            # 1. 模拟发送状态数据
            # 发送当前角度 (ID=17)
            conn.send(create_packet(17, angle))
            # 发送是否就绪 (ID=18)
            conn.send(create_packet(18, True))
            # 发送是否在旋转 (ID=19)
            conn.send(create_packet(19, True))
            
   
            if int(angle) % 10 == 0:
                conn.send(create_packet(16, 5.0)) # 假设每角度拍5张
            
            # 模拟角度变化 (0 -> 360 -> 0)
            angle += 0.5 * direction
            if angle >= 360: direction = -1
            if angle <= 0: direction = 1
            
            print(f"Sent Angle: {angle:.1f}", end='\r')
            time.sleep(0.1) # 10Hz 更新率
            
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        conn.close()
        server.close()

if __name__ == '__main__':
    run_server()
