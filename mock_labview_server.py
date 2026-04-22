import socket
import threading
from enum import Enum

# ============================================================================
# API
# ============================================================================
class CameraAPI(Enum):
    """相机控制API代号"""
    LIGHT_SWITCH = 0
    SINGLE_IMAGE_ENABLE = 1
    E_PULSE_FREQ = 2
    E_PULSE_WIDTH = 3
    E_PULSE_ENABLE = 4
    MOTOR_FREQ = 5
    PHOTO_INTERVAL_STEP = 6
    MOTOR_ENABLE = 7
    CAMERA_TRIGGER_DELAY = 8
    CAMERA_TRIGGER_WIDTH = 9
    EACH_ANGLE_PHOTO = 10
    PLATFORM_ROTATION_ANGLE = 11
    PLATFORM_ROTATION_DIRECTION = 12
    MANY_ANGLE_ENABLE = 13
    PLATFORM_ROTATION_RESET = 14
    STOP = 15
    
    # 状态读取 (这个模拟器不会发送这些)
    ACTUAL_EACH_ANGLE_PHOTO = 100
    NOW_PLATFORM_ANGLE = 101
    READY = 102
    PLATFORM_ROTATING = 103
    LIGHT_PHOTO_ON = 104
    LIGHT_PHOTO_OFF = 105
    PLATFORM_RESETTING = 106
    
    @classmethod
    def get_name(cls, value):
        try:
            return cls(value).name
        except ValueError:
            return f"UNKNOWN_ID_{value}"

# ============================================================================
# 模拟服务器主逻辑
# ============================================================================

HOST = '127.0.0.1'  # 监听本地主机
PORT = 8888        

def handle_client(conn, addr):
    """处理单个客户端连接的线程函数"""
    print(f"--- [连接成功] 来自: {addr} ---")
    
    try:
        buffer = b""
        while True:
            # 接收数据
            data = conn.recv(1024)
            if not data:
                break  # 客户端断开连接
            
            buffer += data
            

            while b'\n' in buffer:
                # 分割出一条完整的消息
                message_bytes, buffer = buffer.split(b'\n', 1)
                message_str = message_bytes.decode('ascii').strip()
                
                if message_str:
                    print(f"\n[收到原始STM]: '{message_str}'")
                    
                    # 尝试解析命令
                    try:
                        parts = message_str.split(' ', 1)
                        api_id = int(parts[0])
                        api_value = parts[1] if len(parts) > 1 else "N/A"
                        api_name = CameraAPI.get_name(api_id)
                        
                        print(f"  [解析结果]")
                        print(f"    -> 命令名称: {api_name}")
                        print(f"    -> 命令ID:   {api_id}")
                        print(f"    -> 设定值:   {api_value}")
                        
                    except Exception as e:
                        print(f"  [解析失败]: {e}")
                        
    except ConnectionResetError:
        print(f"--- [连接重置] 来自: {addr} ---")
    except Exception as e:
        print(f"--- [发生错误] {addr}: {e} ---")
    finally:
        print(f"--- [连接关闭] 来自: {addr} ---")
        conn.close()

def start_server():
    """启动模拟服务器"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # 允许端口复用, 避免 "Address already in use" 错误
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            s.bind((HOST, PORT))
            s.listen()
            print(f"==========================================")
            print(f"  模拟LabVIEW STM服务器已启动")
            print(f"  正在监听: {HOST}:{PORT}")
            print(f"==========================================")
            print("等待您的Python程序连接...")

            while True:
                # 接受新的连接
                conn, addr = s.accept()
                

                client_thread = threading.Thread(
                    target=handle_client, 
                    args=(conn, addr)
                )
                client_thread.daemon = True # 允许主程序退出
                client_thread.start()
                
        except OSError as e:
            print(f"\n[!] 启动服务器失败: {e}")
            print("端口 8888 是否已被其他程序占用？")
            
if __name__ == "__main__":
    start_server()