"""
    3D Flash 剂量重建系统 with 相机控制
    版本: 2.5.0
2025.12.17
"""
import configparser
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
import gc
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import socket
import struct
import sys
import threading
from threading import Event, Lock
from functools import lru_cache
from queue import Queue
import time
import traceback
import gxipy as gx
from typing import Any, Dict, List, Optional, Tuple, Union

from PyQt5.QtCore import QMutex, QThread, QTimer, Qt, pyqtSignal

# ============================================================================# 双遍采集相关定义
# ============================================================================

# 采集状态枚举
class AcquisitionPhase(Enum):
    IDLE = 0
    PASS1_WITH_WATER = 1
    WAIT_REMOVE_WATER = 2
    PASS2_NO_WATER = 3
    FINISHED = 4

# 角度记录数据类
@dataclass
class AngleRecord:
    index: int
    angle: float
    image_count: int

# 角度匹配误差阈值
ANGLE_EPS = 0.05

# 16-bit 原始 BMP 图像保存函数
def save_raw_16bit_bmp(image_np, folder, angle_idx, angle, img_idx):
    """
    保存大恒相机采集的16-bit原始灰度图像为BMP格式
    
    参数:
        image_np: np.uint16, 相机原始图像数据
        folder: str, 保存目录
        angle_idx: int, 角度索引
        angle: float, 角度值
        img_idx: int, 图像索引
    """
    import numpy as np
    from PIL import Image
    
    # 确保目录存在
    os.makedirs(folder, exist_ok=True)
    
    # 生成文件名
    filename = f"angle_{angle_idx:03d}_{angle:.3f}deg_img_{img_idx:02d}.bmp"
    filepath = os.path.join(folder, filename)
    
    try:
      
        logger.debug(f"图像数据信息: 形状={image_np.shape}, 类型={image_np.dtype}")
        
        # 确保数据类型为uint16，不进行转换，直接保存原始数据
        if image_np.dtype != np.uint16:
            logger.error(f"错误：图像数据类型不是uint16，当前类型: {image_np.dtype}")
            return False
        

        pil_image = Image.fromarray(image_np, mode='I;16')
        pil_image.save(filepath, format='BMP')
        
        logger.info(f"成功保存16-bit原始BMP图像: {filepath}")
        return True
    except Exception as e:
        logger.error(f"保存16-bit BMP图像失败: {e}")
        return False

from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
matplotlib.use('Qt5Agg')


# ============================================================================
# 全局配置与日志
# ============================================================================

class StructuredLogger:
    """结构化日志"""
    
    def __init__(self, name: str):
        self.logger = logging.getLogger(name)
        self._setup_handlers()
    
    def _setup_handlers(self):
        """设置日志处理器"""
        # 如果已经有处理器，先清空
        if self.logger.hasHandlers():
            self.logger.handlers.clear()
        
        # 文件处理器（带轮转）
        file_handler = RotatingFileHandler(
            'app.log',
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5,
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        
        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # 格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        self.logger.setLevel(logging.INFO)
    
    def log_event(self, event_type: str, **kwargs):
        """记录结构化事件"""
        event_data = {
            'event_type': event_type,
            'timestamp': time.time(),
            **kwargs
        }
        self.logger.info(json.dumps(event_data, ensure_ascii=False))
    
    def debug(self, msg: str, **kwargs):
        """记录调试信息"""
        if kwargs:
            msg = f"{msg} {json.dumps(kwargs, ensure_ascii=False)}"
        self.logger.debug(msg)
    
    def info(self, msg: str, **kwargs):
        """记录信息"""
        if kwargs:
            msg = f"{msg} {json.dumps(kwargs, ensure_ascii=False)}"
        self.logger.info(msg)
    
    def warning(self, msg: str, **kwargs):
        """记录警告"""
        if kwargs:
            msg = f"{msg} {json.dumps(kwargs, ensure_ascii=False)}"
        self.logger.warning(msg)
    
    def error(self, msg: str, **kwargs):
        """记录错误"""
        if kwargs:
            msg = f"{msg} {json.dumps(kwargs, ensure_ascii=False)}"
        self.logger.error(msg)
    
    def critical(self, msg: str, **kwargs):
        """记录严重错误"""
        if kwargs:
            msg = f"{msg} {json.dumps(kwargs, ensure_ascii=False)}"
        self.logger.critical(msg)

# 初始化全局结构化日志器
logger = StructuredLogger(__name__)

# 配置中文字体
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
except:
    logger.warning("中文字体配置失败")

# 导入重建模块
ASTRA_AVAILABLE = False
try:
    from rebuild_cpu import CTReconstructor3D
    from image_preprocessing import CTImagePreprocessor
    ASTRA_AVAILABLE = True
    logger.info("重建模块导入成功")
except ImportError as e:
    logger.warning(f"重建模块不可用: {e}")
    CTReconstructor3D = None
    CTImagePreprocessor = None

# U-Net模块
UNET_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    UNET_AVAILABLE = True
    logger.info("PyTorch可用,U-Net功能已可用")
except ImportError:
    logger.warning("PyTorch不可用,U-Net功能被禁用")

# --- 大恒相机 SDK 导入 ---
DAHENG_AVAILABLE = False
try:
    import gxipy as gx
    import ctypes
    DAHENG_AVAILABLE = True
    logger.info("大恒相机 SDK (gxipy) 导入成功")
except ImportError as e:
    logger.warning(f"未检测到 gxipy 库或 ctypes 库，相机实时采集功能将不可用。错误: {e}")


# ============================================================================
# 配置文件管理器
# ============================================================================

class ConfigManager:
    """管理 config.ini 配置文件的读写"""
    def __init__(self, filename='config.ini'):
        self.filename = filename
        self.config = configparser.ConfigParser()
        
    def load(self):
        """加载配置，如果文件不存在则忽略"""
        if os.path.exists(self.filename):
            try:
                self.config.read(self.filename, encoding='utf-8')
                logger.info(f"已加载配置文件: {self.filename}")
                return True
            except Exception as e:
                logger.error(f"读取配置文件失败: {e}")
        return False

    def save(self):
        """保存配置到文件"""
        try:
            with open(self.filename, 'w', encoding='utf-8') as f:
                self.config.write(f)
            logger.info("配置文件已保存")
        except Exception as e:
            logger.error(f"保存配置文件失败: {e}")

    def get(self, section, key, default=None, type_func=str):
        """获取配置值，带类型转换"""
        try:
            if not self.config.has_section(section):
                return default
            val = self.config.get(section, key)
            return type_func(val)
        except:
            return default

    def set(self, section, key, value):
        """设置配置值"""
        if not self.config.has_section(section):
            self.config.add_section(section)
        self.config.set(section, key, str(value))


# ============================================================================
# 自定义控件 - 防滚轮误触
# ============================================================================

class NoScrollSpinBox(QSpinBox):
    def wheelEvent(self, event): event.ignore()

class NoScrollDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event): event.ignore()

class NoScrollComboBox(QComboBox):
    def wheelEvent(self, event): event.ignore()

class NoScrollSlider(QSlider):
    def wheelEvent(self, event): event.ignore()


# ============================================================================
# 相机控制协议定义
# ============================================================================

class CameraAPI(Enum):
    """
    相机控制指令 ID 枚举
    对应 API最新.xlsx Sheet1
    """
    # Inputs (PC -> Device)
    SET_LIGHT_SWITCH = 0
    ENABLE_SINGLE_ACQ = 1
    PULSE_FREQ = 2
    PULSE_WIDTH = 3
    ENABLE_PULSE = 4
    MOTOR_FREQ = 5
    PHOTO_INTERVAL_STEPS = 6
    ENABLE_MOTOR_ROTATION = 7
    CAMERA_TRIGGER_DELAY = 8
    CAMERA_TRIGGER_WIDTH = 9
    PHOTOS_PER_ANGLE = 10
    TOTAL_ROTATION_ANGLE = 11
    INITIAL_ROTATION_DIR = 12
    ENABLE_MULTI_ANGLE = 13
    RESET_PLATFORM_ANGLE = 14
    STOP_ALL = 15

    # Outputs (Device -> PC)
    ACTUAL_PHOTOS_PER_ANGLE = 16
    CURRENT_PLATFORM_ANGLE = 17
    IS_READY = 18
    IS_PLATFORM_ROTATING = 19
    IS_PHOTO_LIGHT_ON = 20
    IS_PHOTO_LIGHT_OFF = 21
    IS_PLATFORM_RESETTING = 22


# ============================================================================
# 协议解析器 - 策略模式
# ============================================================================

class PayloadParser(ABC):
    @abstractmethod
    def parse(self, payload: bytes) -> Any:
        pass

class FloatParser(PayloadParser):
    def parse(self, payload: bytes) -> float:
        if len(payload) < 4:
            # 当payload长度不足时，返回默认值，避免抛出异常
            logger.debug(f"浮点解析payload长度不足，需要4字节，实际只有{len(payload)}字节，返回默认值0.0")
            return 0.0
        return struct.unpack('!f', payload[0:4])[0]

class BooleanParser(PayloadParser):
    def parse(self, payload: bytes) -> bool:
        if len(payload) < 1:
            # 当payload长度不足时，返回默认值，避免抛出异常
            logger.debug(f"布尔解析payload长度不足，需要1字节，实际只有{len(payload)}字节，返回默认值False")
            return False
        return struct.unpack('!?', payload[0:1])[0]

class IntParser(PayloadParser):
    def parse(self, payload: bytes) -> int:
        if len(payload) < 4:
            logger.debug(f"整数解析payload长度不足，需要4字节，实际只有{len(payload)}字节，返回默认值0")
            return 0
        return struct.unpack('!I', payload[0:4])[0]

class ProtocolHandler:
    """协议处理器"""

    PARSERS = {
        16: IntParser(),
        17: FloatParser(),
        (18, 19, 20, 21, 22): BooleanParser(),
    }
    
    @classmethod
    def parse_payload(cls, api_id: int, payload: bytes) -> Any:
        for key, parser in cls.PARSERS.items():
            if isinstance(key, tuple):
                if api_id in key:
                    return parser.parse(payload)
            else:
                if api_id == key:
                    return parser.parse(payload)
        raise ProtocolParseError(f"Unknown API ID: {api_id}")


# ============================================================================
# 自定义异常层次结构
# ============================================================================

class CTReconstructionError(Exception):
    """基础异常类"""
    pass

class CameraConnectionError(CTReconstructionError):
    """相机连接异常"""
    pass

class TCPCommunicationError(CTReconstructionError):
    """TCP通信异常"""
    pass

class ReconstructionError(CTReconstructionError):
    """重建过程异常"""
    pass

class ValidationError(CTReconstructionError):
    """参数验证异常"""
    pass

class ProtocolParseError(CTReconstructionError):
    """协议解析异常"""
    pass


# ============================================================================
# TCP接收线程
# ============================================================================

class TCPReceiveThread(QThread):
    """TCP数据接收线程"""
    data_received = pyqtSignal(int, object)  # (ID, value)
    connection_lost = pyqtSignal()
    
    def __init__(self, socket_obj: socket.socket):
        super().__init__()
        self.socket = socket_obj
        self._stop_event = Event()  # 使用Event替代QMutex
        self._data_queue = Queue()   # 线程安全队列
        
    def stop(self):
        """停止线程"""
        self._stop_event.set()
        
    def is_running_flag(self):
        """检查线程是否应该继续运行"""
        return not self._stop_event.is_set()
    
    def run(self):
        """接收循环"""
        buffer = b""
        
        while self.is_running_flag():
            try:
                # 设置短超时，方便检查停止标志
                self.socket.settimeout(0.5)
                chunk = self.socket.recv(4096)
                
                if not chunk:
                    logger.warning("TCP连接已关闭")
                    self.connection_lost.emit()
                    break
                
                # 记录接收的原始数据
                try:
                    # 以十六进制格式记录接收的数据，使用列表存储提高性能
                    hex_parts = [f"0x{b:02x}" for b in chunk]
                    chunk_str = "HEX: " + ", ".join(hex_parts)
                    logger.debug(f"接收数据: {chunk_str}")
                except Exception as log_e:
                    logger.error(f"记录接收数据失败: {log_e}")
                    
                buffer += chunk
                
                # 解析缓冲区中的所有完整消息
                while len(buffer) >= 6:  # 最小消息长度：4(len)+2(id)
                    # 读取Length字段 (4字节)
                    msg_len = struct.unpack('!I', buffer[0:4])[0]
                    
                    # 检查是否接收完整消息 (Length包含ID+Payload)
                    total_len = 4 + msg_len  # Header(4) + Length字段指示的长度
                    
                    if len(buffer) < total_len:
                        break  # 等待更多数据
                    
                    # 提取完整消息
                    message = buffer[4:total_len]
                    buffer = buffer[total_len:]  # 移除已处理的消息
                    
                    # 解析消息
                    if len(message) >= 2:
                        api_id = struct.unpack('!H', message[0:2])[0]
                        payload = message[2:]
                        
                        # 解析Payload
                        value = self._parse_payload(api_id, payload)
                        if value is not None:
                            self.data_received.emit(api_id, value)
                            logger.debug(f"接收到 ID={api_id}, Value={value}")
                
            except socket.timeout:
                continue
            except Exception as e:
                if self.is_running_flag():
                    logger.error(f"接收数据错误: {e}")
                    self.connection_lost.emit()
                break
    
    def _parse_payload(self, api_id: int, payload: bytes) -> Optional[Union[bool, float]]:
        """根据API ID解析Payload"""
        try:
            # 检查payload是否为空，直接返回None
            if not payload:
                logger.debug(f"接收到空payload，API ID={api_id}，跳过解析")
                return None
                
            # 使用新的ProtocolHandler解析
            return ProtocolHandler.parse_payload(api_id, payload)
        except ProtocolParseError as e:
            # 处理已知的错误情况
            if f"Unknown API ID: {api_id}" in str(e):
                if api_id in range(0, 16):  # 输入类型API ID (0-15)，这些通常是从PC发送到设备的
                    # 输入类型的API ID不需要在接收线程中解析，仅记录调试信息
                    logger.debug(f"接收到输入类型API ID: {api_id}")
                    return None
                else:
                    logger.warning(f"未知的API ID: {api_id}")
                    return None
            else:
                logger.error(f"解析Payload失败 (ID={api_id}): {e}")
                return None
        except ValueError as e:
            logger.error(f"解析Payload失败 (ID={api_id}): {e}")
            return None
        except Exception as e:
            logger.error(f"解析Payload失败 (ID={api_id}): {e}")
            return None


# ============================================================================
# 大恒相机采集线程
# ============================================================================

class DahengCameraThread(QThread):
    """
    大恒相机采集线程
    参考说明书: 2.2.4 采集控制, 3.3.7 RawImage 接口
    """
    image_received = pyqtSignal(QImage)  # 发送转换后的图像给UI
    error_occurred = pyqtSignal(str)     # 发送错误信息

    def __init__(self, device_index=1):
        super().__init__()
        self.device_index = device_index
        self.is_running = False
        self.cam = None
        self.device_manager = None
        
        # 采集相关状态
        self.phase = AcquisitionPhase.IDLE
        self.save_base_dir = ""
        self.current_angle_idx = 0
        self.current_angle = 0.0
        self.current_image_idx = 0
        
        # 信号：用于通知主程序一个角度的采集完成
        self.angle_completed = pyqtSignal(float, int)
        
        # 信号：用于通知主程序采集阶段变化
        self.phase_changed = pyqtSignal(AcquisitionPhase)
        
    def set_phase(self, phase):
        """设置当前采集阶段"""
        self.phase = phase
        self.phase_changed.emit(phase)
        logger.info(f"相机线程切换到采集阶段: {phase}")
    
    def set_save_base_dir(self, base_dir):
        """设置图像保存基础目录"""
        self.save_base_dir = base_dir
        logger.info(f"相机线程设置保存目录: {base_dir}")
    
    def set_current_angle(self, angle, angle_idx):
        """设置当前角度"""
        self.current_angle = angle
        self.current_angle_idx = angle_idx
        self.current_image_idx = 0  # 重置当前角度的图像索引

    def __enter__(self):
        """支持上下文管理器协议"""
        if not DAHENG_AVAILABLE:
            raise CameraConnectionError("未安装 gxipy 库")
        
        self.device_manager = gx.DeviceManager()
        dev_num, dev_info_list = self.device_manager.update_device_list()
        
        if dev_num == 0:
            raise CameraConnectionError("未发现相机设备")

        logger.info(f"发现 {dev_num} 台相机设备")
        
        # 根据索引打开设备 (索引从1开始)
        real_index = self.device_index
        if real_index > dev_num:
            real_index = 1  # 默认回退到第一个
        
        logger.info(f"尝试打开相机索引: {real_index}")
        
        try:
            # 尝试打开相机
            self.cam = self.device_manager.open_device_by_index(real_index)
            logger.info(f"成功打开相机索引: {real_index}")
        except Exception as open_e:
            logger.error(f"直接打开相机失败，尝试关闭其他可能占用的程序: {open_e}")
            # 尝试使用序列号打开相机，有时候更可靠
            try:
                if real_index <= len(dev_info_list):
                    dev_info = dev_info_list[real_index - 1]
                    if 'sn' in dev_info:
                        sn = dev_info['sn']
                        logger.info(f"尝试使用序列号打开相机: {sn}")
                        self.cam = self.device_manager.open_device_by_sn(sn)
                        logger.info(f"成功使用序列号打开相机: {sn}")
                    else:
                        raise Exception("设备信息中没有序列号")
                else:
                    raise Exception("索引超出设备列表范围")
            except Exception as sn_e:
                logger.error(f"使用序列号打开相机也失败: {sn_e}")
                raise CameraConnectionError(f"打开相机失败: 请确保没有其他程序占用相机，错误: {open_e}") from sn_e
        
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """支持上下文管理器协议"""
        self.stop_device()
        return False

    @contextmanager
    def streaming(self):
        """流控制上下文管理器"""
        try:
            self.cam.stream_on()
            logger.info("相机流已开启")
            yield self
        finally:
            try:
                self.cam.stream_off()
                logger.info("相机流已关闭")
            except Exception as e:
                logger.error(f"停止相机流失败: {e}")

    def run(self):
        if not DAHENG_AVAILABLE:
            self.error_occurred.emit("未安装 gxipy 库")
            return

        try:
            self.device_manager = gx.DeviceManager()
            dev_num, dev_info_list = self.device_manager.update_device_list()
            
            if dev_num == 0:
                self.error_occurred.emit("未发现相机设备")
                return

            logger.info(f"发现 {dev_num} 台相机设备")
            
            # 根据索引打开设备 (索引从1开始)
            real_index = self.device_index
            if real_index > dev_num:
                real_index = 1  # 默认回退到第一个
            
            logger.info(f"尝试打开相机索引: {real_index}")
            
            try:
                # 尝试打开相机
                self.cam = self.device_manager.open_device_by_index(real_index)
                logger.info(f"成功打开相机索引: {real_index}")
            except Exception as open_e:
                logger.error(f"直接打开相机失败，尝试关闭其他可能占用的程序: {open_e}")
                # 尝试使用序列号打开相机，有时候更可靠
                try:
                    if real_index <= len(dev_info_list):
                        dev_info = dev_info_list[real_index - 1]
                        if 'sn' in dev_info:
                            sn = dev_info['sn']
                            logger.info(f"尝试使用序列号打开相机: {sn}")
                            self.cam = self.device_manager.open_device_by_sn(sn)
                            logger.info(f"成功使用序列号打开相机: {sn}")
                        else:
                            raise Exception("设备信息中没有序列号")
                    else:
                        raise Exception("索引超出设备列表范围")
                except Exception as sn_e:
                    logger.error(f"使用序列号打开相机也失败: {sn_e}")
                    self.error_occurred.emit(f"打开相机失败: 请确保没有其他程序占用相机，错误: {open_e}")
                    return
            
            # 设置相机参数，确保以彩色模式工作
            try:
                # 尝试设置像素格式为彩色格式
                pixel_formats = [
                    gx.GxPixelFormatEntry.RGB8,
                    gx.GxPixelFormatEntry.BAYER_RG8,
                    gx.GxPixelFormatEntry.BAYER_GR8,
                    gx.GxPixelFormatEntry.BAYER_GB8,
                    gx.GxPixelFormatEntry.BAYER_BG8
                ]
                
                for pixel_format in pixel_formats:
                    try:
                        self.cam.PixelFormat.set(pixel_format)
                        logger.info(f"成功设置像素格式为: {pixel_format}")
                        break
                    except Exception as pf_e:
                        logger.debug(f"尝试设置像素格式 {pixel_format} 失败: {pf_e}")
                
                # 设置曝光时间和增益
                if hasattr(self.cam, "ExposureTime"):
                    # 获取相机支持的曝光时间范围
                    min_exposure = 1.0
                    max_exposure = 1000000.0  # 默认合理范围：1us 到 1s
                    exposure_set_success = False
                    
                    try:
                        # 尝试获取曝光时间范围，使用多种方式
                        if hasattr(self.cam.ExposureTime, "get_range"):
                            min_exposure, max_exposure = self.cam.ExposureTime.get_range()
                            logger.info(f"使用 get_range() 获取的曝光时间范围: {min_exposure}us - {max_exposure}us")
                        elif hasattr(self.cam.ExposureTime, "get_min") and hasattr(self.cam.ExposureTime, "get_max"):
                            min_exposure = self.cam.ExposureTime.get_min()
                            max_exposure = self.cam.ExposureTime.get_max()
                            logger.info(f"使用 get_min()/get_max() 获取的曝光时间范围: {min_exposure}us - {max_exposure}us")
                        else:
                            logger.warning("无法获取曝光时间范围，使用默认范围")
                    except Exception as range_e:
                        logger.warning(f"获取曝光时间范围时出错: {range_e}，使用默认范围")
                    
                    # 检查获取到的范围是否合理
                    if max_exposure - min_exposure < 10.0 or max_exposure < 100.0:
                        # 范围不合理，使用默认值
                        min_exposure = 1.0
                        max_exposure = 1000000.0
                        logger.warning(f"相机报告的曝光时间范围不合理，使用默认范围: {min_exposure}us - {max_exposure}us")
                    
                    # 尝试设置曝光时间，使用合理的默认值
                    default_exposure = 100  # 100us (降低默认曝光时间，避免过曝)
                    clamped_exposure = max(min(default_exposure, max_exposure), min_exposure)
                    
                    if clamped_exposure != default_exposure:
                        logger.warning(f"默认曝光时间 {default_exposure}us 超出相机允许范围，已调整为 {clamped_exposure}us")
                    
                    try:
                        self.cam.ExposureTime.set(clamped_exposure)
                        logger.info(f"曝光时间设置为: {clamped_exposure}us")
                        exposure_set_success = True
                    except Exception as set_e:
                        logger.warning(f"设置曝光时间时出错: {set_e}")
                        
                        # 尝试使用相机可能支持的最小和最大值
                        try_values = [min_exposure, max_exposure, 1000.0, 10000.0, 100.0]
                        for try_exp in try_values:
                            try:
                                self.cam.ExposureTime.set(try_exp)
                                logger.info(f"尝试使用备选曝光时间: {try_exp}us 成功")
                                exposure_set_success = True
                                break
                            except Exception as try_e:
                                logger.debug(f"尝试曝光时间 {try_exp}us 失败: {try_e}")
                    
                    if not exposure_set_success:
                        logger.error("所有曝光时间设置尝试都失败，相机可能无法正常工作")
                    
                if hasattr(self.cam, "Gain"):
                    self.cam.Gain.set(0)  # 0dB
                    logger.info("增益设置为: 0dB")
                    
            except Exception as param_e:
                logger.warning(f"设置相机参数时出现警告: {param_e}")
            
            # 开始采集流
            # 参考说明书 3.3.2.3 stream_on
            self.cam.stream_on()
            self.is_running = True
            
            logger.info(f"相机 [{real_index}] 开始采集")
            
            while self.is_running:
                # 获取图像 (参考说明书 3.3.4.2 get_image)
                # 默认超时 1000ms
                raw_image = self.cam.data_stream[0].get_image()
                
                if raw_image is None:
                    continue

                if raw_image.get_status() == gx.GxFrameStatusList.SUCCESS:
                    numpy_image = None
                    
                    # 获取图像像素格式
                    pixel_format = raw_image.get_pixel_format()
                    logger.debug(f"图像像素格式: {pixel_format}")
                    
                    # 直接获取numpy数组，不使用ImageFormatConvert
                    try:
                        numpy_image = raw_image.get_numpy_array()
                    except Exception as array_e:
                        logger.error(f"获取numpy数组失败: {array_e}")
                        continue
                    
                    if numpy_image is None:
                        continue
                    
                    # 转换为 QImage 用于显示
                    q_image = self.numpy_to_qimage(numpy_image)
                    if q_image:
                        self.image_received.emit(q_image)
                    
                    # 触发拍照前的状态检查
                    if self.phase == AcquisitionPhase.WAIT_REMOVE_WATER:
                        logger.warning("当前处于等待移除水模状态，禁止触发相机")
                        continue
                    
                    # 根据当前采集阶段保存图像
                    if self.phase in [AcquisitionPhase.PASS1_WITH_WATER, AcquisitionPhase.PASS2_NO_WATER]:
                        # 确保图像数据类型是uint16
                        if numpy_image.dtype != np.uint16:
                            logger.error(f"图像数据类型不是uint16，当前类型: {numpy_image.dtype}，无法保存原始16-bit图像")
                            continue
                        
                        # 确定保存目录
                        if self.phase == AcquisitionPhase.PASS1_WITH_WATER:
                            save_folder = os.path.join(self.save_base_dir, "pass1_with_water")
                        else:
                            save_folder = os.path.join(self.save_base_dir, "pass2_no_water")
                        
                        # 保存16-bit原始BMP图像
                        save_raw_16bit_bmp(
                            numpy_image,  # 直接使用raw_image.get_numpy_array()的结果，不做任何修改
                            save_folder,
                            self.current_angle_idx,
                            self.current_angle,
                            self.current_image_idx
                        )
                        
                        # 更新图像索引
                        self.current_image_idx += 1
                else:
                    # 残帧处理，忽略或记录日志
                    logger.debug(f"残帧，状态: {raw_image.get_status()}")
                    pass

        except Exception as e:
            logger.error(f"相机采集异常: {e}")
            self.error_occurred.emit(f"采集错误: {str(e)}")
        finally:
            self.stop_device()

    def numpy_to_qimage(self, array):
        """将 numpy 数组转换为 QImage"""
        try:
            height, width = array.shape[:2]
            
            # 判断是灰度图还是彩色图
            if array.ndim == 2:
                # 灰度图 (Mono8 或 Bayer 格式)
                # 检查是否需要调整图像亮度/对比度
                # 计算图像的平均亮度
                mean_brightness = array.mean()
                logger.debug(f"图像平均亮度: {mean_brightness}")
                
                # 如果图像太亮，降低亮度（调整曝光）
                if mean_brightness > 200:  # 阈值可调整
                    # 降低亮度：可以通过缩放像素值实现
                    # 使用对比度调整公式：new_value = (old_value - 128) * contrast + 128
                    # 这里使用较低的对比度来降低整体亮度
                    contrast = 0.5  # 降低对比度
                    adjusted_array = ((array.astype(float) - 128) * contrast + 128).clip(0, 255).astype(array.dtype)
                    logger.debug(f"图像过亮，已降低亮度，新平均亮度: {adjusted_array.mean()}")
                    array = adjusted_array
                
                bytes_per_line = width
                # 必须 copy 数据，否则 QImage 指向的内存可能会被释放
                return QImage(array.data.tobytes(), width, height, bytes_per_line, QImage.Format_Grayscale8).copy()
            
            elif array.ndim == 3:
                # 彩色图 (RGB)
                if array.shape[2] == 3:
                    # 检查彩色图像亮度
                    mean_brightness = array.mean()
                    logger.debug(f"彩色图像平均亮度: {mean_brightness}")
                    
                    # 如果图像太亮，降低亮度
                    if mean_brightness > 200:
                        contrast = 0.5
                        adjusted_array = ((array.astype(float) - 128) * contrast + 128).clip(0, 255).astype(array.dtype)
                        logger.debug(f"彩色图像过亮，已降低亮度，新平均亮度: {adjusted_array.mean()}")
                        array = adjusted_array
                    
                    bytes_per_line = 3 * width
                    return QImage(array.data.tobytes(), width, height, bytes_per_line, QImage.Format_RGB888).copy()
            
            return None
        except Exception as e:
            logger.error(f"图像转换失败: {e}")
            return None

    def stop(self):
        """停止线程标志位"""
        self.is_running = False
    
    def set_exposure_time(self, exposure_time):
        """设置曝光时间（单位：微秒）"""
        if self.cam and self.is_running:
            try:
                # 获取相机曝光时间的实际范围
                min_exposure = 1.0
                max_exposure = 1000000.0  # 默认合理范围：1us 到 1s
                
                try:
                    if hasattr(self.cam.ExposureTime, "get_min") and hasattr(self.cam.ExposureTime, "get_max"):
                        min_exposure = self.cam.ExposureTime.get_min()
                        max_exposure = self.cam.ExposureTime.get_max()
                        
                        # 检查获取到的范围是否合理
                        if max_exposure - min_exposure < 10.0 or max_exposure < 100.0:
                            # 范围不合理，使用默认值
                            min_exposure = 1.0
                            max_exposure = 1000000.0
                            logger.warning(f"相机报告的曝光时间范围不合理，使用默认范围: {min_exposure}us - {max_exposure}us")
                except Exception as range_e:
                    logger.warning(f"获取曝光时间范围时出错: {range_e}，使用默认范围")
                
                # 确保设置的曝光时间在允许范围内
                exposure_time_clamped = max(min_exposure, min(max_exposure, exposure_time))
                
                if exposure_time_clamped != exposure_time:
                    logger.warning(f"曝光时间超出范围 [{min_exposure}, {max_exposure}], 已自动调整为: {exposure_time_clamped}")
                
                self.cam.ExposureTime.set(exposure_time_clamped)
                logger.info(f"成功设置曝光时间: {exposure_time_clamped} 微秒")
                return True
            except Exception as e:
                logger.error(f"设置曝光时间失败: {e}")
                return False
        return False
    
    def set_gain(self, gain):
        """设置增益（单位：dB）"""
        if self.cam and self.is_running:
            try:
                self.cam.Gain.set(gain)
                logger.info(f"成功设置增益: {gain} dB")
                return True
            except Exception as e:
                logger.error(f"设置增益失败: {e}")
                return False
        return False
    
    def set_trigger_mode(self, mode):
        """
        设置触发模式 (修正版：带流状态保护 + 硬件引脚配置)
        mode: 0-自由运行, 1-外部触发, 2-软件触发
        """
        if not self.cam:
            return False
            
        try:
            # --- 1. 流状态保护逻辑 ---
            # 记录当前是否正在运行，如果正在运行，必须先停止！
            was_running = False
            if self.is_running:
                self.cam.stream_off()
                was_running = True
                logger.info("临时停止采集以修改触发模式...")
                # 稍微等待一点缓冲时间
                time.sleep(0.1)

            # --- 2. 显式设置触发选择器 (防止配置到错误的触发器上) ---
            if hasattr(self.cam, "TriggerSelector"):
                self.cam.TriggerSelector.set(gx.GxTriggerSelectorEntry.FRAME_START)

            # --- 3. 根据模式配置参数 ---
            if mode == 0:  # 自由运行 (连续采集)
                self.cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
                logger.info("设置触发模式: 自由运行")
                
            elif mode == 1:  # 外部触发 (LINE0)
                self.cam.TriggerMode.set(gx.GxSwitchEntry.ON)
                self.cam.TriggerSource.set(gx.GxTriggerSourceEntry.LINE0)
                self.cam.TriggerActivation.set(gx.GxTriggerActivationEntry.RISING_EDGE)
                
                # [新增关键配置] 确保 Line0 是输入模式
                if hasattr(self.cam, "LineSelector"):
                    self.cam.LineSelector.set(gx.GxLineSelectorEntry.LINE0)
                    if hasattr(self.cam, "LineMode"):
                        self.cam.LineMode.set(gx.GxLineModeEntry.INPUT)
                
                # [可选] 设置触发滤波 (例如 10.0 微秒，具体单位需参考具体型号说明书，通常是us)
                # if hasattr(self.cam, "TriggerFilterRaisingEdge"):
                #     self.cam.TriggerFilterRaisingEdge.set(10.0)
                
                logger.info("设置触发模式: 外部触发 (Line0 RisingEdge, Input Mode)")
                
            elif mode == 2:  # 软件触发
                self.cam.TriggerMode.set(gx.GxSwitchEntry.ON)
                self.cam.TriggerSource.set(gx.GxTriggerSourceEntry.SOFTWARE)
                logger.info("设置触发模式: 软件触发")

            # --- 4. 恢复采集状态 ---
            if was_running:
                self.cam.stream_on()
                logger.info("参数修改完成，已恢复采集")
                
            return True
            
        except Exception as e:
            logger.error(f"设置触发模式失败: {e}")
            # 如果出错且之前是运行的，尝试恢复流，避免相机卡死
            if was_running:
                try: 
                    self.cam.stream_on()
                except: 
                    pass
            return False
    
    def send_software_trigger(self):
        """发送软件触发信号"""
        if self.cam and self.is_running:
            try:
                self.cam.TriggerSoftware.send_command()
                logger.info("成功发送软件触发信号")
                return True
            except Exception as e:
                logger.error(f"发送软件触发信号失败: {e}")
                return False
        return False

    def stop_device(self):
        """关闭设备资源"""
        logger.info("开始释放相机资源...")
        if self.cam:
            try:
                # 先停止采集流
                logger.info("尝试停止采集流...")
                self.cam.stream_off()
                logger.info("采集流已停止")
            except Exception as stream_e:
                logger.error(f"停止采集流失败: {stream_e}")
            
            try:
                # 再关闭设备
                logger.info("尝试关闭相机设备...")
                self.cam.close_device()
                logger.info("相机设备已关闭")
            except Exception as close_e:
                logger.error(f"关闭相机设备失败: {close_e}")
            
            # 最后置空相机对象
            self.cam = None
        
        if self.device_manager:
            self.device_manager = None
        
        self.is_running = False
        logger.info("相机资源释放完成")


# ============================================================================
# 虚拟相机线程 - 用于无硬件调试
# ============================================================================

class MockCameraThread(QThread):
    """
    虚拟相机线程：用于无硬件调试
    生成模拟的 16-bit 图像数据
    """
    image_received = pyqtSignal(QImage)
    error_occurred = pyqtSignal(str)
    
    # 必须保留的信号，用于主逻辑
    angle_completed = pyqtSignal(float, int)
    phase_changed = pyqtSignal(AcquisitionPhase)

    def __init__(self, device_index=1):
        super().__init__()
        self.is_running = False
        self.trigger_mode = 0  # 0:自由, 1:外, 2:软
        self.exposure_time = 1000
        self.gain = 0
        
        # 状态机相关
        self.phase = AcquisitionPhase.IDLE
        self.save_base_dir = ""
        self.current_angle_idx = 0
        self.current_angle = 0.0
        self.current_image_idx = 0

    def run(self):
        self.is_running = True
        logger.info("=== 虚拟相机已启动 (模拟模式) ===")
        
        frame_count = 0
        
        while self.is_running:
            # 模拟相机帧率，约 20fps
            time.sleep(0.05)
            
            # 如果是软触发或外触发模式，不自动生成图像，等待 trigger 信号
            if self.trigger_mode != 0:
                continue

            self._generate_and_emit_frame(frame_count)
            frame_count += 1

    def _generate_and_emit_frame(self, seed):
        """生成一帧模拟图像 (16-bit)"""
        import numpy as np
        
        # 生成 512x512 的渐变 + 随机噪声图像
        width, height = 512, 512
        x = np.linspace(0, 65535, width, dtype=np.uint16)
        y = np.linspace(0, 65535, height, dtype=np.uint16)
        xv, yv = np.meshgrid(x, y)
        
        # 这是一个随时间移动的图案
        offset = (seed * 1000) % 65535
        base_img = (xv + yv + offset).astype(np.uint16)
        
        # 转换为 QImage (为了显示，转为 8-bit)
        display_img = (base_img // 256).astype(np.uint8)
        q_img = QImage(display_img.data, width, height, width, QImage.Format_Grayscale8).copy()
        
        self.image_received.emit(q_img)
        
        # === 核心逻辑测试：保存图像 ===
        # 只有在采集状态下才保存
        if self.phase in [AcquisitionPhase.PASS1_WITH_WATER, AcquisitionPhase.PASS2_NO_WATER]:
            if self.phase == AcquisitionPhase.PASS1_WITH_WATER:
                save_folder = os.path.join(self.save_base_dir, "pass1_with_water")
            else:
                save_folder = os.path.join(self.save_base_dir, "pass2_no_water")
            
 
            save_raw_16bit_bmp(
                base_img, # 传入 16-bit 原始数据
                save_folder,
                self.current_angle_idx,
                self.current_angle,
                self.current_image_idx
            )
            logger.info(f"[模拟] 保存图像: AngleIdx={self.current_angle_idx}, ImgIdx={self.current_image_idx}")
            self.current_image_idx += 1

    # === 模拟 API 接口 ===
    
    def set_trigger_mode(self, mode):
        self.trigger_mode = mode
        logger.info(f"[模拟相机] 设置触发模式: {mode}")
        return True

    def send_software_trigger(self):
        """模拟收到软件触发指令"""
        logger.info("[模拟相机] 收到软件触发信号!")
        # 立即生成一帧
        self._generate_and_emit_frame(self.current_image_idx)
        return True

    def set_exposure_time(self, val): return True
    def set_gain(self, val): return True
    def stop(self): self.is_running = False
    
    # 状态机相关接口
    def set_phase(self, phase):
        self.phase = phase
        self.phase_changed.emit(phase)
    
    def set_save_base_dir(self, d): self.save_base_dir = d
    def set_current_angle(self, a, i):
        self.current_angle = a
        self.current_angle_idx = i
        self.current_image_idx = 0


# ============================================================================
# TCP通信控制器 (完整双向通信)
# ============================================================================

# ============================================================================
# Model层 - 相机状态与业务逻辑
# ============================================================================

@dataclass
class CameraState:
    """相机状态"""
    connected: bool = False
    ready: bool = False
    rotating: bool = False
    light_on: bool = False
    resetting: bool = False
    actual_photos: int = 0
    current_angle: float = 0.0
    params_synced: bool = False

@dataclass
class AcquisitionParams:
    """采集参数"""
    motor_freq: float = 200.0
    each_angle_photo: int = 5
    rotation_angle: int = 10
    e_pulse_freq: float = 1.0
    e_pulse_width: float = 4.0
    photo_interval_step: int = 100
    rotation_direction: bool = False
    camera_delay: float = 999999.0
    camera_width: float = 20.0
    
    def validate(self):
        """验证参数"""
        if self.motor_freq <= 0:
            raise ValidationError("电机频率必须大于0")
        if self.each_angle_photo <= 0:
            raise ValidationError("每角张数必须大于0")
        if not (0 < self.rotation_angle <= 360):
            raise ValidationError("旋转角度必须在0-360之间")
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'motor_freq': self.motor_freq,
            'each_angle_photo': self.each_angle_photo,
            'rotation_angle': self.rotation_angle,
            'e_pulse_freq': self.e_pulse_freq,
            'e_pulse_width': self.e_pulse_width,
            'photo_interval_step': self.photo_interval_step,
            'rotation_direction': self.rotation_direction,
            'camera_delay': self.camera_delay,
            'camera_width': self.camera_width
        }

class CameraModel:
    """相机业务逻辑"""
    
    def __init__(self):
        self.controller = STMCameraController()
        self.state = CameraState()
    
    def connect(self, host: str, port: int) -> bool:
        """连接到相机控制器"""
        try:
            self.controller.host = host
            self.controller.port = port
            if self.controller.connect():
                self.state.connected = True
                return True
            return False
        except Exception as e:
            logger.error(f"连接失败: {e}")
            return False
    
    def disconnect(self) -> bool:
        """断开连接"""
        try:
            self.controller.disconnect()
            self.state.connected = False
            return True
        except Exception as e:
            logger.error(f"断开连接失败: {e}")
            return False
    
    def start_acquisition(self, params: AcquisitionParams) -> bool:
        """开始采集"""
        try:
            params.validate()
            return self.controller.start_acquisition_sequence(params.to_dict())
        except Exception as e:
            logger.error(f"开始采集失败: {e}")
            return False
    
    def stop_acquisition(self) -> bool:
        """停止采集"""
        try:
            return self.controller.stop_acquisition_sequence()
        except Exception as e:
            logger.error(f"停止采集失败: {e}")
            return False
    
    def send_parameters(self, params: AcquisitionParams) -> bool:
        """发送参数"""
        try:
            params.validate()
            return self.controller.send_parameters_only(params.to_dict())
        except Exception as e:
            logger.error(f"发送参数失败: {e}")
            return False

# ============================================================================
# Presenter/ViewModel层 - 相机展示逻辑
# ============================================================================

class CameraPresenter:
    """相机展示逻辑"""
    
    def __init__(self, model: CameraModel, view: 'CameraView'):
        self.model = model
        self.view = view
        self._setup_connections()
    
    def _setup_connections(self):
        """连接信号槽"""
        # 这些信号需要在View类中定义
        pass
    
    def on_connect(self):
        """处理连接按钮点击"""
        host, port = self.view.get_connection_params()
        if self.model.connect(host, port):
            self.view.show_success("连接成功")
            self.view.enable_controls(True)
        else:
            self.view.show_error("连接失败")
    
    def on_disconnect(self):
        """处理断开连接按钮点击"""
        if self.model.disconnect():
            self.view.show_success("断开连接成功")
            self.view.enable_controls(False)
        else:
            self.view.show_error("断开连接失败")
    
    def on_send_params(self):
        """处理发送参数按钮点击"""
        params = self.view.get_acquisition_params()
        if self.model.send_parameters(params):
            self.view.show_success("参数发送成功")
            self.view.enable_start_button(True)
        else:
            self.view.show_error("参数发送失败")
    
    def on_start_acquisition(self):
        """处理开始采集按钮点击"""
        params = self.view.get_acquisition_params()
        if self.model.start_acquisition(params):
            self.view.show_success("采集开始")
        else:
            self.view.show_error("采集开始失败")
    
    def on_stop_acquisition(self):
        """处理停止采集按钮点击"""
        if self.model.stop_acquisition():
            self.view.show_success("采集停止")
        else:
            self.view.show_error("采集停止失败")

# ============================================================================
# TCP通信控制器 (完整双向通信)
# ============================================================================

class STMCameraController:
    """
    基于 NI STM 二进制协议的相机控制器
    协议格式 (Big Endian):
    | Length (4 Bytes) | ID (2 Bytes) | Value (N Bytes) |
    """
    
    def __init__(self, host: str = "192.168.2.10", port: int = 8888):
        self.host = host
        self.port = port
        self.socket: Optional[socket.socket] = None
        self.connected = False
        self.timeout = 3.0
        self.send_timeout = 2.0
        self.receive_thread: Optional[TCPReceiveThread] = None
        
        # 相机视图引用，用于控制相机
        self.camera_viewer = None

    def connect(self) -> bool:
        """建立 TCP 连接"""
        self.disconnect()
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(self.timeout)
            
            # 开启 TCP KeepAlive
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            if hasattr(socket, 'TCP_KEEPIDLE'):
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 10)
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 3)
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
            
            self.socket.connect((self.host, self.port))
            self.socket.settimeout(None)
            self.connected = True
            logger.info(f"成功连接到 LabVIEW 服务器: {self.host}:{self.port}")
            return True
            
        except (socket.timeout, ConnectionRefusedError, OSError) as e:
            logger.error(f"连接服务器失败 ({self.host}:{self.port}): {e}")
            self.disconnect()
            return False
        except Exception as e:
            logger.error(f"连接服务器时发生未知错误 ({self.host}:{self.port}): {e}")
            self.disconnect()
            return False
    
    def disconnect(self):
        """安全断开连接"""
        # 停止接收线程
        if self.receive_thread and self.receive_thread.isRunning():
            self.receive_thread.stop()
            self.receive_thread.wait(2000)
            self.receive_thread = None
        
        # 关闭socket
        if self.socket:
            try:
                self.socket.shutdown(socket.SHUT_RDWR)
                self.socket.close()
            except:
                pass
            self.socket = None
        self.connected = False
        logger.info("TCP 连接已断开")
    
    def start_receive_thread(self, data_callback, connection_lost_callback):
        """启动接收线程"""
        if not self.socket or not self.connected:
            return False
        
        if self.receive_thread and self.receive_thread.isRunning():
            return True  # 已经在运行
        
        try:
            self.receive_thread = TCPReceiveThread(self.socket)
            self.receive_thread.data_received.connect(data_callback)
            self.receive_thread.connection_lost.connect(connection_lost_callback)
            self.receive_thread.start()
            logger.info("接收线程已启动")
            return True
        except Exception as e:
            logger.error(f"启动接收线程失败: {e}")
            return False
    
    def _send_raw(self, data: bytes) -> bool:
        """底层发送函数"""
        if not self.socket:
            logger.error("发送数据失败: 未建立TCP连接")
            return False
        
        # 记录发送的数据
        try:
            # 尝试解码数据进行显示（对于调试）
            # 使用列表存储十六进制字符串，提高性能
            hex_parts = [f"0x{b:02x}" for b in data]
            data_str = "HEX: " + ", ".join(hex_parts)
            # 记录到全局日志系统
            logger.debug(f"发送数据: {data_str}")
            # 如果有状态更新回调，也发送通知
            if hasattr(self, 'status_callback') and self.status_callback:
                self.status_callback(f"发送数据: {data_str}")
        except Exception as log_e:
            logger.error(f"记录发送数据失败: {log_e}")
        
        try:
            self.socket.settimeout(self.send_timeout)
            self.socket.sendall(data)
            return True
        except socket.timeout:
            logger.warning(f"发送数据超时 ({self.send_timeout}s)，尝试重连...")
            if hasattr(self, 'status_callback') and self.status_callback:
                self.status_callback(f"发送数据超时，尝试重连...")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as e:
            logger.warning(f"连接异常: {e}，尝试重连...")
            if hasattr(self, 'status_callback') and self.status_callback:
                self.status_callback(f"连接异常，尝试重连...")
        except OSError as e:
            logger.error(f"发送数据时发生系统错误: {e}")
            if hasattr(self, 'status_callback') and self.status_callback:
                self.status_callback(f"发送系统错误: {e}")
            self.disconnect()
            return False
        except Exception as e:
            logger.error(f"发送未知错误: {e}")
            if hasattr(self, 'status_callback') and self.status_callback:
                self.status_callback(f"发送未知错误: {e}")
            self.disconnect()
            return False
        
        # 尝试重连
        if self.connect():
            try:
                self.socket.sendall(data)
                return True
            except Exception as retry_e:
                logger.error(f"重连后发送仍失败: {retry_e}")
                if hasattr(self, 'status_callback') and self.status_callback:
                    self.status_callback(f"重连后发送仍失败: {retry_e}")
        else:
            logger.error("重连失败")
            if hasattr(self, 'status_callback') and self.status_callback:
                self.status_callback("重连失败")
        return False

    def send_command(self, api_id: int, value: Union[bool, int, float]) -> bool:
        """
        封装并发送指令
        协议: Length(4B) + ID(2B) + Payload(Var)
        """
        try:
            payload = b""
            
            # 1. 构建 Payload
            if isinstance(value, bool):
                payload = struct.pack('!?', value)  # 1 byte
            elif isinstance(value, (int, float)):
                payload = struct.pack('!f', float(value))  # 4 bytes, float32
            else:
                logger.error(f"不支持的数据类型: {type(value)}")
                return False
            
            # 2. 计算总长度: ID(2字节) + Payload长度
            msg_len = 2 + len(payload)
            
            # 3. 打包 Header (Length + ID)
            header = struct.pack('!IH', msg_len, api_id)
            
            # 4. 组合完整报文
            full_packet = header + payload
            
            # 调试日志
            hex_str = ' '.join(f'{b:02X}' for b in full_packet)
            logger.debug(f"发送指令 [ID={api_id}]: {hex_str}")
            
            return self._send_raw(full_packet)
            
        except Exception as e:
            logger.error(f"指令打包失败: {e}")
            return False

    # --- 具体业务指令封装 ---

    def set_light_switch(self, on: bool) -> bool:
        return self.send_command(CameraAPI.SET_LIGHT_SWITCH.value, on)
    
    def set_pulse_freq(self, freq: float) -> bool:
        return self.send_command(CameraAPI.PULSE_FREQ.value, freq)
    
    def set_pulse_width(self, width: float) -> bool:
        return self.send_command(CameraAPI.PULSE_WIDTH.value, width)
    
    def set_pulse_enable(self, enable: bool) -> bool:
        return self.send_command(CameraAPI.ENABLE_PULSE.value, enable)
    
    def set_motor_freq(self, freq: float) -> bool:
        return self.send_command(CameraAPI.MOTOR_FREQ.value, freq)
    
    def set_photo_interval_steps(self, steps: int) -> bool:
        return self.send_command(CameraAPI.PHOTO_INTERVAL_STEPS.value, float(steps))
    
    def set_motor_enable(self, enable: bool) -> bool:
        return self.send_command(CameraAPI.ENABLE_MOTOR_ROTATION.value, enable)
    
    def set_camera_trigger_delay(self, delay: float) -> bool:
        return self.send_command(CameraAPI.CAMERA_TRIGGER_DELAY.value, delay)
    
    def set_camera_trigger_width(self, width: float) -> bool:
        return self.send_command(CameraAPI.CAMERA_TRIGGER_WIDTH.value, width)
    
    def set_photos_per_angle(self, count: int) -> bool:
        return self.send_command(CameraAPI.PHOTOS_PER_ANGLE.value, float(count))
    
    def set_total_rotation_angle(self, angle: int) -> bool:
        return self.send_command(CameraAPI.TOTAL_ROTATION_ANGLE.value, float(angle))
    
    def set_rotation_direction(self, is_ccw: bool) -> bool:
        return self.send_command(CameraAPI.INITIAL_ROTATION_DIR.value, is_ccw)
    
    def set_multi_angle_enable(self, enable: bool) -> bool:
        return self.send_command(CameraAPI.ENABLE_MULTI_ANGLE.value, enable)
    
    def reset_platform(self) -> bool:
        return self.send_command(CameraAPI.RESET_PLATFORM_ANGLE.value, True)
    
    def stop_all(self) -> bool:
        return self.send_command(CameraAPI.STOP_ALL.value, True)

    def send_parameters_only(self, params: Dict) -> bool:
        """仅发送参数指令，不启动硬件"""
        try:
            logger.info("=== 开始发送采集参数 ===")
            
            # 仅发送参数指令，不发送使能指令
            param_setters = [
                (self.set_motor_freq, params.get('motor_freq', 200.0)),
                (self.set_photos_per_angle, params.get('each_angle_photo', 5)),
                (self.set_total_rotation_angle, params.get('rotation_angle', 10)),
                (self.set_pulse_freq, params.get('e_pulse_freq', 1.0)),
                (self.set_pulse_width, params.get('e_pulse_width', 4.0)),
                (self.set_photo_interval_steps, params.get('photo_interval_step', 100)),
                (self.set_rotation_direction, params.get('rotation_direction', False)),
                (self.set_camera_trigger_delay, params.get('camera_delay', 999999.0)),
                (self.set_camera_trigger_width, params.get('camera_width', 20.0))
            ]

            for func, val in param_setters:
                if not func(val):
                    logger.error(f"参数设置失败: {func.__name__}")
                    return False
                time.sleep(0.02)

            logger.info("=== 参数发送完成 ===")
            return True
            
        except Exception as e:
            logger.error(f"发送参数异常: {e}")
            return False
    
    def enable_hardware_sequence(self) -> bool:
        """仅发送使能指令序列，启动硬件"""
        try:
            logger.info("=== 开始启动硬件序列 ===")
            
            # 1. 启动电子束
            if not self.set_pulse_enable(True): 
                logger.error("启动电子束失败")
                return False
            time.sleep(0.2)
            
            # 2. 启动电机
            if not self.set_motor_enable(True):
                logger.error("启动电机失败，尝试关闭电子束")
                self.set_pulse_enable(False)
                return False
            time.sleep(0.2)
            
            # 3. 启动多角度采集
            if not self.set_multi_angle_enable(True):
                logger.error("启动多角度采集失败，尝试关闭电机和电子束")
                self.set_motor_enable(False)
                self.set_pulse_enable(False)
                return False
            
            logger.info("=== 硬件序列启动成功 ===")
            return True
            
        except Exception as e:
            logger.error(f"启动硬件序列异常: {e}")
            try: self.stop_acquisition_sequence()
            except: pass
            return False
    
    def start_acquisition_sequence(self, params: Dict) -> bool:
        """执行一键开始采集序列（兼容旧版本）"""
        try:
            # 先发送参数
            if not self.send_parameters_only(params):
                return False
            
            # 再启动硬件
            return self.enable_hardware_sequence()
            
        except Exception as e:
            logger.error(f"启动采集序列异常: {e}")
            try: self.stop_acquisition_sequence()
            except: pass
            return False

    def stop_acquisition_sequence(self) -> bool:
        """执行停止序列"""
        try:
            logger.info("=== 停止采集序列 ===")
            self.set_multi_angle_enable(False)
            time.sleep(0.1)
            self.set_motor_enable(False)
            time.sleep(0.1)
            self.set_pulse_enable(False)
            time.sleep(0.1)
            return True
        except Exception as e:
            logger.error(f"停止采集序列异常: {e}")
            return False


# ============================================================================
# UI面板：相机控制
# ============================================================================

class CameraControlPanel(QWidget):
    status_update = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        # 初始化配置管理器
        self.config = ConfigManager()
        self.config.load()
        
        self.stm_controller = STMCameraController()
        self.acquisition_running = False
        
        # 新增参数同步状态
        self.params_synced = False
        
        # 状态变量
        self.device_states = {
            'actual_photos': 0,
            'current_angle': 0.0,
            'is_ready': False,
            'is_rotating': False,
            'is_light_on': False,
            'is_light_off': True,
            'is_resetting': False
        }
        
        # 日志文件相关变量
        self.log_file_path = None
        self.log_to_file_enabled = False
        
        # 相机视图引用
        self.camera_viewer = None
        
        self.init_ui()
    
    def set_camera_viewer(self, viewer):
        """
        设置相机视图引用，用于控制相机
        
        参数:
            viewer: CameraImageViewer, 相机图像显示组件
        """
        self.camera_viewer = viewer
        logger.info("CameraControlPanel: 已设置相机视图引用")
        
    def init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)
        
        # 1. 通信设置区
        layout.addWidget(self.create_connection_group())
        
        # 2. 参数设置区
        layout.addWidget(self.create_parameter_group())
        
        # 3. 操作控制区
        layout.addWidget(self.create_control_group())
        
        # 4. 设备状态显示区 (新增)
        layout.addWidget(self.create_device_status_group())
        
        # 5. 状态日志区
        layout.addWidget(self.create_status_group())
        
        layout.addStretch()
        self.setLayout(layout)
        
    def create_connection_group(self):
        group = QGroupBox("TCP 通信设置")
        layout = QGridLayout()
        
        default_host = self.config.get('Network', 'Host', '192.168.2.10')
        default_port = self.config.get('Network', 'Port', 8888, int)
        
        self.host_edit = QLineEdit(default_host)
        self.port_spin = NoScrollSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(default_port)
        
        self.connect_btn = QPushButton("连接")
        self.connect_btn.clicked.connect(self.toggle_connection)
        self.connect_btn.setStyleSheet("background-color: #3498db;")
        
        self.conn_status_label = QLabel("未连接")
        self.conn_status_label.setStyleSheet("color: red; font-weight: bold;")
        
        layout.addWidget(QLabel("IP地址:"), 0, 0)
        layout.addWidget(self.host_edit, 0, 1)
        layout.addWidget(QLabel("端口号:"), 1, 0)
        layout.addWidget(self.port_spin, 1, 1)
        layout.addWidget(self.connect_btn, 0, 2, 2, 1)
        layout.addWidget(QLabel("状态:"), 2, 0)
        layout.addWidget(self.conn_status_label, 2, 1)
        
        group.setLayout(layout)
        return group
    
    def create_parameter_group(self):
        group = QGroupBox("采集参数配置")
        layout = QGridLayout()
        layout.setVerticalSpacing(6)
        layout.setHorizontalSpacing(8)
        
        cfg = self.config
        
        self.motor_freq_spin = self._make_dsp(cfg.get('Params', 'MotorFreq', 200.0, float), 0.01, 2000, " Hz")
        self.each_angle_photo_spin = self._make_sp(cfg.get('Params', 'PhotosPerAngle', 5, int), 1, 255)
        self.rotation_angle_spin = self._make_sp(cfg.get('Params', 'TotalAngle', 10, int), 1, 360, " °")
        self.e_pulse_freq_spin = self._make_dsp(cfg.get('Params', 'PulseFreq', 1.0, float), 0.01, 1000, " Hz")
        self.e_pulse_width_spin = self._make_dsp(cfg.get('Params', 'PulseWidth', 4.0, float), 0, 1000, " s")
        self.camera_delay_spin = self._make_dsp(cfg.get('Params', 'CamDelay', 999999.0, float), 0, 9999999, " s")
        self.camera_width_spin = self._make_dsp(cfg.get('Params', 'CamWidth', 20.0, float), 0, 1000, " s")
        self.photo_interval_step_spin = self._make_sp(cfg.get('Params', 'IntervalSteps', 100, int), 1, 65535)
        
        self.rotation_direction_combo = NoScrollComboBox()
        self.rotation_direction_combo.addItems(["0 (CW - 顺时针)", "1 (CCW - 逆时针)"])
        self.rotation_direction_combo.setCurrentIndex(cfg.get('Params', 'Direction', 0, int))
        
        widgets = [
            ("电机频率:", self.motor_freq_spin),
            ("每角张数:", self.each_angle_photo_spin),
            ("旋转角度:", self.rotation_angle_spin),
            ("脉冲频率:", self.e_pulse_freq_spin),
            ("脉冲宽度:", self.e_pulse_width_spin),
            ("相机延时:", self.camera_delay_spin),
            ("相机脉宽:", self.camera_width_spin),
            ("间隔步数:", self.photo_interval_step_spin),
            ("旋转方向:", self.rotation_direction_combo),
        ]
        
        for i, (label, widget) in enumerate(widgets):
            row = i // 2
            col = (i % 2) * 2
            layout.addWidget(QLabel(label), row, col)
            layout.addWidget(widget, row, col + 1)
            
        self.save_cfg_btn = QPushButton("保存当前参数到配置文件")
        self.save_cfg_btn.clicked.connect(self.save_parameters_to_config)
        layout.addWidget(self.save_cfg_btn, len(widgets)//2 + 1, 0, 1, 4)
        
        group.setLayout(layout)
        return group
    
    def _make_dsp(self, val, min_v, max_v, suffix=""):
        sb = NoScrollDoubleSpinBox()
        sb.setRange(min_v, max_v)
        sb.setValue(val)
        sb.setDecimals(3)
        sb.setSuffix(suffix)
        return sb

    def _make_sp(self, val, min_v, max_v, suffix=""):
        sb = NoScrollSpinBox()
        sb.setRange(min_v, max_v)
        sb.setValue(val)
        sb.setSuffix(suffix)
        return sb
    
    def create_control_group(self):
        group = QGroupBox("设备控制")
        layout = QGridLayout()
        
        # 1. 下发参数按钮
        self.btn_send_params = QPushButton("1. 下发参数")
        self.btn_send_params.setStyleSheet("background-color: #3498db; height: 30px;")
        self.btn_send_params.clicked.connect(self.send_parameters)
        self.btn_send_params.setEnabled(False)
        
        # 2. 确认启动按钮
        self.btn_start_run = QPushButton("2. 确认启动")
        self.btn_start_run.setStyleSheet("background-color: #27ae60; height: 30px;")
        self.btn_start_run.clicked.connect(self.confirm_start)
        self.btn_start_run.setEnabled(False)  # 初始不可用
        
        self.stop_acq_btn = QPushButton("停止采集")
        self.stop_acq_btn.setStyleSheet("background-color: #e74c3c; height: 30px;")
        self.stop_acq_btn.clicked.connect(self.stop_acquisition)
        self.stop_acq_btn.setEnabled(False)
        
        self.reset_btn = QPushButton("平台复位")
        self.reset_btn.clicked.connect(self.reset_platform)
        self.reset_btn.setEnabled(False)
        
        self.light_btn = QPushButton("光源开关")
        self.light_btn.setCheckable(True)
        self.light_btn.clicked.connect(self.toggle_light)
        self.light_btn.setEnabled(False)
        
        # 添加紧急停止按钮
        self.stop_all_btn = QPushButton("停止")
        self.stop_all_btn.setStyleSheet("background-color: #e74c3c; color: white; font-weight: bold;")
        self.stop_all_btn.clicked.connect(self.stop_all)
        self.stop_all_btn.setEnabled(False)
        
        layout.addWidget(self.btn_send_params, 0, 0)
        layout.addWidget(self.btn_start_run, 0, 1)
        layout.addWidget(self.stop_acq_btn, 0, 2)
        layout.addWidget(self.stop_all_btn, 1, 0)
        layout.addWidget(self.reset_btn, 1, 1)
        layout.addWidget(self.light_btn, 1, 2)
        
        group.setLayout(layout)
        return group
    
    def create_device_status_group(self):
        """创建设备状态显示区 (新增)"""
        group = QGroupBox("设备实时状态")
        layout = QGridLayout()
        layout.setVerticalSpacing(4)
        layout.setHorizontalSpacing(8)
        
        # 创建状态标签
        self.status_actual_photos = QLabel("0")
        self.status_actual_photos.setStyleSheet("font-weight: bold; color: #2c3e50;")
        
        self.status_current_angle = QLabel("0.0°")
        self.status_current_angle.setStyleSheet("font-weight: bold; color: #2c3e50;")
        
        self.status_is_ready = QLabel("●")
        self.status_is_ready.setStyleSheet("color: gray; font-size: 16px;")
        
        self.status_is_rotating = QLabel("●")
        self.status_is_rotating.setStyleSheet("color: gray; font-size: 16px;")
        
        self.status_is_light_on = QLabel("●")
        self.status_is_light_on.setStyleSheet("color: gray; font-size: 16px;")
        
        self.status_is_resetting = QLabel("●")
        self.status_is_resetting.setStyleSheet("color: gray; font-size: 16px;")
        
        # 新增参数同步状态
        self.status_params_synced = QLabel("●")
        self.status_params_synced.setStyleSheet("color: red; font-size: 16px;")
        self.status_params_text = QLabel("未同步")
        self.status_params_text.setStyleSheet("font-size: 10px; color: #2c3e50;")
        
        # 布局
        layout.addWidget(QLabel("实际每角张数:"), 0, 0)
        layout.addWidget(self.status_actual_photos, 0, 1)
        
        layout.addWidget(QLabel("当前平台角度:"), 0, 2)
        layout.addWidget(self.status_current_angle, 0, 3)
        
        layout.addWidget(QLabel("设备就绪:"), 1, 0)
        layout.addWidget(self.status_is_ready, 1, 1)
        
        layout.addWidget(QLabel("平台旋转中:"), 1, 2)
        layout.addWidget(self.status_is_rotating, 1, 3)
        
        layout.addWidget(QLabel("光源开启:"), 2, 0)
        layout.addWidget(self.status_is_light_on, 2, 1)
        
        layout.addWidget(QLabel("平台复位中:"), 2, 2)
        layout.addWidget(self.status_is_resetting, 2, 3)
        
        # 添加参数同步状态
        layout.addWidget(QLabel("参数同步:"), 3, 0)
        status_layout = QHBoxLayout()
        status_layout.addWidget(self.status_params_synced)
        status_layout.addWidget(self.status_params_text)
        status_layout.addStretch()
        layout.addLayout(status_layout, 3, 1, 1, 3)
        
        group.setLayout(layout)
        return group
    
    def create_status_group(self):
        group = QGroupBox("运行日志")
        main_layout = QVBoxLayout()
        
        # 创建日志显示区域
        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setMaximumHeight(100)
        self.status_text.setStyleSheet("""
            QTextEdit {
                background-color: #2c3e50;
                color: #2ecc71;
                font-family: 'Courier New';
                font-size: 9px;
            }
        """)
        
        # 创建按钮布局
        button_layout = QHBoxLayout()
        self.save_log_button = QPushButton("保存日志")
        self.save_log_button.clicked.connect(self.save_log_to_file)
        button_layout.addWidget(self.save_log_button)
        button_layout.addStretch()  # 右侧空白填充
        
        # 添加到主布局
        main_layout.addWidget(self.status_text)
        main_layout.addLayout(button_layout)
        
        group.setLayout(main_layout)
        return group

    def save_log_to_file(self):
        """保存日志到文件"""
        # 使用文件对话框让用户选择保存位置
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存日志", 
            f"logs_{time.strftime('%Y%m%d_%H%M%S')}.txt",
            "文本文件 (*.txt);;所有文件 (*)",
            options=options
        )
        
        if file_path:
            try:
                # 获取日志内容
                log_content = self.status_text.toPlainText()
                
                # 保存到文件
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(log_content)
                
                # 显示保存成功消息
                self.log_status(f"日志已保存到: {file_path}")
                
            except Exception as e:
                logger.error(f"保存日志失败: {e}")
                self.log_status(f"保存日志失败: {str(e)}")
                QMessageBox.critical(self, "错误", f"保存日志失败: {str(e)}")
    
    def save_parameters_to_config(self):
        """将当前UI上的参数保存到ini文件"""
        try:
            c = self.config
            c.set('Network', 'Host', self.host_edit.text())
            c.set('Network', 'Port', self.port_spin.value())
            
            c.set('Params', 'MotorFreq', self.motor_freq_spin.value())
            c.set('Params', 'PhotosPerAngle', self.each_angle_photo_spin.value())
            c.set('Params', 'TotalAngle', self.rotation_angle_spin.value())
            c.set('Params', 'PulseFreq', self.e_pulse_freq_spin.value())
            c.set('Params', 'PulseWidth', self.e_pulse_width_spin.value())
            c.set('Params', 'CamDelay', self.camera_delay_spin.value())
            c.set('Params', 'CamWidth', self.camera_width_spin.value())
            c.set('Params', 'IntervalSteps', self.photo_interval_step_spin.value())
            c.set('Params', 'Direction', self.rotation_direction_combo.currentIndex())
            
            c.save()
            self.log_status("配置保存成功 (config.ini)")
            QMessageBox.information(self, "成功", "所有参数已保存到配置文件")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存失败: {e}")

    def toggle_connection(self):
        if not self.stm_controller.connected:
            host = self.host_edit.text()
            port = self.port_spin.value()
            
            self.stm_controller.host = host
            self.stm_controller.port = port
            
            self.log_status(f"正在连接到 {host}:{port} ...")
            if self.stm_controller.connect():
                # 启动接收线程
                if self.stm_controller.start_receive_thread(
                    self.on_device_data_received,
                    self.on_connection_lost
                ):
                    self.conn_status_label.setText("已连接")
                    self.conn_status_label.setStyleSheet("color: green; font-weight: bold;")
                    self.connect_btn.setText("断开连接")
                    self.enable_controls(True)
                    self.log_status("连接成功，接收线程已启动")
                    self.status_update.emit("相机TCP已连接")
                    
                    # 保存成功的网络配置
                    self.config.set('Network', 'Host', host)
                    self.config.set('Network', 'Port', port)
                    self.config.save()
                else:
                    self.log_status("接收线程启动失败")
                    self.stm_controller.disconnect()
            else:
                self.log_status("连接失败")
                QMessageBox.warning(self, "连接失败", "无法连接到 LabVIEW 服务器\n请检查网络或IP设置")
        else:
            self.stm_controller.disconnect()
            self.conn_status_label.setText("未连接")
            self.conn_status_label.setStyleSheet("color: red; font-weight: bold;")
            self.connect_btn.setText("连接")
            self.enable_controls(False)
            self.log_status("已断开连接")
            self.status_update.emit("相机TCP已断开")

    def enable_controls(self, enable):
        self.btn_send_params.setEnabled(enable)
        self.reset_btn.setEnabled(enable)
        self.light_btn.setEnabled(enable)
        self.stop_all_btn.setEnabled(enable)  # 紧急停止按钮在连接后始终可用
        self.stop_acq_btn.setEnabled(False)
        self.btn_start_run.setEnabled(False)  # 确认启动按钮初始不可用

    def send_parameters(self):
        """下发参数到FPGA"""
        params = {
            'motor_freq': self.motor_freq_spin.value(),
            'each_angle_photo': self.each_angle_photo_spin.value(),
            'rotation_angle': self.rotation_angle_spin.value(),
            'e_pulse_freq': self.e_pulse_freq_spin.value(),
            'e_pulse_width': self.e_pulse_width_spin.value(),
            'photo_interval_step': self.photo_interval_step_spin.value(),
            'rotation_direction': self.rotation_direction_combo.currentIndex() == 1,
            'camera_delay': self.camera_delay_spin.value(),
            'camera_width': self.camera_width_spin.value()
        }
        
        if self.stm_controller.send_parameters_only(params):
            self.params_synced = True
            # 更新参数同步状态显示
            self.status_params_synced.setStyleSheet("color: green; font-size: 16px;")
            self.status_params_text.setText("已同步")
            
            # 启用确认启动按钮
            self.btn_start_run.setEnabled(True)
            # 暂时锁定下发参数按钮
            self.btn_send_params.setEnabled(False)
            
            self.log_status("参数已发送至 FPGA，请确认安全后启动")
            self.status_update.emit("参数已下发")
        else:
            self.log_status("参数发送失败")

    def confirm_start(self):
        """确认启动硬件"""
        if self.stm_controller.enable_hardware_sequence():
            self.acquisition_running = True
            self.btn_send_params.setEnabled(False)
            self.btn_start_run.setEnabled(False)
            self.stop_acq_btn.setEnabled(True)
            self.log_status("采集序列已启动")
            self.status_update.emit("采集运行中")
        else:
            self.log_status("启动采集失败")

    def stop_acquisition(self):
        if self.stm_controller.stop_acquisition_sequence():
            self.acquisition_running = False
            self.btn_send_params.setEnabled(True)
            self.btn_start_run.setEnabled(False)
            self.stop_acq_btn.setEnabled(False)
            
            # 重置参数同步状态
            self.params_synced = False
            self.status_params_synced.setStyleSheet("color: red; font-size: 16px;")
            self.status_params_text.setText("未同步")
            
            self.log_status("采集已停止")
            self.status_update.emit("采集停止")
        else:
            self.log_status("停止命令发送异常")
    
    def stop_all(self):
        """紧急停止所有操作"""
        if not self.stm_controller.connected:
            return
        
        reply = QMessageBox.question(
            self, "紧急停止",
            "确定要紧急停止所有操作吗?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.log_status("正在执行紧急停止...")
            if self.stm_controller.stop_all():
                self.acquisition_running = False
                self.start_acq_btn.setEnabled(True)
                self.stop_acq_btn.setEnabled(False)
                self.log_status("紧急停止完成")
                self.status_update.emit("已紧急停止")
            else:
                self.log_status("紧急停止失败")
                QMessageBox.critical(self, "错误", "紧急停止失败")

    def reset_platform(self):
        if self.stm_controller.reset_platform():
            self.log_status("发送: 平台复位")
    
    def toggle_light(self):
        is_on = self.light_btn.isChecked()
        if self.stm_controller.set_light_switch(is_on):
            self.log_status(f"发送: 光源 {'开' if is_on else '关'}")
            self.light_btn.setText(f"光源 {'(开)' if is_on else '(关)'}")
        else:
            self.light_btn.setChecked(not is_on)
            self.log_status("光源控制失败")
    
    def record_angle(self, angle, image_count):
        """记录一个角度的采集信息"""
        if self.phase == AcquisitionPhase.PASS1_WITH_WATER:
            # 创建角度记录
            record = AngleRecord(
                index=len(self.pass1_angle_records),
                angle=angle,
                image_count=image_count
            )
            # 添加到列表
            self.pass1_angle_records.append(record)
            logger.info(f"记录角度: {record}")
            
    def pass1_completed(self):
        """第一遍采集完成"""
        if self.phase == AcquisitionPhase.PASS1_WITH_WATER:
            # 保存角度映射文件
            self.save_angle_map()
            # 切换状态到 WAIT_REMOVE_WATER
            self.phase = AcquisitionPhase.WAIT_REMOVE_WATER
            logger.info("第一遍采集完成，等待移除水模")
    
    def pass2_completed(self):
        """第二遍采集完成"""
        if self.phase == AcquisitionPhase.PASS2_NO_WATER:
            # 切换状态到 FINISHED
            self.phase = AcquisitionPhase.FINISHED
            logger.info("第二遍采集完成，双遍采集结束")
    
    def save_angle_map(self):
        """保存角度映射文件"""
        try:
            # 创建保存目录
            os.makedirs(self.save_base_dir, exist_ok=True)
            
            # 准备JSON数据
            angle_map_data = {
                "pass1": [
                    {
                        "index": record.index,
                        "angle": round(record.angle, 6),
                        "image_count": record.image_count
                    }
                    for record in self.pass1_angle_records
                ]
            }
            
            # 保存为JSON文件
            filepath = os.path.join(self.save_base_dir, "angle_map.json")
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(angle_map_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"角度映射文件已保存: {filepath}")
        except Exception as e:
            logger.error(f"保存角度映射文件失败: {e}")
            
    def start_pass1(self):
        """开始第一遍采集"""
        # 让用户选择保存目录
        from PyQt5.QtWidgets import QFileDialog
        
        # 默认建议目录名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_dir = f"acquisition_{timestamp}"
        
        # 打开文件夹选择对话框
        selected_dir = QFileDialog.getExistingDirectory(
            self,
            "选择保存目录",
            default_dir,
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )
        
        # 如果用户取消选择，返回
        if not selected_dir:
            logger.info("用户取消了第一遍采集")
            return False
        
        # 设置状态为PASS1_WITH_WATER
        self.phase = AcquisitionPhase.PASS1_WITH_WATER
        # 清空之前的记录
        self.pass1_angle_records.clear()
        # 设置保存目录
        self.save_base_dir = selected_dir
        logger.info(f"开始第一遍采集 (带水)，保存目录: {self.save_base_dir}")
        
        # 设置相机线程的保存目录
        if hasattr(self, 'camera_thread') and self.camera_thread:
            self.camera_thread.set_phase(AcquisitionPhase.PASS1_WITH_WATER)
            self.camera_thread.set_save_base_dir(self.save_base_dir)
        
        return True
        
    def start_pass2(self):
        """开始第二遍采集"""
        if self.phase == AcquisitionPhase.WAIT_REMOVE_WATER:
            # 1. 检查相机连接
            if not self.camera_viewer or not self.camera_viewer.camera_thread:
                logger.error("相机未连接，无法启动第二遍采集")
                # 弹出错误提示
                QMessageBox.critical(None, "错误", "相机未连接，无法启动第二遍采集")
                return
            
            # 2. 强制切换相机触发模式为软件触发（模式索引2）
            try:
                logger.info("正在切换相机触发模式为软件触发")
                result = self.camera_viewer.camera_thread.set_trigger_mode(2)
                if not result:
                    raise Exception("切换触发模式失败")
                logger.info("成功切换相机触发模式为软件触发")
            except Exception as e:
                logger.error(f"切换相机触发模式失败: {e}")
                QMessageBox.critical(None, "错误", f"切换相机触发模式失败: {str(e)}")
                return
            
            # 3. 设置状态为PASS2_NO_WATER
            self.phase = AcquisitionPhase.PASS2_NO_WATER
            logger.info("PASS2 started")
        else:
            logger.warning(f"当前状态 {self.phase} 不允许启动第二遍采集")
            
    def _check_pass2_trigger(self):
        """检查第二遍采集是否需要触发相机"""
        # 只有当前处于第二遍采集状态才处理
        if self.phase != AcquisitionPhase.PASS2_NO_WATER:
            return
        
        current_angle = self.device_states.get('current_angle', 0.0)
        
        # 检查相机连接
        if not self.camera_viewer or not self.camera_viewer.camera_thread:
            logger.error("相机未连接，无法触发拍照")
            return
        
        # 使用游标机制，只检查当前索引及之后的角度
        for i in range(self.pass2_current_index, len(self.pass1_angle_records)):
            record = self.pass1_angle_records[i]
            
            # 检查角度是否匹配
            if abs(current_angle - record.angle) < ANGLE_EPS:
                # 检查是否已经触发过
                if i in self.triggered_angle_indices:
                    logger.debug(f"角度 {record.angle:.3f}° 已触发过，跳过")
                    continue
                
                # 找到匹配的角度，按照第一遍记录的张数触发相机
                logger.info(f"第二遍采集匹配到角度: {record.angle:.3f}°，需要拍摄 {record.image_count} 张")
                
                # 标记为已触发
                self.triggered_angle_indices.add(i)
                
                # 更新游标到下一个角度
                self.pass2_current_index = i + 1
                
   
                try:
                    logger.info(f"开始发送 {record.image_count} 次软件触发信号")
                    for j in range(record.image_count):
                        # 发送软件触发
                        self.camera_viewer.camera_thread.send_software_trigger()
               
                        time.sleep(0.05)
                    logger.info(f"成功发送 {record.image_count} 次软件触发信号")
                except Exception as e:
                    logger.error(f"发送软件触发信号失败: {e}")
                
                # 检查是否完成所有角度的触发
                if len(self.triggered_angle_indices) == len(self.pass1_angle_records):
                    logger.info("所有角度都已触发完成")
                    self.pass2_completed()
                
                break
                
    def on_device_data_received(self, api_id: int, value):
        """处理从LabVIEW接收的数据"""
        try:
            # 更新内部状态
            if api_id == CameraAPI.ACTUAL_PHOTOS_PER_ANGLE.value:
                self.device_states['actual_photos'] = int(value)
                self.status_actual_photos.setText(str(int(value)))
                
           
                if self.stm_controller.phase == AcquisitionPhase.PASS1_WITH_WATER:
                    # 获取当前角度值
                    current_angle = self.device_states.get('current_angle', 0.0)
                    # 记录角度信息
                    self.stm_controller.record_angle(current_angle, int(value))
                
            elif api_id == CameraAPI.CURRENT_PLATFORM_ANGLE.value:
                self.device_states['current_angle'] = value
                self.status_current_angle.setText(f"{value:.1f}°")
                
  
                if self.stm_controller.phase == AcquisitionPhase.PASS2_NO_WATER:
                    self._check_pass2_trigger()
                # ========================================================
                
            elif api_id == CameraAPI.IS_READY.value:
                self.device_states['is_ready'] = value
                self.status_is_ready.setStyleSheet(
                    "color: green; font-size: 16px;" if value else "color: gray; font-size: 16px;"
                )
                
                # 如果平台就绪且处于第二遍采集状态，检查是否需要触发相机
                if value and self.stm_controller.phase == AcquisitionPhase.PASS2_NO_WATER:
                    self._check_pass2_trigger()
                
            elif api_id == CameraAPI.IS_PLATFORM_ROTATING.value:
                self.device_states['is_rotating'] = value
                self.status_is_rotating.setStyleSheet(
                    "color: orange; font-size: 16px;" if value else "color: gray; font-size: 16px;"
                )
                
            elif api_id == CameraAPI.IS_PHOTO_LIGHT_ON.value:
                self.device_states['is_light_on'] = value
                self.status_is_light_on.setStyleSheet(
                    "color: yellow; font-size: 16px;" if value else "color: gray; font-size: 16px;"
                )
                
            elif api_id == CameraAPI.IS_PHOTO_LIGHT_OFF.value:
                # 此状态与IS_PHOTO_LIGHT_ON互补，可以用于验证
                pass
                
            elif api_id == CameraAPI.IS_PLATFORM_RESETTING.value:
                self.device_states['is_resetting'] = value
                self.status_is_resetting.setStyleSheet(
                    "color: blue; font-size: 16px;" if value else "color: gray; font-size: 16px;"
                )
            

            
        except Exception as e:
            logger.error(f"处理接收数据失败: {e}")
    
    def on_connection_lost(self):
        """连接丢失处理"""
        self.conn_status_label.setText("连接丢失")
        self.conn_status_label.setStyleSheet("color: red; font-weight: bold;")
        self.connect_btn.setText("连接")
        self.enable_controls(False)
        self.log_status("TCP连接丢失！")
        self.status_update.emit("相机TCP连接丢失")
        QMessageBox.warning(self, "连接丢失", "与LabVIEW服务器的连接已断开")

    def log_status(self, msg):
        timestamp = time.strftime('%H:%M:%S')
        # 显示到UI
        self.status_text.append(f"[{timestamp}] {msg}")
        cursor = self.status_text.textCursor()
        cursor.movePosition(cursor.End)
        self.status_text.setTextCursor(cursor)
        
        # 保存到文件
        if self.log_to_file_enabled and self.log_file_path:
            try:
                full_timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
                with open(self.log_file_path, 'a', encoding='utf-8') as f:
                    f.write(f"[{full_timestamp}] {msg}\n")
            except Exception as e:
                # 避免日志错误影响主程序
                print(f"保存日志到文件失败: {e}")
        
    def cleanup(self):
        if self.acquisition_running:
            self.stm_controller.stop_acquisition_sequence()
        self.stm_controller.disconnect()


# ============================================================================
# 相机图像显示组件 (集成大恒相机版)
# ============================================================================

class CameraImageViewer(QWidget):
    """相机图像实时显示组件 (集成大恒相机)"""
    
    def __init__(self):
        super().__init__()
        self.current_image = None
        self.image_folder = None
        self.camera_thread = None
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout()
        
        # 图像显示区域
        self.image_label = QLabel()
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""
            QLabel {
                background-color: #2c3e50;
                border: 2px solid #34495e;
                border-radius: 5px;
                color: #ecf0f1;
                font-size: 14px;
            }
        """)
        self.image_label.setText("未启动相机\n请选择设备并点击[打开相机]")
        self.image_label.setScaledContents(False) # 保持纵横比，自行缩放
        
        # 信息栏
        info_layout = QHBoxLayout()
        self.image_info_label = QLabel("状态: 就绪 | 分辨率: -")
        self.image_info_label.setStyleSheet("font-size: 10px; color: #7f8c8d;")
        info_layout.addWidget(self.image_info_label)
        info_layout.addStretch()
        
        # 控制栏
        control_layout = QHBoxLayout()
        
        # 相机选择下拉框
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(150)
        
        # 刷新相机列表按钮
        self.refresh_camera_btn = QPushButton("刷新相机列表")
        self.refresh_camera_btn.clicked.connect(self.refresh_camera_list)
        
        # 打开/关闭相机按钮
        self.toggle_camera_btn = QPushButton("打开相机")
        self.toggle_camera_btn.clicked.connect(self.toggle_camera)
        self.toggle_camera_btn.setEnabled(DAHENG_AVAILABLE)
        
        # 保存图像按钮
        self.save_btn = QPushButton("保存当前图像")
        self.save_btn.clicked.connect(self.save_current_image)
        self.save_btn.setEnabled(False)
        
        # 初始化时枚举相机（需要在创建所有控件后调用）
        self.refresh_camera_list()
        
        # 如果没有gxipy，显示提示
        if not DAHENG_AVAILABLE:
            self.no_camera_label = QLabel("<font color='red'>未安装大恒相机SDK</font>")
            control_layout.addWidget(self.no_camera_label)
        
        # 添加到布局
        control_layout.addWidget(self.camera_combo)
        control_layout.addWidget(self.refresh_camera_btn)
        control_layout.addWidget(self.toggle_camera_btn)
        control_layout.addWidget(self.save_btn)
        control_layout.addStretch()
        
        # 参数调节区域
        param_group = QGroupBox("相机参数调节")
        param_layout = QGridLayout()
        
        # 曝光时间调节
        param_layout.addWidget(QLabel("曝光时间:"), 0, 0)
        self.exposure_slider = QSlider(Qt.Horizontal)
        self.exposure_slider.setRange(1, 100000)  # 1us - 100000us
        self.exposure_slider.setValue(1)  # 默认1us
        self.exposure_slider.setTickInterval(5000)
        self.exposure_slider.setTickPosition(QSlider.TicksBelow)
        self.exposure_slider.setEnabled(False)  # 初始不可用
        self.exposure_slider.valueChanged.connect(self.on_exposure_changed)
        param_layout.addWidget(self.exposure_slider, 0, 1)
        
        self.exposure_edit = QLineEdit("1")  # 与滑块初始值一致
        self.exposure_edit.setMinimumWidth(80)
        self.exposure_edit.setEnabled(False)  # 初始不可用
        self.exposure_edit.editingFinished.connect(self.on_exposure_edit_changed)
        param_layout.addWidget(self.exposure_edit, 0, 2)
        param_layout.addWidget(QLabel("us"), 0, 3)
        
        # 增益调节
        param_layout.addWidget(QLabel("增益:"), 1, 0)
        self.gain_slider = QSlider(Qt.Horizontal)
        self.gain_slider.setRange(0, 24)  # 0-24dB
        self.gain_slider.setValue(0)  # 默认0dB
        self.gain_slider.setTickInterval(2)
        self.gain_slider.setTickPosition(QSlider.TicksBelow)
        self.gain_slider.setEnabled(False)  # 初始不可用
        self.gain_slider.valueChanged.connect(self.on_gain_changed)
        param_layout.addWidget(self.gain_slider, 1, 1)
        
        self.gain_edit = QLineEdit("0.0")
        self.gain_edit.setMinimumWidth(80)
        self.gain_edit.setEnabled(False)  # 初始不可用
        self.gain_edit.editingFinished.connect(self.on_gain_edit_changed)
        param_layout.addWidget(self.gain_edit, 1, 2)
        param_layout.addWidget(QLabel("dB"), 1, 3)
        
        # 触发模式选择
        param_layout.addWidget(QLabel("触发模式:"), 2, 0)
        self.trigger_mode_combo = QComboBox()
        self.trigger_mode_combo.addItems(["自由运行", "外部触发", "软件触发"])
        self.trigger_mode_combo.setEnabled(False)  # 初始不可用
        self.trigger_mode_combo.currentIndexChanged.connect(self.on_trigger_mode_changed)
        param_layout.addWidget(self.trigger_mode_combo, 2, 1, 1, 3)
        
        param_group.setLayout(param_layout)
        
        # 布局组合
        layout.addWidget(self.image_label, 1)
        layout.addLayout(info_layout)
        layout.addLayout(control_layout)
        layout.addWidget(param_group)
        
        self.setLayout(layout)
        
        # 窗口大小变化事件，用于图像缩放
        self.image_label.resizeEvent = self.on_label_resize
        
    def refresh_camera_list(self):
        """刷新相机列表"""
        if not DAHENG_AVAILABLE:
            return
            
        try:
            self.camera_combo.clear()
            device_manager = gx.DeviceManager()
            dev_num, dev_info_list = device_manager.update_device_list()
            
            if dev_num == 0:
                self.camera_combo.addItem("未发现相机设备")
                self.toggle_camera_btn.setEnabled(False)
            else:
                for i in range(dev_num):
                    dev_info = dev_info_list[i]
                    # 尝试获取设备详细信息
                    device_id = f"相机 {i+1}"
                    try:
                        # 提取厂商名称、型号和序列号
                        vendor_name = dev_info.get('vendor_name', '')
                        model_name = dev_info.get('model_name', '')
                        sn = dev_info.get('sn', '')
                        
                        # 构建详细的设备名称
                        device_info_parts = []
                        if vendor_name:
                            device_info_parts.append(vendor_name)
                        if model_name:
                            device_info_parts.append(model_name)
                        if sn:
                            device_info_parts.append(f"(SN: {sn})")
                        
                        if device_info_parts:
                            device_id = " ".join(device_info_parts)
                        else:
                            device_id = f"相机 {i+1}"
                    except Exception as info_e:
                        logger.debug(f"获取设备信息失败: {info_e}")
                        device_id = f"相机 {i+1}"
                    
                    self.camera_combo.addItem(device_id)
                self.toggle_camera_btn.setEnabled(True)
        except Exception as e:
            logger.error(f"刷新相机列表失败: {e}")
            self.camera_combo.addItem("枚举相机失败")
            self.toggle_camera_btn.setEnabled(False)
    
    def toggle_camera(self):
        """打开/关闭相机"""
        if self.camera_thread and self.camera_thread.isRunning():
            # 关闭相机
            self.stop_camera()
        else:
            # 打开相机
            self.start_camera()
    
    def start_camera(self):
        """启动相机采集 (修改版：支持模拟)"""
        
        # === 强制使用模拟模式开关 ===
        USE_SIMULATION = False  # <--- 连接真实相机时把这个改成 False
        
        if USE_SIMULATION:
             # 停止旧线程
            if self.camera_thread:
                self.stop_camera()
             
            # 启动虚拟线程
            self.camera_thread = MockCameraThread(1) # 使用虚拟类
            self.camera_thread.image_received.connect(self.on_image_received)
            self.camera_thread.start()
            
            self.toggle_camera_btn.setText("关闭相机")
            self.image_info_label.setText(f"状态: 模拟运行中")
            logger.info("=== 已启动虚拟相机 (模拟模式) ===")
            
            # 启用控件
            self.exposure_slider.setEnabled(True)
            self.exposure_edit.setEnabled(True)
            self.gain_slider.setEnabled(True)
            self.gain_edit.setEnabled(True)
            self.trigger_mode_combo.setEnabled(True)
            return

        if not DAHENG_AVAILABLE:
            QMessageBox.warning(self, "警告", "未安装大恒相机SDK")
            return
            
        # 获取选中的相机索引
        camera_index = self.camera_combo.currentIndex() + 1  # 索引从1开始
        
        # 停止可能正在运行的线程
        if self.camera_thread:
            self.stop_camera()
            
        # 创建新的相机线程
        self.camera_thread = DahengCameraThread(camera_index)
        self.camera_thread.image_received.connect(self.on_image_received)
        self.camera_thread.error_occurred.connect(self.on_camera_error)
        
        # 启动线程
        self.camera_thread.start()
        self.toggle_camera_btn.setText("关闭相机")
        self.image_info_label.setText(f"状态: 启动中... | 相机索引: {camera_index}")
        logger.info(f"启动相机 {camera_index}")
        
        # 启用参数调节控件
        self.exposure_slider.setEnabled(True)
        self.exposure_edit.setEnabled(True)
        self.gain_slider.setEnabled(True)
        self.gain_edit.setEnabled(True)
        self.trigger_mode_combo.setEnabled(True)
    
    def stop_camera(self):
        """停止相机采集"""
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.wait()  # 等待线程结束
            self.camera_thread = None
            
        self.toggle_camera_btn.setText("打开相机")
        self.image_info_label.setText("状态: 已停止 | 分辨率: -")
        self.image_label.setText("相机已停止\n请点击[打开相机]重新启动")
        logger.info("相机已停止")
        
        # 禁用参数调节控件
        self.exposure_slider.setEnabled(False)
        self.exposure_edit.setEnabled(False)
        self.gain_slider.setEnabled(False)
        self.gain_edit.setEnabled(False)
        self.trigger_mode_combo.setEnabled(False)
    
    def on_image_received(self, q_image):
        """处理收到的图像"""
        try:
            # 保存当前图像
            self.current_image = q_image
            
            # 缩放图像以适应标签
            scaled_image = q_image.scaled(
                self.image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            
            # 显示图像
            self.image_label.setPixmap(QPixmap.fromImage(scaled_image))
            
            # 更新信息
            width = q_image.width()
            height = q_image.height()
            self.image_info_label.setText(f"状态: 运行中 | 分辨率: {width}x{height}")
            
            # 启用保存按钮
            self.save_btn.setEnabled(True)
            
        except Exception as e:
            logger.error(f"处理图像失败: {e}")
    
    def on_exposure_changed(self, value):
        """曝光时间滑块变化处理"""
        # 滑块值直接是微秒，无需转换
        self.exposure_edit.setText(f"{value}")
        # 发送到相机线程
        if self.camera_thread:
            self.camera_thread.set_exposure_time(value)
    
    def on_exposure_edit_changed(self):
        """曝光时间输入框变化处理"""
        try:
            # 直接读取微秒值
            exposure_us = int(self.exposure_edit.text())
            # 确保在有效范围内
            exposure_us = max(self.exposure_slider.minimum(), min(self.exposure_slider.maximum(), exposure_us))
            # 更新滑块位置
            self.exposure_slider.setValue(exposure_us)
            # 发送到相机线程
            if self.camera_thread:
                self.camera_thread.set_exposure_time(exposure_us)
        except ValueError:
            # 恢复原来的值
            exposure_us = self.exposure_slider.value()
            self.exposure_edit.setText(f"{exposure_us}")
    
    def on_gain_changed(self, value):
        """增益滑块变化处理"""
        # 显示增益值
        self.gain_edit.setText(f"{value:.1f}")
        # 发送到相机线程
        if self.camera_thread:
            self.camera_thread.set_gain(value)
    
    def on_gain_edit_changed(self):
        """增益输入框变化处理"""
        try:
            # 获取增益值
            gain = float(self.gain_edit.text())
            # 更新滑块位置
            self.gain_slider.setValue(int(gain))
            # 发送到相机线程
            if self.camera_thread:
                self.camera_thread.set_gain(gain)
        except ValueError:
            # 恢复原来的值
            gain = self.gain_slider.value()
            self.gain_edit.setText(f"{gain:.1f}")
    
    def on_trigger_mode_changed(self, index):
        """触发模式变化处理"""
        # 发送到相机线程
        if self.camera_thread:
            self.camera_thread.set_trigger_mode(index)
        
        # 如果是软件触发模式，可能需要添加软件触发按钮
        # 这里暂时不添加，如需可后续扩展
    
    def on_camera_error(self, error_msg):
        """处理相机错误"""
        logger.error(f"相机错误: {error_msg}")
        self.image_label.setText(f"相机错误:\n{error_msg}")
        self.image_info_label.setText(f"状态: 错误 | {error_msg}")
        self.stop_camera()
        QMessageBox.critical(self, "相机错误", error_msg)
    
    def on_label_resize(self, event):
        """窗口大小变化时重新缩放图像"""
        if self.current_image and not self.current_image.isNull():
            scaled_image = self.current_image.scaled(
                self.image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.image_label.setPixmap(QPixmap.fromImage(scaled_image))
        
        # 调用父类的resizeEvent
        super().resizeEvent(event)
        super(QLabel, self.image_label).resizeEvent(event)
    
    def save_current_image(self):
        """保存当前图像"""
        if not self.current_image or self.current_image.isNull():
            return
        
        # 默认文件名使用时间戳
        default_filename = f"captured_{time.strftime('%Y%m%d_%H%M%S')}.png"
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存图像", default_filename,
            "PNG图像 (*.png);;JPEG图像 (*.jpg);;所有文件 (*)"
        )
        
        if filename:
            if self.current_image.save(filename):
                logger.info(f"图像已保存: {filename}")
                QMessageBox.information(self, "成功", f"图像已保存:\n{filename}")
            else:
                logger.error(f"保存图像失败: {filename}")
                QMessageBox.critical(self, "错误", "保存图像失败")
    
    def closeEvent(self, event):
        """窗口关闭时清理资源"""
        self.stop_camera()
        event.accept()


# ============================================================================
# U-Net神经网络 (保持不变)
# ============================================================================

if UNET_AVAILABLE:
    class UNetBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)
            
        def forward(self, x):
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
            return x

    class SimpleUNet(nn.Module):
        def __init__(self, in_channels=1, out_channels=1):
            super().__init__()
            
            self.enc1 = UNetBlock(in_channels, 64)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = UNetBlock(64, 128)
            self.pool2 = nn.MaxPool2d(2)
            
            self.bottleneck = UNetBlock(128, 256)
            
            self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.dec1 = UNetBlock(256, 128)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec2 = UNetBlock(128, 64)
            
            self.out = nn.Conv2d(64, out_channels, 1)
            
        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            
            b = self.bottleneck(self.pool2(e2))
            
            d1 = self.up1(b)
            d1 = torch.cat([d1, e2], dim=1)
            d1 = self.dec1(d1)
            
            d2 = self.up2(d1)
            d2 = torch.cat([d2, e1], dim=1)
            d2 = self.dec2(d2)
            
            return self.out(d2)

    class UNetDenoiser:
        def __init__(self):
            self.model = None
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
        def load_or_create_model(self, model_path=None):
            self.model = SimpleUNet().to(self.device)
            if model_path and os.path.exists(model_path):
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                logger.info(f"已加载U-Net模型: {model_path}")
            else:
                logger.info("创建新的U-Net模型")
            self.model.eval()
            
        def denoise_slice(self, image_slice: np.ndarray) -> np.ndarray:
            if self.model is None:
                self.load_or_create_model()
                
            with torch.no_grad():
                img_min, img_max = image_slice.min(), image_slice.max()
                normalized = (image_slice - img_min) / (img_max - img_min + 1e-8)
                
                tensor = torch.from_numpy(normalized).float().unsqueeze(0).unsqueeze(0)
                tensor = tensor.to(self.device)
                
                output = self.model(tensor)
                denoised = output.squeeze().cpu().numpy()
                denoised = denoised * (img_max - img_min) + img_min
                
                return denoised
                
        def denoise_volume(self, volume: np.ndarray, progress_callback=None) -> np.ndarray:
            if len(volume.shape) != 3:
                raise ValueError("输入必须是3D数据")
                
            denoised = np.zeros_like(volume)
            total_slices = volume.shape[0]
            
            for i in range(total_slices):
                denoised[i] = self.denoise_slice(volume[i])
                if progress_callback:
                    progress_callback(int((i + 1) / total_slices * 100))
                    
            return denoised


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class ReconstructionParams:
    data_dir: str
    signal_key: str
    max_files: Optional[int] = None
    angle_per_slice: float = 1.0
    pixel_size: float = 0.1319
    vol_size: int = 300
    phantom_size: float = 54.0
    iterations: int = 150
    algorithm: str = "SIRT3D_CUDA"
    enable_gpu: bool = True
    memory_optimization: bool = True
    enable_preprocessing: bool = False
    noise_filter_strength: float = 0.3
    filter_type: str = "gaussian"
    correct_beam_hardening: bool = False
    correct_scatter: bool = False
    correct_bad_pixels: bool = False
    remove_stripes: bool = False
    enable_normalization: bool = True
    normalize_method: str = "minmax"
    enable_unet: bool = False
    unet_model_path: Optional[str] = None
    
    # === 新增：校准与几何参数 ===
    flat_field_path: Optional[str] = None  # 亮场(I0)路径
    dark_field_path: Optional[str] = None  # 暗场(Idark)路径
    center_offset: float = 0.0             # 旋转中心偏移量
    # ==========================

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================================
# 重建线程 (保持不变)
# ============================================================================

class ReconstructionThread(QThread):
    progress_update = pyqtSignal(int)
    status_update = pyqtSignal(str)
    reconstruction_complete = pyqtSignal(object, object, dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, params: ReconstructionParams):
        super().__init__()
        self.params = params
        self._stop_requested = False
        self._mutex = QMutex()
        self.reconstructor = None
        self.preprocessor = None
        self.unet_denoiser = None

        if CTImagePreprocessor:
            self.preprocessor = CTImagePreprocessor()
            
        if UNET_AVAILABLE and params.enable_unet:
            self.unet_denoiser = UNetDenoiser()

    def request_stop(self):
        self._mutex.lock()
        try:
            self._stop_requested = True
        finally:
            self._mutex.unlock()
        self.status_update.emit("正在停止重建...")

    def _check_stop(self) -> bool:
        self._mutex.lock()
        try:
            return self._stop_requested
        finally:
            self._mutex.unlock()

    def run(self):
        try:
            self._perform_reconstruction()
        except Exception as e:
            logger.error(f"重建错误: {e}", exc_info=True)
            error_msg = f"重建错误: {str(e)}\n{traceback.format_exc()}"
            self.error_occurred.emit(error_msg)
        finally:
            self._cleanup()

    def _perform_reconstruction(self):
        self.status_update.emit("正在初始化重建器...")
        self.reconstructor = CTReconstructor3D(
            angle_per_slice=self.params.angle_per_slice,
            pixel_size=self.params.pixel_size
        )
        self.progress_update.emit(5)

        if self._check_stop():
            return

        self.status_update.emit("正在加载投影数据...")
        data3D, image_shape = self.reconstructor.load_data(
            data_dir=self.params.data_dir,
            signal_key=self.params.signal_key,
            max_files=self.params.max_files
        )
        self.progress_update.emit(20)

        if self._check_stop():
            return

        if self.params.enable_preprocessing and self.preprocessor:
            self.status_update.emit("正在预处理数据 (OD转换 & 去伪影)...")
            
            # === 1. 加载校准图像 ===
            flat_img = None
            dark_img = None
            try:
                import cv2 # 确保导入cv2
                if self.params.flat_field_path and os.path.exists(self.params.flat_field_path):
                    # 使用 IMREAD_UNCHANGED 确保读取原始位深 (如 16-bit)
                    flat_img = cv2.imread(self.params.flat_field_path, cv2.IMREAD_UNCHANGED)
                if self.params.dark_field_path and os.path.exists(self.params.dark_field_path):
                    dark_img = cv2.imread(self.params.dark_field_path, cv2.IMREAD_UNCHANGED)
                
                if flat_img is not None:
                    self.preprocessor.set_calibration_data(flat_img, dark_img)
                    logger.info("已加载亮场/暗场校准数据")
            except Exception as e:
                logger.warning(f"加载校准图像失败: {e}，将使用默认最大值估算")

            # === 2. 更新参数 (传入 COR 和其他开关) ===
            self.preprocessor.update_params({
                'center_offset': self.params.center_offset,
                'channel': 'G', # 默认绿色通道

            })

            # === 3. 执行处理 (调用 preprocess_volume) ===
            processed_data3D = self.preprocessor.preprocess_volume(
                data3D,
                progress_callback=self.progress_update.emit
            )
            self.progress_update.emit(40)
            data3D = processed_data3D
        else:
            self.progress_update.emit(40)

        if self._check_stop():
            return
            
        if self.params.enable_unet and self.unet_denoiser:
            self.status_update.emit("正在使用U-Net去噪...")
            data3D = self._apply_unet(data3D)
            self.progress_update.emit(55)
        else:
            self.progress_update.emit(55)

        if self._check_stop():
            return

        self.status_update.emit("正在设置几何参数...")
        vol_geom, proj_geom, angles_rad = self.reconstructor.setup_geometry(
            image_shape=image_shape,
            data3D=data3D,
            n_rows=self.params.vol_size,
            n_cols=self.params.vol_size,
            n_slices=self.params.vol_size,
            water_phantom_size=self.params.phantom_size
        )
        self.progress_update.emit(65)

        if self._check_stop():
            return

        self.status_update.emit("正在进行3D重建...")
        rec = self.reconstructor.reconstruct(
            data3D=data3D,
            vol_geom=vol_geom,
            proj_geom=proj_geom,
            iterations=self.params.iterations,
            algorithm=self.params.algorithm
        )

        if self._check_stop():
            return

        self.progress_update.emit(85)
        self.status_update.emit("正在处理重建结果...")

        stats = self._generate_statistics(rec)
        processed_data = self._process_for_visualization(rec)
        
        rec_copy = np.array(rec, copy=True)
        
        del data3D
        gc.collect()

        self.progress_update.emit(100)
        self.status_update.emit("重建完成!")
        
        self.reconstruction_complete.emit(rec_copy, processed_data, stats)

    def _preprocess_data(self, data3D: np.ndarray) -> np.ndarray:
        preprocess_params = {
            'enable_preprocessing': self.params.enable_preprocessing,
            'noise_filter_strength': self.params.noise_filter_strength,
            'filter_type': self.params.filter_type,
            'beam_hardening_correction': self.params.correct_beam_hardening,
            'scatter_correction': self.params.correct_scatter,
            'bad_pixel_correction': self.params.correct_bad_pixels,
            'strip_removal': self.params.remove_stripes,
            'normalize_data': self.params.enable_normalization,
            'normalize_method': self.params.normalize_method
        }
        self.preprocessor.update_params(preprocess_params)

        def progress_cb(progress):
            overall_progress = 20 + int(progress * 0.20)
            self.progress_update.emit(overall_progress)

        return self.preprocessor.preprocess_projection_data(data3D, progress_cb)
        
    def _apply_unet(self, data3D: np.ndarray) -> np.ndarray:
        def progress_cb(progress):
            overall_progress = 40 + int(progress * 0.15)
            self.progress_update.emit(overall_progress)
            
        try:
            if self.unet_denoiser.model is None:
                self.unet_denoiser.load_or_create_model(self.params.unet_model_path)
            return self.unet_denoiser.denoise_volume(data3D, progress_cb)
        except Exception as e:
            logger.warning(f"U-Net去噪失败,使用原始数据: {e}")
            return data3D

    def _generate_statistics(self, rec: np.ndarray) -> Dict[str, Any]:
        return {
            'shape': rec.shape,
            'dtype': str(rec.dtype),
            'min_value': float(np.min(rec)),
            'max_value': float(np.max(rec)),
            'mean_value': float(np.mean(rec)),
            'std_value': float(np.std(rec)),
            'memory_usage_mb': rec.nbytes / (1024 * 1024)
        }

    def _process_for_visualization(self, rec: np.ndarray) -> np.ndarray:
        try:
            three_d_data = np.transpose(rec, (2, 0, 1))
            slice_index = three_d_data.shape[2] // 2
            slice_data = three_d_data[:, :, slice_index]

            try:
                from scipy.ndimage import gaussian_filter
                smoothed_data = gaussian_filter(slice_data, sigma=1.0)
            except ImportError:
                smoothed_data = slice_data

            use_data = np.rot90(smoothed_data, k=1)
            use_data = -use_data

            if use_data.std() > 0:
                use_data = (use_data - use_data.mean()) / use_data.std()

            return use_data
        except Exception as e:
            logger.warning(f"可视化处理失败: {e}")
            return rec[:, :, rec.shape[2] // 2] if len(rec.shape) == 3 else rec

    def _cleanup(self):
        if self.reconstructor:
            del self.reconstructor
        if self.unet_denoiser:
            del self.unet_denoiser
        gc.collect()


# ============================================================================
# Matplotlib 画布 (保持不变)
# ============================================================================

class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=8, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor='white')
        super().__init__(self.fig)
        self.setParent(parent)
        self.fig.patch.set_facecolor('white')
        self.setStyleSheet("background-color: white;")
        self.setFocusPolicy(Qt.ClickFocus)

    def clear_and_setup(self):
        self.fig.clear()
        self.fig.patch.set_facecolor('white')


# ============================================================================
# 可视化组件 (保持不变)
# ============================================================================

class VisualizationWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.reconstruction_data = None
        self.processed_data = None
        self.stats_data = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        self.tabs = QTabWidget()

        self.slice_tab = QWidget()
        self.slice_canvas = MplCanvas(self, width=10, height=8, dpi=100)
        slice_layout = QVBoxLayout()
        slice_layout.addWidget(self.slice_canvas)
        self.slice_tab.setLayout(slice_layout)

        self.surface_tab = QWidget()
        self.surface_canvas = MplCanvas(self, width=10, height=8, dpi=100)
        surface_layout = QVBoxLayout()
        surface_layout.addWidget(self.surface_canvas)
        self.surface_tab.setLayout(surface_layout)

        self.stats_tab = QWidget()
        self.stats_canvas = MplCanvas(self, width=10, height=8, dpi=100)
        stats_layout = QVBoxLayout()
        stats_layout.addWidget(self.stats_canvas)
        self.stats_tab.setLayout(stats_layout)

        self.tabs.addTab(self.slice_tab, "切片视图")
        self.tabs.addTab(self.surface_tab, "3D表面")
        self.tabs.addTab(self.stats_tab, "统计信息")
        
        self.tabs.currentChanged.connect(self.on_tab_changed)

        control_panel = self.create_control_panel()

        layout.addWidget(self.tabs)
        layout.addWidget(control_panel)
        self.setLayout(layout)

    def create_control_panel(self):
        group = QGroupBox("显示控制")
        layout = QGridLayout()
        layout.setVerticalSpacing(6)
        layout.setHorizontalSpacing(8)

        self.slice_slider = NoScrollSlider(Qt.Horizontal)
        self.slice_slider.setMinimum(0)
        self.slice_slider.setMaximum(100)
        self.slice_slider.setValue(50)
        self.slice_slider.valueChanged.connect(self.update_slice_view)
        
        self.slice_label = QLabel("50")
        self.slice_label.setMinimumWidth(30)
        self.slice_label.setAlignment(Qt.AlignCenter)
        self.slice_slider.valueChanged.connect(lambda v: self.slice_label.setText(str(v)))

        self.slice_direction = NoScrollComboBox()
        self.slice_direction.addItems(["XY平面", "XZ平面", "YZ平面"])
        self.slice_direction.currentTextChanged.connect(self.update_slice_view)

        self.colormap = NoScrollComboBox()
        self.colormap.addItems(["jet", "viridis", "hot", "cool", "gray", "bone"])
        self.colormap.currentTextChanged.connect(self.update_slice_view)

        layout.addWidget(QLabel("切片:"), 0, 0)
        layout.addWidget(self.slice_slider, 0, 1)
        layout.addWidget(self.slice_label, 0, 2)
        layout.addWidget(QLabel("方向:"), 1, 0)
        layout.addWidget(self.slice_direction, 1, 1, 1, 2)
        layout.addWidget(QLabel("颜色:"), 2, 0)
        layout.addWidget(self.colormap, 2, 1, 1, 2)

        group.setLayout(layout)
        return group

    def update_reconstruction_data(self, rec_data: np.ndarray, processed: np.ndarray, stats: Dict):
        try:
            self.reconstruction_data = rec_data
            self.processed_data = processed
            self.stats_data = stats
            
            if self.reconstruction_data is not None and len(self.reconstruction_data.shape) == 3:
                max_slice = self.reconstruction_data.shape[2] - 1
                self.slice_slider.setMaximum(max_slice)
                self.slice_slider.setValue(max_slice // 2)
                logger.info(f"数据加载成功,形状: {self.reconstruction_data.shape}")
            
            self.update_all_views()
            
        except Exception as e:
            logger.error(f"更新重建数据失败: {e}", exc_info=True)

    def on_tab_changed(self, index):
        self.update_all_views()

    def update_all_views(self):
        if self.reconstruction_data is None:
            logger.warning("没有可用的重建数据")
            return

        current_tab = self.tabs.currentIndex()
        try:
            if current_tab == 0:
                self.update_slice_view()
            elif current_tab == 1:
                self.update_surface_view()
            elif current_tab == 2:
                self.update_stats_view()
        except Exception as e:
            logger.error(f"更新视图失败: {e}", exc_info=True)

    def update_slice_view(self):
        if self.reconstruction_data is None:
            return

        try:
            self.slice_canvas.clear_and_setup()

            slice_pos = self.slice_slider.value()
            direction = self.slice_direction.currentText()
            cmap = self.colormap.currentText()

            rec = self.reconstruction_data
            
            if direction == "XY平面":
                slice_pos = min(slice_pos, rec.shape[2] - 1)
                slice_data = rec[:, :, slice_pos]
                title = f"XY切片 (Z={slice_pos})"
            elif direction == "XZ平面":
                slice_pos = min(slice_pos, rec.shape[1] - 1)
                slice_data = rec[:, slice_pos, :]
                title = f"XZ切片 (Y={slice_pos})"
            else:
                slice_pos = min(slice_pos, rec.shape[0] - 1)
                slice_data = rec[slice_pos, :, :]
                title = f"YZ切片 (X={slice_pos})"

            ax = self.slice_canvas.fig.add_subplot(111)
            
            # 使用缓存优化百分位数计算，避免重复计算相同数据
            @lru_cache(maxsize=32)
            def get_percentiles(data_hash, p1, p2):
      
                return np.percentile(slice_data, [p1, p2])
            
            # 计算数据的哈希值作为缓存键
            data_hash = hash(slice_data.tobytes())
            vmin, vmax = get_percentiles(data_hash, 1, 99)
            
            im = ax.imshow(slice_data, cmap=cmap, aspect='equal', vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=14, fontweight='bold', family='SimHei')

            cbar = self.slice_canvas.fig.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label('强度', fontproperties=fm.FontProperties(family='SimHei'))

            self.slice_canvas.fig.tight_layout(pad=2.0)
            self.slice_canvas.draw()
            
        except Exception as e:
            logger.error(f"更新切片视图失败: {e}", exc_info=True)

    def update_surface_view(self):
        if self.processed_data is None:
            return

        try:
            self.surface_canvas.clear_and_setup()
            data = self.processed_data[::4, ::4]
            ax = self.surface_canvas.fig.add_subplot(111, projection='3d')

            X, Y = np.meshgrid(range(data.shape[1]), range(data.shape[0]))
            surf = ax.plot_surface(X, Y, data, cmap='jet', alpha=0.8,
                                   linewidth=0, antialiased=True)
            ax.set_title('3D表面', fontsize=14, fontweight='bold', family='SimHei')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('强度', fontproperties=fm.FontProperties(family='SimHei'))

            self.surface_canvas.fig.colorbar(surf, ax=ax, shrink=0.6)
            self.surface_canvas.fig.tight_layout(pad=2.0)
            self.surface_canvas.draw()
            
        except Exception as e:
            logger.error(f"更新表面视图失败: {e}", exc_info=True)

    def update_stats_view(self):
        if self.processed_data is None or self.stats_data is None:
            return

        try:
            self.stats_canvas.clear_and_setup()

            ax1 = self.stats_canvas.fig.add_subplot(221)
            ax2 = self.stats_canvas.fig.add_subplot(222)
            ax3 = self.stats_canvas.fig.add_subplot(223)
            ax4 = self.stats_canvas.fig.add_subplot(224)

            data = self.processed_data.flatten()

            ax1.hist(data, bins=50, alpha=0.7, color='blue', edgecolor='black')
            ax1.set_title('强度直方图', fontsize=12, fontweight='bold', family='SimHei')
            ax1.set_xlabel('强度', fontproperties=fm.FontProperties(family='SimHei'))
            ax1.set_ylabel('频率', fontproperties=fm.FontProperties(family='SimHei'))
            ax1.grid(True, alpha=0.3)

            levels = np.linspace(data.min(), data.max(), 15)
            contour = ax2.contour(self.processed_data, levels=levels, linewidths=1)
            ax2.clabel(contour, inline=True, fontsize=8)
            ax2.set_title('等高线图', fontsize=12, fontweight='bold', family='SimHei')
            ax2.grid(True, alpha=0.3)

            ax3.axis('off')
            stats_text = f"""Statistics:

Max: {self.stats_data['max_value']:.4f}
Min: {self.stats_data['min_value']:.4f}
Mean: {self.stats_data['mean_value']:.4f}
Std: {self.stats_data['std_value']:.4f}
Shape: {self.stats_data['shape']}
Memory: {self.stats_data['memory_usage_mb']:.1f} MB
"""
            ax3.text(0.1, 0.9, stats_text, transform=ax3.transAxes,
                     fontsize=10, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))

            if len(self.processed_data.shape) == 2:
                center_row = self.processed_data[self.processed_data.shape[0] // 2, :]
                center_col = self.processed_data[:, self.processed_data.shape[1] // 2]
                ax4.plot(center_row, 'b-', linewidth=2, label='Horizontal')
                ax4.plot(center_col, 'r-', linewidth=2, label='Vertical')
                ax4.set_title('强度剖面', fontsize=12, fontweight='bold', family='SimHei')
                ax4.set_xlabel('位置', fontproperties=fm.FontProperties(family='SimHei'))
                ax4.set_ylabel('强度', fontproperties=fm.FontProperties(family='SimHei'))
                ax4.legend()
                ax4.grid(True, alpha=0.3)

            self.stats_canvas.fig.tight_layout(pad=2.0)
            self.stats_canvas.draw()
            
        except Exception as e:
            logger.error(f"更新统计视图失败: {e}", exc_info=True)

    def cleanup(self):
        self.reconstruction_data = None
        self.processed_data = None
        gc.collect()


# ============================================================================
# 主窗口
# ============================================================================

class CTReconstructionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.reconstruction_thread = None
        self.last_params = None
        
        # 双遍采集状态管理
        self.phase = AcquisitionPhase.IDLE
        self.pass1_angle_records: List[AngleRecord] = []
        
        # 当前角度信息
        self.current_angle_idx = 0
        self.current_angle = 0.0
        self.current_image_count = 0
        
        # 图像保存目录
        self.save_base_dir = ""
        
        # 第二遍采集防止重复触发机制
        self.pass2_current_index = 0
        self.triggered_angle_indices = set()
        
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle('3D Flash 剂量重建系统')
        screen = QApplication.desktop().screenGeometry()
        width = int(screen.width() * 0.9)
        height = int(screen.height() * 0.9)
        self.setGeometry(50, 50, width, height)

        self.setStyleSheet("""
            QMainWindow { 
                background-color: #f0f2f5; 
            }
            QGroupBox {
                font-weight: bold;
                font-size: 10px;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 12px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px 0 8px;
                color: #1f2937;
                background-color: white;
            }
            QPushButton {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #3b82f6, stop:1 #2563eb);
                border: none;
                color: white;
                padding: 8px 16px;
                font-size: 10px;
                font-weight: bold;
                border-radius: 6px;
                min-width: 80px;
                min-height: 32px;
            }
            QPushButton:hover { 
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #2563eb, stop:1 #1d4ed8);
            }
            QPushButton:pressed { 
                background-color: #1e40af;
            }
            QPushButton:disabled {
                background-color: #e5e7eb;
                color: #9ca3af;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                padding: 6px 8px;
                border: 1px solid #d1d5db;
                border-radius: 6px;
                background-color: white;
                font-size: 9px;
                min-height: 24px;
            }
            QProgressBar {
                border: 1px solid #d1d5db;
                border-radius: 8px;
                text-align: center;
                font-weight: bold;
                height: 24px;
                font-size: 10px;
                background-color: #f3f4f6;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #3b82f6, stop:1 #8b5cf6);
                border-radius: 7px;
                margin: 1px;
            }
            QTabWidget::pane {
                border: 1px solid #d1d5db;
                border-radius: 8px;
                background: white;
            }
            QTabBar::tab {
                background-color: #f3f4f6;
                color: #6b7280;
                padding: 8px 16px;
                margin-right: 2px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                font-weight: bold;
                font-size: 9px;
            }
            QTabBar::tab:selected {
                background-color: white;
                color: #1f2937;
            }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        self.main_tabs = QTabWidget()
        
        recon_tab = self.create_reconstruction_tab()
        camera_tab = self.create_camera_tab()
        
        self.main_tabs.addTab(recon_tab, "Flash 剂量重建")
        self.main_tabs.addTab(camera_tab, "相机控制")

        main_layout.addWidget(self.main_tabs)
        central_widget.setLayout(main_layout)

        if not ASTRA_AVAILABLE:
            QMessageBox.warning(
                self, "警告",
                "ASTRA工具箱未正确安装。某些功能可能不可用。"
            )

    def create_reconstruction_tab(self):
        tab = QWidget()
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        
        left_panel = self.create_parameter_panel()
        self.viz_widget = VisualizationWidget()
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(self.viz_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        
        screen_width = QApplication.desktop().screenGeometry().width()
        left_width = min(480, int(screen_width * 0.25))
        splitter.setSizes([left_width, screen_width - left_width])
        
        layout.addWidget(splitter)
        tab.setLayout(layout)
        return tab

    def create_camera_tab(self):
        tab = QWidget()
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.camera_panel = CameraControlPanel()
        self.camera_panel.status_update.connect(self.update_status)
        
        scroll_left = QScrollArea()
        scroll_left.setWidgetResizable(True)
        scroll_left.setWidget(self.camera_panel)
        scroll_left.setMaximumWidth(550)
        
        self.camera_image_viewer = CameraImageViewer()
        
        # 设置相机视图引用，建立CameraControlPanel与CameraImageViewer的连接
        self.camera_panel.set_camera_viewer(self.camera_image_viewer)
        
        # 同时将相机视图引用传递给STM控制器
        self.camera_panel.stm_controller.camera_viewer = self.camera_image_viewer
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(scroll_left)
        splitter.addWidget(self.camera_image_viewer)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([450, 800])
        
        layout.addWidget(splitter)
        tab.setLayout(layout)
        return tab

    def create_parameter_panel(self):
        panel = QWidget()
        panel.setMinimumWidth(400)
        panel.setMaximumWidth(500)
        
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(5)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        content = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(8)
        
        layout.addWidget(self.create_data_group())
        layout.addWidget(self.create_geometry_group())
        layout.addWidget(self.create_reconstruction_group())
        layout.addStretch()
        
        content.setLayout(layout)
        scroll.setWidget(content)
        
        main_layout.addWidget(scroll, 1)
        main_layout.addWidget(self.create_control_group(), 0)
        main_layout.addWidget(self.create_progress_group(), 0)

        panel.setLayout(main_layout)
        return panel

    def create_data_group(self):
        group = QGroupBox("数据设置")
        layout = QGridLayout()
        layout.setVerticalSpacing(6)
        layout.setHorizontalSpacing(8)

        self.data_dir_edit = QLineEdit("Signalfolder")
        data_browse_btn = QPushButton("...")
        data_browse_btn.setMaximumWidth(40)
        data_browse_btn.clicked.connect(self.browse_data_dir)

        self.signal_key_edit = QLineEdit("HydratedElectronSignal")

        self.max_files_spin = NoScrollSpinBox()
        self.max_files_spin.setMinimum(0)
        self.max_files_spin.setMaximum(10000)
        self.max_files_spin.setValue(0)
        self.max_files_spin.setSpecialValueText("无限制")

        # === 新增部分：校准文件选择 ===
        self.flat_field_edit = QLineEdit()
        self.flat_field_edit.setPlaceholderText("亮场(I0)图像路径 (可选)")
        flat_browse = QPushButton("...")
        flat_browse.setMaximumWidth(40)
        flat_browse.clicked.connect(lambda: self.browse_file(self.flat_field_edit))

        self.dark_field_edit = QLineEdit()
        self.dark_field_edit.setPlaceholderText("暗场(Idark)图像路径 (可选)")
        dark_browse = QPushButton("...")
        dark_browse.setMaximumWidth(40)
        dark_browse.clicked.connect(lambda: self.browse_file(self.dark_field_edit))
        
        # === 新增部分：几何校正 ===
        self.cor_spin = NoScrollDoubleSpinBox()
        self.cor_spin.setRange(-50.0, 50.0)
        self.cor_spin.setSingleStep(0.5)
        self.cor_spin.setValue(0.0)
        self.cor_spin.setSuffix(" px")
        self.cor_spin.setToolTip("旋转中心偏移量：正值向右平移，负值向左")

        self.preprocess_checkbox = QCheckBox("启用预处理")
        self.preprocess_checkbox.setChecked(False)
        self.preprocess_checkbox.stateChanged.connect(self.toggle_preprocess_options)

        self.preprocess_group = QGroupBox("预处理选项")
        preprocess_layout = QGridLayout()
        preprocess_layout.setVerticalSpacing(4)
        preprocess_layout.setHorizontalSpacing(6)

        self.filter_type_combo = NoScrollComboBox()
        self.filter_type_combo.addItems(["gaussian", "median"])

        self.noise_filter_strength_slider = NoScrollSlider(Qt.Horizontal)
        self.noise_filter_strength_slider.setRange(0, 100)
        self.noise_filter_strength_slider.setValue(30)
        self.noise_filter_label = QLabel("30%")
        self.noise_filter_label.setMinimumWidth(35)
        self.noise_filter_strength_slider.valueChanged.connect(
            lambda v: self.noise_filter_label.setText(f"{v}%")
        )

        cb_layout1 = QHBoxLayout()
        self.beam_hardening_checkbox = QCheckBox("束硬化")
        self.scatter_checkbox = QCheckBox("散射")
        cb_layout1.addWidget(self.beam_hardening_checkbox)
        cb_layout1.addWidget(self.scatter_checkbox)
        
        cb_layout2 = QHBoxLayout()
        self.bad_pixel_checkbox = QCheckBox("坏像素")
        self.strip_removal_checkbox = QCheckBox("条纹")
        cb_layout2.addWidget(self.bad_pixel_checkbox)
        cb_layout2.addWidget(self.strip_removal_checkbox)

        self.normalize_checkbox = QCheckBox("归一化")
        self.normalize_checkbox.setChecked(True)

        self.normalize_method_combo = NoScrollComboBox()
        self.normalize_method_combo.addItems(["minmax", "zscore", "log"])
        
        self.unet_checkbox = QCheckBox("U-Net去噪")
        self.unet_checkbox.setChecked(False)
        self.unet_checkbox.setEnabled(UNET_AVAILABLE)
        if not UNET_AVAILABLE:
            self.unet_checkbox.setToolTip("需要安装PyTorch")
            
        self.unet_model_edit = QLineEdit()
        self.unet_model_edit.setPlaceholderText("模型路径(可选)")
        self.unet_model_browse = QPushButton("...")
        self.unet_model_browse.setMaximumWidth(40)
        self.unet_model_browse.clicked.connect(self.browse_unet_model)
        self.unet_model_edit.setEnabled(False)
        self.unet_model_browse.setEnabled(False)
        self.unet_checkbox.stateChanged.connect(
            lambda: self.unet_model_edit.setEnabled(self.unet_checkbox.isChecked())
        )
        self.unet_checkbox.stateChanged.connect(
            lambda: self.unet_model_browse.setEnabled(self.unet_checkbox.isChecked())
        )

        row = 0
        preprocess_layout.addWidget(QLabel("滤波:"), row, 0)
        preprocess_layout.addWidget(self.filter_type_combo, row, 1)
        preprocess_layout.addWidget(self.noise_filter_strength_slider, row, 2)
        preprocess_layout.addWidget(self.noise_filter_label, row, 3)
        
        row += 1
        preprocess_layout.addLayout(cb_layout1, row, 0, 1, 4)
        
        row += 1
        preprocess_layout.addLayout(cb_layout2, row, 0, 1, 4)
        
        row += 1
        preprocess_layout.addWidget(self.normalize_checkbox, row, 0)
        preprocess_layout.addWidget(self.normalize_method_combo, row, 1, 1, 3)
        
        row += 1
        preprocess_layout.addWidget(self.unet_checkbox, row, 0, 1, 4)
        
        row += 1
        preprocess_layout.addWidget(self.unet_model_edit, row, 0, 1, 3)
        preprocess_layout.addWidget(self.unet_model_browse, row, 3)

        self.preprocess_group.setLayout(preprocess_layout)

        # === 重新布局 ===
        row = 0
        layout.addWidget(QLabel("目录:"), row, 0)
        layout.addWidget(self.data_dir_edit, row, 1, 1, 2)
        layout.addWidget(data_browse_btn, row, 3)
        
        row += 1
        layout.addWidget(QLabel("信号键:"), row, 0)
        layout.addWidget(self.signal_key_edit, row, 1, 1, 3)
        
        row += 1
        layout.addWidget(QLabel("文件数:"), row, 0)
        layout.addWidget(self.max_files_spin, row, 1, 1, 3)

        # 新增布局行
        row += 1
        layout.addWidget(QLabel("亮场(I0):"), row, 0)
        layout.addWidget(self.flat_field_edit, row, 1, 1, 2)
        layout.addWidget(flat_browse, row, 3)

        row += 1
        layout.addWidget(QLabel("暗场(Id):"), row, 0)
        layout.addWidget(self.dark_field_edit, row, 1, 1, 2)
        layout.addWidget(dark_browse, row, 3)

        row += 1
        layout.addWidget(QLabel("中心偏移:"), row, 0)
        layout.addWidget(self.cor_spin, row, 1)

        row += 1
        layout.addWidget(self.preprocess_checkbox, row, 0, 1, 4)
        
        row += 1
        layout.addWidget(self.preprocess_group, row, 0, 1, 4)

        self.toggle_preprocess_options(False)
        group.setLayout(layout)
        return group

    # === 需要在 CTReconstructionGUI 类中添加这个辅助函数 ===
    def browse_file(self, line_edit):
        fname, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "Images (*.tif *.tiff *.png *.bmp *.jpg)")
        if fname:
            line_edit.setText(fname)

    def create_geometry_group(self):
        group = QGroupBox("几何参数")
        layout = QGridLayout()

        self.angle_per_slice_edit = QLineEdit("1.0")
        self.pixel_size_edit = QLineEdit("0.1319")

        self.vol_size_spin = NoScrollSpinBox()
        self.vol_size_spin.setMinimum(50)
        self.vol_size_spin.setMaximum(1000)
        self.vol_size_spin.setValue(300)

        self.phantom_size_edit = QLineEdit("54")

        layout.addWidget(QLabel("角度(°):"), 0, 0)
        layout.addWidget(self.angle_per_slice_edit, 0, 1)
        layout.addWidget(QLabel("像素(mm):"), 1, 0)
        layout.addWidget(self.pixel_size_edit, 1, 1)
        layout.addWidget(QLabel("分辨率:"), 2, 0)
        layout.addWidget(self.vol_size_spin, 2, 1)
        layout.addWidget(QLabel("模体(mm):"), 3, 0)
        layout.addWidget(self.phantom_size_edit, 3, 1)

        group.setLayout(layout)
        return group

    def create_reconstruction_group(self):
        group = QGroupBox("重建参数")
        layout = QGridLayout()

        self.iterations_spin = NoScrollSpinBox()
        self.iterations_spin.setMinimum(1)
        self.iterations_spin.setMaximum(1000)
        self.iterations_spin.setValue(150)

        self.algorithm_combo = NoScrollComboBox()
        algorithms = ["SIRT3D_CUDA", "CGLS3D_CUDA", "FDK_CUDA"] if ASTRA_AVAILABLE else ["FBP", "SIRT"]
        self.algorithm_combo.addItems(algorithms)

        layout.addWidget(QLabel("迭代:"), 0, 0)
        layout.addWidget(self.iterations_spin, 0, 1)
        layout.addWidget(QLabel("算法:"), 1, 0)
        layout.addWidget(self.algorithm_combo, 1, 1)

        group.setLayout(layout)
        return group

    def create_control_group(self):
        group = QGroupBox("控制")
        layout = QHBoxLayout()
        layout.setSpacing(5)

        self.start_btn = QPushButton("开始")
        self.start_btn.setStyleSheet("background-color: #27ae60;")
        self.start_btn.clicked.connect(self.start_reconstruction)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.setStyleSheet("background-color: #e74c3c;")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_reconstruction)

        self.save_btn = QPushButton("保存")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_results)

        layout.addWidget(self.start_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.save_btn)

        group.setLayout(layout)
        return group

    def create_progress_group(self):
        group = QGroupBox("进度")
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(4)

        self.progress_bar = QProgressBar()
        self.status_label = QLabel("就绪")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 10px; font-weight: bold; color: #2c3e50;")

        self.log_text = QTextEdit()
        self.log_text.setMaximumHeight(100)
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("""
            QTextEdit {
                background-color: #f8f9fa;
                border: 1px solid #dee2e6;
                border-radius: 3px;
                font-family: 'Courier New', monospace;
                font-size: 8px;
                padding: 2px;
            }
        """)

        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)
        layout.addWidget(self.log_text)

        group.setLayout(layout)
        return group

    def toggle_preprocess_options(self, enabled: bool):
        self.preprocess_group.setEnabled(enabled)

    def browse_data_dir(self):
        dir_path = QFileDialog.getExistingDirectory(
            self, "选择数据目录",
            self.data_dir_edit.text() if os.path.exists(self.data_dir_edit.text()) else ""
        )
        if dir_path:
            self.data_dir_edit.setText(dir_path)
            
    def browse_unet_model(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择U-Net模型文件", "",
            "PyTorch模型 (*.pth *.pt);;所有文件 (*)"
        )
        if file_path:
            self.unet_model_edit.setText(file_path)

    def get_reconstruction_params(self) -> ReconstructionParams:
        unet_model_path = self.unet_model_edit.text() if self.unet_model_edit.text() else None
        
        return ReconstructionParams(
            data_dir=self.data_dir_edit.text(),
            signal_key=self.signal_key_edit.text(),
            max_files=None if self.max_files_spin.value() == 0 else self.max_files_spin.value(),
            angle_per_slice=float(self.angle_per_slice_edit.text()),
            pixel_size=float(self.pixel_size_edit.text()),
            vol_size=self.vol_size_spin.value(),
            phantom_size=float(self.phantom_size_edit.text()),
            iterations=self.iterations_spin.value(),
            algorithm=self.algorithm_combo.currentText(),
            enable_gpu=ASTRA_AVAILABLE,
            memory_optimization=True,
            enable_preprocessing=self.preprocess_checkbox.isChecked(),
            noise_filter_strength=self.noise_filter_strength_slider.value() / 100.0,
            filter_type=self.filter_type_combo.currentText(),
            correct_beam_hardening=self.beam_hardening_checkbox.isChecked(),
            correct_scatter=self.scatter_checkbox.isChecked(),
            correct_bad_pixels=self.bad_pixel_checkbox.isChecked(),
            remove_stripes=self.strip_removal_checkbox.isChecked(),
            enable_normalization=self.normalize_checkbox.isChecked(),
            normalize_method=self.normalize_method_combo.currentText(),
            enable_unet=self.unet_checkbox.isChecked(),
            unet_model_path=unet_model_path,
            
            # === 新增：读取 UI 值 ===
            flat_field_path=self.flat_field_edit.text() if self.flat_field_edit.text() else None,
            dark_field_path=self.dark_field_edit.text() if self.dark_field_edit.text() else None,
            center_offset=self.cor_spin.value()
            # ======================
        )

    def validate_parameters(self, params: ReconstructionParams) -> Tuple[bool, str]:
        try:
            if not os.path.exists(params.data_dir):
                return False, f"数据目录不存在: {params.data_dir}"

            files = [f for f in os.listdir(params.data_dir)
                     if f.endswith('.mat') or f.endswith('.npz')]
            if not files:
                return False, f"未在目录中找到MAT或NPZ文件: {params.data_dir}"

            if params.angle_per_slice <= 0:
                return False, "每层角度必须大于0"

            if params.pixel_size <= 0:
                return False, "像素尺寸必须大于0"

            if params.phantom_size <= 0:
                return False, "模体尺寸必须大于0"
                
            if params.enable_unet and params.unet_model_path:
                if not os.path.exists(params.unet_model_path):
                    return False, f"U-Net模型文件不存在: {params.unet_model_path}"

            return True, "参数验证成功"

        except Exception as e:
            return False, f"参数验证错误: {str(e)}"

    def start_reconstruction(self):
        if not ASTRA_AVAILABLE:
            QMessageBox.critical(
                self, "错误",
                "ASTRA工具箱不可用。无法执行重建。"
            )
            return

        try:
            params = self.get_reconstruction_params()

            valid, message = self.validate_parameters(params)
            if not valid:
                QMessageBox.critical(self, "参数错误", message)
                return

            self.last_params = params

            self.reconstruction_thread = ReconstructionThread(params)
            self.reconstruction_thread.progress_update.connect(self.progress_bar.setValue)
            self.reconstruction_thread.status_update.connect(self.update_status)
            self.reconstruction_thread.reconstruction_complete.connect(
                self.on_reconstruction_complete
            )
            self.reconstruction_thread.error_occurred.connect(self.on_reconstruction_error)

            self.reconstruction_thread.start()

            self.set_reconstruction_running(True)
            self.progress_bar.setValue(0)
            self.log_text.append(f"[{time.strftime('%H:%M:%S')}] 开始重建...")
            self.log_text.append(f"[{time.strftime('%H:%M:%S')}] 算法: {params.algorithm}")
            self.log_text.append(f"[{time.strftime('%H:%M:%S')}] 迭代次数: {params.iterations}")

        except Exception as e:
            logger.error(f"启动重建失败: {e}", exc_info=True)
            QMessageBox.critical(self, "错误", f"启动重建失败: {str(e)}")

    def stop_reconstruction(self):
        if self.reconstruction_thread and self.reconstruction_thread.isRunning():
            reply = QMessageBox.question(
                self, "确认停止",
                "确定要停止当前重建吗?所有进度将丢失。",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )

            if reply == QMessageBox.Yes:
                self.reconstruction_thread.request_stop()

                if not self.reconstruction_thread.wait(5000):
                    self.reconstruction_thread.terminate()
                    self.reconstruction_thread.wait()

                self.set_reconstruction_running(False)
                self.update_status("重建已停止")
                self.log_text.append(f"[{time.strftime('%H:%M:%S')}] 重建已停止")

    def on_reconstruction_complete(self, rec_data: np.ndarray, processed_data: np.ndarray,
                                   stats: Dict):
        try:
            self.set_reconstruction_running(False)
            self.save_btn.setEnabled(True)

            self.viz_widget.update_reconstruction_data(rec_data, processed_data, stats)

            completion_msg = f"""重建完成!

统计信息:
- 数据尺寸: {stats['shape']}
- 内存使用: {stats['memory_usage_mb']:.1f} MB
- 值域范围: [{stats['min_value']:.4f}, {stats['max_value']:.4f}]
- 平均值: {stats['mean_value']:.4f}
- 标准差: {stats['std_value']:.4f}
"""

            self.log_text.append(f"[{time.strftime('%H:%M:%S')}] 重建完成!")
            self.log_text.append(f"[{time.strftime('%H:%M:%S')}] 数据形状: {stats['shape']}")
            self.log_text.append(
                f"[{time.strftime('%H:%M:%S')}] 内存使用: {stats['memory_usage_mb']:.1f} MB"
            )

            QMessageBox.information(self, "成功", completion_msg)

        except Exception as e:
            logger.error(f"处理重建完成失败: {e}", exc_info=True)
            QMessageBox.critical(
                self, "错误",
                f"处理重建结果失败: {str(e)}"
            )

    def on_reconstruction_error(self, error_msg: str):
        self.set_reconstruction_running(False)
        self.log_text.append(f"[{time.strftime('%H:%M:%S')}] 错误: {error_msg}")

        error_dialog = QMessageBox()
        error_dialog.setIcon(QMessageBox.Critical)
        error_dialog.setWindowTitle("重建错误")
        error_dialog.setText("重建过程中发生错误:")
        error_dialog.setDetailedText(error_msg)
        error_dialog.exec_()

    def set_reconstruction_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

        if not running:
            self.progress_bar.setValue(0)

    def update_status(self, status: str):
        self.status_label.setText(status)
        self.log_text.append(f"[{time.strftime('%H:%M:%S')}] {status}")

        cursor = self.log_text.textCursor()
        cursor.movePosition(cursor.End)
        self.log_text.setTextCursor(cursor)

    def save_results(self):
        if self.viz_widget.reconstruction_data is None:
            QMessageBox.warning(self, "警告", "没有可保存的重建结果")
            return

        filename, _ = QFileDialog.getSaveFileName(
            self, "保存重建结果", "recon_volume.npz",
            "NumPy文件 (*.npz);;所有文件 (*)"
        )

        if filename:
            try:
                save_data = {
                    'reconstruction': self.viz_widget.reconstruction_data,
                    'processed': self.viz_widget.processed_data,
                    'stats': self.viz_widget.stats_data,
                    'parameters': self.last_params.to_dict() if self.last_params else {}
                }

                np.savez_compressed(filename, **save_data)

                QMessageBox.information(self, "成功", f"结果已保存到: {filename}")
                self.log_text.append(f"[{time.strftime('%H:%M:%S')}] 结果已保存: {filename}")

            except Exception as e:
                logger.error(f"保存结果失败: {e}", exc_info=True)
                QMessageBox.critical(self, "错误", f"保存失败: {str(e)}")

    def closeEvent(self, event):
        """处理窗口关闭事件"""
        if self.reconstruction_thread and self.reconstruction_thread.isRunning():
            reply = QMessageBox.question(
                self, "确认退出",
                "重建正在进行中。确定要退出吗?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )

            if reply == QMessageBox.No:
                event.ignore()
                return

            self.reconstruction_thread.request_stop()
            if not self.reconstruction_thread.wait(3000):
                self.reconstruction_thread.terminate()

        # 清理相机控制资源
        if hasattr(self, 'camera_panel'):
            self.camera_panel.cleanup()

        self.viz_widget.cleanup()
        event.accept()


# ============================================================================
# 主入口点
# ============================================================================

def main():
    """主应用程序入口点"""
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    app = QApplication(sys.argv)

    app.setApplicationName("3D Flash 剂量重建系统")
    app.setApplicationVersion("2.5.0")
    app.setOrganizationName("广东省新兴激光等离子体技术研究院")

    font = QFont("Microsoft YaHei UI", 9)
    if font.family() == "Microsoft YaHei UI":
        app.setFont(font)
    else:
        font = QFont("SimHei", 9)
        app.setFont(font)

    try:
        window = CTReconstructionGUI()
        window.show()

        logger.info("3D Flash 剂量重建系统启动成功")
        
        welcome_msg = """
欢迎使用3D Flash剂量重建系统
        """
        QMessageBox.information(window, "欢迎", welcome_msg.strip())

        sys.exit(app.exec_())

    except Exception as e:
        logger.error(f"应用程序启动失败: {e}", exc_info=True)
        QMessageBox.critical(
            None, "启动错误",
            f"应用程序启动失败: {str(e)}"
        )
        sys.exit(1)

if __name__ == '__main__':
    main()