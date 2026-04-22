import numpy as np 
import cv2 
import scipy.ndimage 
import logging 
from scipy.fftpack import fft, ifft, fftshift 

# 配置日志 
logger = logging.getLogger(__name__) 

class CTImagePreprocessor: 
    """ 
    3D Flash 剂量重建系统的图像预处理模块 
    实现：通道分离 -> 暗场/亮场校正 -> OD转换 -> 几何校正 -> 环形伪影去除 -> 降噪 
    """ 

    def __init__(self): 
        self.params = { 
            'channel': 'G',              # 敏感通道: 'R', 'G', 'B' 或 'gray' 
            'center_offset': 0.0,        # 旋转中心偏移量 (像素) 
            'bilateral_sigma_color': 0.1,# 双边滤波颜色空间标准差 
            'bilateral_sigma_space': 5,  # 双边滤波坐标空间标准差 
            'ring_filter_width': 30,     # 去环形伪影的滤波宽度 
            'pixel_saturation': 255.0,   # 像素饱和值 
        } 
        # 缓存亮场和暗场，避免重复加载 
        self.flat_field = None 
        self.dark_field = None 

    def update_params(self, new_params: dict): 
        """更新处理参数""" 
        self.params.update(new_params) 

    def set_calibration_data(self, flat_field_img, dark_field_img): 
        """ 
        设置亮场(I0)和暗场(Idark)图像 
        flat_field_img: 未照射时的图像 (即 I0) 
        dark_field_img: 盖上镜头盖时的图像 (热噪声) 
        """ 
        if flat_field_img is not None: 
            self.flat_field = self._extract_channel(flat_field_img).astype(np.float32) 
        if dark_field_img is not None: 
            self.dark_field = self._extract_channel(dark_field_img).astype(np.float32) 
        logger.info("校准数据 (I0, Idark) 已更新") 

    def _extract_channel(self, image): 
        """提取对辐射变色最敏感的通道""" 
        if len(image.shape) == 2: 
            return image 
        
        # OpenCV 默认读取是 BGR 
        if self.params['channel'] == 'B': 
            return image[:, :, 0] 
        elif self.params['channel'] == 'G': 
            return image[:, :, 1] # 通常辐射变色胶片/凝胶对绿色最敏感 
        elif self.params['channel'] == 'R': 
            return image[:, :, 2] 
        else: # gray 
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) 

    def optical_density_conversion(self, projection_data): 
        """ 
        Step 1: 比尔-朗伯定律转换 (光强 -> 光学密度) 
        OD = -log((I - Idark) / (I0 - Idark)) 
        """ 
        # 提取通道 
        I = self._extract_channel(projection_data).astype(np.float32) 
        
        # 默认回退：如果没有提供亮/暗场，使用简单的 log(I0/I) 估算 
        # 假设 I0 是图像中的最大值（背景），Idark 为 0 
        if self.flat_field is None: 
            I0 = np.max(I) if np.max(I) > 0 else 255.0 
            Idark = 0.0 
        else: 
            I0 = self.flat_field 
            Idark = self.dark_field if self.dark_field is not None else 0.0 

        # 防止除零和负数 
        epsilon = 1e-6 
        
        numerator = I - Idark 
        denominator = I0 - Idark 
        
        # 消除负值（噪声导致） 
        numerator[numerator < 0] = 0 
        denominator[denominator < epsilon] = epsilon # 防止分母为0 
        
        transmission = numerator / denominator 
        
        # 限制透过率在 (0, 1] 之间 
        transmission = np.clip(transmission, epsilon, 1.0) 
        
        # 计算 OD 
        od_map = -np.log(transmission) 
        
        return od_map 

    def remove_ring_artifacts(self, sinogram, sigma=3.0): 
        """ 
        Step 2: 环形伪影去除 (基于正弦图域的垂直条纹滤除) 
        参考文献: Münch et al. (2009) 的简化版 - 均值减法 
        """ 
        # 假设 sinogram 形状为 (Angles, Detectors) 或 (Angles, Width) 
        # 环形伪影在正弦图上表现为垂直直线 
        
        # 1. 计算沿角度方向的均值 (得到伪影的轮廓) 
        mean_profile = np.mean(sinogram, axis=0) 
        
        # 2. 对该轮廓进行高斯平滑 (得到低频背景) 
        smooth_profile = scipy.ndimage.gaussian_filter(mean_profile, sigma) 
        
        # 3. 计算高频部分 (即条纹/伪影) 
        high_pass_structure = mean_profile - smooth_profile 
        
        # 4. 从每一行投影中减去这个高频条纹 
        corrected_sino = sinogram - high_pass_structure[np.newaxis, :] 
        
        return corrected_sino 

    def denoise_image(self, image): 
        """ 
        Step 3: 边缘保持去噪 (双边滤波) 
        保留剂量梯度的陡峭边缘，同时去除内部散斑噪声 
        """ 

        
        sigma_color = self.params['bilateral_sigma_color'] 
        sigma_space = self.params['bilateral_sigma_space'] 

        denoised = cv2.bilateralFilter(image, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space) 
        
        return denoised 

    def correct_center_of_rotation(self, image, shift_val): 
        """ 
        Step 4: 旋转中心 (COR) 几何校正 
        对投影进行亚像素平移 
        """ 
        if abs(shift_val) < 0.01: 
            return image 
        
        # 使用 scipy 进行亚像素平移 
        # mode='nearest' 填充边界，避免产生黑色边缘 
        corrected = scipy.ndimage.shift(image, [0, shift_val], mode='nearest') 
        
        return corrected 

    def preprocess_volume(self, raw_projections, progress_callback=None): 
        """ 
        主执行管道：处理整个 3D 数据堆栈 
        raw_projections: (N_angles, Height, Width) 的 3D numpy 数组 
        """ 
        logger.info("开始预处理流程...") 
        n_angles, height, width = raw_projections.shape 
        processed_data = np.zeros_like(raw_projections, dtype=np.float32) 


        for i in range(n_angles): 
            # 获取单张投影 
            proj = raw_projections[i] 
            
            # A. OD 转换 (关键物理步骤) 
            od_img = self.optical_density_conversion(proj) 
            
            # B. 几何校正 (COR) 
            if self.params['center_offset'] != 0: 
                od_img = self.correct_center_of_rotation(od_img, self.params['center_offset']) 
                
            # C. 空间去噪 (保留边缘) 
            od_img = self.denoise_image(od_img) 
            
            processed_data[i] = od_img 
            
            if progress_callback and i % 10 == 0: 
                progress_callback(int(i / n_angles * 50)) 


        
        logger.info("开始去除环形伪影...") 
        for h in range(height): 
            # 提取一个正弦图 (所有角度，同一高度) 
            sinogram = processed_data[:, h, :] 
            
            # 执行去条纹算法 
            cleaned_sino = self.remove_ring_artifacts(sinogram) 
            
            # 放回数据堆栈 
            processed_data[:, h, :] = cleaned_sino 
            
            if progress_callback and h % 5 == 0: 
                progress_val = 50 + int(h / height * 50) 
                progress_callback(progress_val) 

        logger.info("预处理完成") 
        return processed_data