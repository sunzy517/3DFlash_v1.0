import numpy as np
import scipy.io as sio
import astra
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.signal import convolve2d
import glob
import os
import re
from mpl_toolkits.mplot3d import Axes3D
import gc
import time

class CTReconstructor3D:
    def __init__(self, angle_per_slice=1, pixel_size=0.1319):
        """
        Initialize 3D CT Reconstructor
        """
        self.angle_per_slice = angle_per_slice
        self.pixel_size = pixel_size
        
        try:
            # Simple test to check ASTRA
            test_vol_geom = astra.create_vol_geom(10, 10, 10)
            print("ASTRA Toolbox is properly loaded and functional.")
        except Exception as e:
            raise RuntimeError(f"ASTRA Toolbox is not properly installed: {e}")

    def natural_sort_key(self, filename):
        return [int(text) if text.isdigit() else text.lower()
                for text in re.split(r'(\d+)', filename)]

    def load_data(self, data_dir='Signalfolder', signal_key='HydratedElectronSignal', max_files=None):
        """
        Load projection data.
        Expected raw mat file shape: (Rows, Cols) -> Image
        Output data3D shape: (Rows, Cols, Angles)
        """
        print(f"Loading data from {data_dir}...")
        
        file_pattern = os.path.join(data_dir, '*.mat')
        mat_files = glob.glob(file_pattern)
        
        if not mat_files:
            # Try .npz as fallback
            file_pattern = os.path.join(data_dir, '*.npz')
            mat_files = glob.glob(file_pattern)
            
        if not mat_files:
            raise FileNotFoundError(f"No .mat or .npz files found in: {data_dir}")

        mat_files.sort(key=self.natural_sort_key)

        if max_files is not None:
            mat_files = mat_files[:max_files]
            print(f"Testing mode: limited to {max_files} files")

        num_files = len(mat_files)
        
        # Read first file to get shape
        first_file = mat_files[0]
        if first_file.endswith('.mat'):
            first_data = sio.loadmat(first_file)
            if signal_key not in first_data:
                 # Fallback: use variable name matching the filename or the first variable
                 keys = [k for k in first_data.keys() if not k.startswith('__')]
                 signal_key = keys[0]
                 print(f"Key not found, using first available key: {signal_key}")
            shape = first_data[signal_key].shape
        else:
            # npz support
            with np.load(first_file) as f:
                shape = f[f.files[0]].shape

        print(f"Projection dimensions: {shape} (Rows, Cols), Angles: {num_files}")
        
        data3D = np.zeros((shape[0], shape[1], num_files), dtype=np.float32)

        for i, fname in enumerate(mat_files):
            try:
                if fname.endswith('.mat'):
                    d = sio.loadmat(fname)[signal_key]
                else:
                    with np.load(fname) as f:
                        d = f[f.files[0]]
                data3D[:, :, i] = d.astype(np.float32)
            except Exception as e:
                print(f"Error reading {fname}: {e}")
            
            if (i+1) % 50 == 0:
                gc.collect()

        return data3D, shape

    def setup_geometry(self, image_shape, data3D, 
                       n_rows=300, n_cols=300, n_slices=300, 
                       water_phantom_size=54,
                       # 新增距离参数 (单位: mm)
                       source_origin=1000.0, 
                       origin_detector=500.0,
                       algorithm_type='parallel'): 
        """
        Setup geometry. 
        algorithm_type: 'cone' (for FDK) or 'parallel' (for SIRT/CGLS default)
        """
        print(f"Setting up geometry for type: {algorithm_type}...")
        
        num_angles = data3D.shape[2]
        angles = np.linspace(0, num_angles * self.angle_per_slice, num_angles, endpoint=False)
        angles_rad = np.deg2rad(angles)

        # Create Volume Geometry (Reconstruction Space)
        # (Y, X, Z) usually in ASTRA
        vol_geom = astra.create_vol_geom(n_rows, n_cols, n_slices,
                                         -water_phantom_size/2, water_phantom_size/2,
                                         -water_phantom_size/2, water_phantom_size/2,
                                         -water_phantom_size/2, water_phantom_size/2)

        # Create Projection Geometry
        # Rows = Height (v), Cols = Width (u)
        det_rows, det_cols = image_shape[0], image_shape[1]

        if algorithm_type == 'cone':
            # Cone beam geometry (Required for FDK)
            # create_proj_geom('cone', spacing_x, spacing_y, det_row_count, det_col_count, angles, dist_src_origin, dist_origin_det)
            proj_geom = astra.create_proj_geom('cone', 
                                               self.pixel_size, self.pixel_size,
                                               det_rows, det_cols,
                                               angles_rad,
                                               source_origin, origin_detector)
        else:
            # Parallel beam geometry
            # create_proj_geom('parallel3d', spacing_x, spacing_y, det_row_count, det_col_count, angles)
            proj_geom = astra.create_proj_geom('parallel3d',
                                               self.pixel_size, self.pixel_size,
                                               det_rows, det_cols,
                                               angles_rad)
            
        return vol_geom, proj_geom, angles_rad

    def reconstruct(self, data3D, vol_geom, proj_geom, iterations=150, algorithm='SIRT3D_CUDA'):
        """
        Perform 3D reconstruction. 
        Handles Data Layout and Algorithm specifics automatically.
        """
        print(f"Starting reconstruction using {algorithm}...")

        # 1. Determine Geometry Type based on algorithm name
        is_cone_beam = 'FDK' in algorithm or 'cone' in proj_geom['type']
        
        # 2. Prepare Data Layout
        # Original data3D: (Rows, Cols, Angles)
        
        if is_cone_beam:
            # Cone Beam / FDK expects: (Angles, Rows, Cols) - "Projection Stack"
            print("Formatting data for Cone Beam (Angles, Rows, Cols)...")
            proj_data = np.transpose(data3D, (2, 0, 1)).astype(np.float32)
            
            # Safety check for geometry consistency
            if proj_geom['type'] != 'cone':
                print("WARNING: Running FDK/Cone algorithm but geometry is Parallel!")
                print("Please update setup_geometry parameters.")
        else:
            # Parallel Beam (SIRT/CGLS) expects: (Rows, Angles, Cols) - "Sinogram Stack"
            print("Formatting data for Parallel Beam (Rows, Angles, Cols)...")
            proj_data = np.transpose(data3D, (0, 2, 1)).astype(np.float32)

        # 3. Memory Management IDs
        proj_id, rec_id, alg_id = None, None, None

        try:
            # Create Data Objects
            proj_id = astra.data3d.create('-proj3d', proj_geom, proj_data)
            rec_id = astra.data3d.create('-vol', vol_geom)

            # Configuration
            cfg = astra.astra_dict(algorithm)
            cfg['ReconstructionDataId'] = rec_id
            cfg['ProjectionDataId'] = proj_id

            # Create Algorithm
            alg_id = astra.algorithm.create(cfg)

            # 4. Run Reconstruction
            if 'FDK' in algorithm:
                # FDK is analytic, run only once (iterations param is ignored)
                print("Running FDK (Analytic)...")
                astra.algorithm.run(alg_id) 
            else:
                # Iterative algorithms (SIRT, CGLS, etc.)
                print(f"Running {algorithm} for {iterations} iterations...")
                # Run in batches to allow GC
                batch = 20
                for i in range(0, iterations, batch):
                    run_iter = min(batch, iterations - i)
                    astra.algorithm.run(alg_id, run_iter)
                    if (i + run_iter) % 50 == 0:
                        print(f"Progress: {i + run_iter} / {iterations}")
                        gc.collect()

            # Retrieve result
            rec = astra.data3d.get(rec_id)
            return rec

        except Exception as e:
            print(f"ASTRA Error: {e}")
            raise
        finally:
            # Cleanup ASTRA memory (Critical for GPU)
            if alg_id: astra.algorithm.delete(alg_id)
            if rec_id: astra.data3d.delete(rec_id)
            if proj_id: astra.data3d.delete(proj_id)
            gc.collect()

    # --- Visualization and Helper functions remain mostly the same ---
    
    def apply_filters(self, data, median_kernel_size=(3, 3), moving_avg_window=5):
        # Simplified filter
        return median_filter(data, size=median_kernel_size)

    def visualize_results(self, rec, save_figures=True, output_dir='reconstruction_results',
                          downsample_factor=2, show_plots=False):
        # Your original visualization code was fine, keeping it brief here
        print("Generating visualization...")
        if save_figures and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        if downsample_factor > 1:
            rec_vis = rec[::downsample_factor, ::downsample_factor, ::downsample_factor]
        else:
            rec_vis = rec
            
        # Basic center slices
        mid_z = rec_vis.shape[2] // 2
        plt.figure(figsize=(6,6))
        plt.imshow(rec_vis[:,:,mid_z], cmap='gray')
        plt.title("Center Slice (XY)")
        
        if save_figures:
            plt.savefig(os.path.join(output_dir, 'center_slice.png'))
        
        if not show_plots:
            plt.close()
            
        return rec_vis

    def save_results(self, rec, filename='recon_volume.npz'):
        np.savez_compressed(filename, reconstruction=rec)
        print(f"Saved to {filename}")