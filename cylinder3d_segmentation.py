import torch
import numpy as np
from mmengine.config import Config
from mmengine.runner import load_checkpoint
from mmdet3d.registry import MODELS
from mmdet3d.structures import LiDARPoints
from mmengine.dataset import Compose
from mmengine.dataset import pseudo_collate
from mmdet3d.utils import register_all_modules

class SegmentPointCld_C3d:
    def __init__(self, config_path, chkpt_path, device='cuda:0'):
        register_all_modules(init_default_scope=True)
    
        self.cfg = Config.fromfile(config_path)
        self.cfg.model.train_cfg = None
        
        # Build Cylinder3D model
        self.model = MODELS.build(self.cfg.model)
        self.checkpoint = load_checkpoint(self.model, chkpt_path, map_location='cuda')
        
        if 'CLASSES' in self.checkpoint.get('meta', {}):
            self.model.CLASSES = self.checkpoint['meta']['CLASSES']
        
        self.model.to(device)
        self.model.eval()
        
    def segment(self, pt_cld):
        """
        pt_cld: numpy array of shape (N, 4) -> [x, y, z, intensity]
        """
        device = next(self.model.parameters()).device
    
        # 1. Prepare the label mapping array
        # Most Cylinder3D configs define this in the dataset section
        # We need a mapping for EVERY possible input label (usually 0-255)
        if hasattr(self.cfg, 'seg_label_mapping'):
            label_mapping = np.array(self.cfg.seg_label_mapping)
        else:
            # Fallback: identity mapping (no change) if not found
            label_mapping = np.arange(256)
            
        if pt_cld[:, 3].max() > 1.0:
            pt_cld[:, 3] = pt_cld[:, 3] / pt_cld[:, 3].max()
            
        # 1. Prepare data dictionary 
        # Cylinder3D requires 'points' and usually 'pts_semantic_mask' for the pipeline
        pts = LiDARPoints(pt_cld, points_dim=pt_cld.shape[1], attribute_dims=dict(intensity=3))
        
        data = dict(
            points=pts,
            # Placeholder metadata required by some transforms
            lidar_path='dummy_path',
            img_path=None,
            pts_semantic_mask=np.zeros(len(pt_cld), dtype=np.int64),
            box_type_3d=self.cfg.get('box_type_3d', 'LiDAR'),
            seg_label_mapping=label_mapping,
        )

        # 2. Filter pipeline
        # Cylinder3D pipelines often have 'PointSegClassMapping' - keep it if you want 
        # the labels mapped to nuScenes/Kitti competition categories.
        exclude_list = ['LoadPointsFromFile', 'LoadAnnotations3D', 'LoadPointsFromMultiSweeps']
        filtered_pipeline = [
            t for t in self.cfg.test_pipeline 
            if t['type'] not in exclude_list
        ]
        test_pipeline = Compose(filtered_pipeline)
        
        # 3. Process & Collate
        data = test_pipeline(data)
        data_batch = pseudo_collate([data])
    
        # 4. Move to device and Preprocess
        # This is where Cylinder3D converts Cartesian (XYZ) to Cylindrical (ρ, θ, z)
        data_batch['inputs'] = {k: [v.to(device) for v in val] if isinstance(val, list) else val.to(device) 
                               for k, val in data_batch['inputs'].items()}
        data_batch['data_samples'] = [d.to(device) for d in data_batch['data_samples']]
        
        # Internal MMDetection3D preprocessor handles voxelization
        data_batch = self.model.data_preprocessor(data_batch, training=False)
    
        # 5. Forward Pass
        with torch.no_grad():
            results = self.model.predict(data_batch['inputs'], data_batch['data_samples'])

        # 1. Extract the integer labels
        # results[0] is a SegDataSample
        pred_labels = results[0].pred_pts_seg.pts_semantic_mask.cpu().numpy()

        # 2. Get the palette from the model's metadata
        # MMDetection3D models usually store this in the data_preprocessor or metainfo
        if hasattr(self.model, 'dataset_meta'):
            palette = self.model.dataset_meta.get('palette', None)
        else:
            # Fallback to standard nuScenes palette if not found in model
            palette = [
                [0, 0, 0],       # noise
                [255, 120, 50],  # barrier
                [255, 192, 203], # bicycle
                [255, 255, 0],   # bus
                [0, 150, 245],   # car
                [0, 255, 255],   # construction_vehicle
                [255, 127, 0],   # motorcycle
                [255, 0, 0],     # pedestrian
                [255, 240, 150], # traffic_cone
                [135, 60, 0],    # trailer
                [160, 32, 240],  # truck
                [255, 0, 255],   # driveable_surface
                [139, 137, 137], # other_flat
                [75, 0, 75],     # sidewalk
                [150, 240, 80],  # terrain
                [230, 230, 250], # manmade
                [0, 175, 0]      # vegetation
            ]

        # 3. Convert labels to colors (N, 3)
        # Ensure palette is a numpy array for advanced indexing
        palette_np = np.array(palette)
        
        # Handle cases where pred_labels might contain an ignore_index (like 255)
        # We'll map unknown/ignore indices to black [0, 0, 0]
        valid_mask = pred_labels < len(palette_np)
        colors = np.zeros((len(pred_labels), 3), dtype=np.uint8)
        colors[valid_mask] = palette_np[pred_labels[valid_mask]]

        return pred_labels, colors