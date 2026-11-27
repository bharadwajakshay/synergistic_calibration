import torch
from mmengine import Config
from mmdet3d.registry import MODELS
from mmdet3d.utils import register_all_modules
from mmdet3d.structures import Det3DDataSample
import open3d as o3d
import numpy as np
from collections import defaultdict
from utils import *
import colorsys
import hashlib
from semantic_objects import SemanticObject, SceneObjects, ObjectGeometry
from typing import List, Tuple

from scipy.spatial import ConvexHull

class SegmentPointCloudCPVCNN:
    """
    Inference-only wrapper for SPVCNN from MMDet3D.
    Accepts in-memory LiDAR points (N,4) and returns semantic labels.
    Also allows writing colorized point cloud to PLY.
    """

    def __init__(self, config_path: str, checkpoint_path: str, device='cuda:0'):
        # 1. Register modules
        register_all_modules(init_default_scope=True)
        self.device = torch.device(device)

        # 2. Load config
        self.cfg = Config.fromfile(config_path)
        self.cfg.model.train_cfg = None 
        self.model = MODELS.build(self.cfg.model).to(device)

        # 3. Load checkpoint
        from mmengine.runner import load_checkpoint
        self.checkpoint = load_checkpoint(self.model, checkpoint_path, map_location=device)

        # 4. Define fallback palette first (to avoid AttributeError)
        default_palette = np.array([
            [255,0,0], [100, 230, 245], [30, 60, 150], [80, 30, 180], [100, 80, 250],
            [100, 150, 245], [255, 40, 200], [150, 30, 90], [255, 0, 255], [255, 150, 255],
            [75, 0, 75], [75, 0, 175], [0, 200, 255], [50, 120, 255], [0, 175, 0],
            [0, 60, 135], [80, 240, 150], [150, 240, 255], [0, 0, 255]
        ], dtype=np.uint8)

        # 5. Access nested metadata correctly
        if 'meta' in self.checkpoint and 'dataset_meta' in self.checkpoint['meta']:
            ds_meta = self.checkpoint['meta']['dataset_meta']
            self.model.dataset_meta = ds_meta
            self.classes = ds_meta.get('classes')
            self.palette = np.array(ds_meta.get('palette', default_palette))
        else:
            self.classes = ['car', 'bicycle', 'motorcycle', 'truck', 'bus', 'person', 
                            'bicyclist', 'motorcyclist', 'road', 'parking', 'sidewalk', 
                            'other-ground', 'building', 'fence', 'vegetation', 'trunck', 
                            'terrian', 'pole', 'traffic-sign']
            self.palette = default_palette
            self.model.dataset_meta = {'classes': self.classes, 'palette': self.palette}

        # 6. CRITICAL: Set to eval mode to fix "random labels"
        self.model.eval()
        
        # Ensure the attribute exists for the print and later use
        self.model.CLASSES = self.classes 
        print(f"Model initialized. Index 0 is: {self.model.CLASSES[0]}")
        
        self.segmented_scene = SceneObjects()
        
        
    def range_filter_idx(self, pts, min_range=2.0, max_range=50.0):
        """
        Filters points based on Euclidean distance from the origin (0,0,0).
        
        Args:
            pts: numpy array of shape (N, 3) or (N, 4)
            min_range: minimum distance in meters
            max_range: maximum distance in meters
        """
        # 1. Calculate squared distance (faster than calculating sqrt)
        # x^2 + y^2 + z^2
        dist_sq = np.sum(pts[:, :3]**2, axis=1)
        
        # 2. Apply range constraints using squared values
        # This avoids the expensive np.sqrt() operation
        mask = (dist_sq >= min_range**2) & (dist_sq <= max_range**2)
        
        # 3. Return the filtered points
        return mask



    def segment(self, pt_cld_np: np.ndarray):
        """
        Args:
            pt_cld_np: numpy array (N, 4) - x, y, z, intensity
        """
        device = next(self.model.parameters()).device
        
        # 1. Convert to tensor and wrap in a list (as expected by MMD3D)
        points = torch.from_numpy(pt_cld_np).float().to(device)
        points[:,3] = points[:,3] / points[:,3].max()


        # 2. Create DataSample WITHOUT manual attribute assignment
        data_sample = Det3DDataSample()
        data_sample._gt_pts_seg = torch.zeros(points.shape[0], dtype=torch.long, device=device)
        data_sample.set_metainfo({
            'num_pts_feats': points.shape[-1],
            'pcd_horizontal_flip': False,
            'pcd_vertical_flip': False,
            'box_type_3d': None})

        # 3. Pack for the preprocessor
        data_batch = {
            'inputs': {'points': [points]},
            'data_samples': [data_sample]
        }

        # 4. Preprocess (This handles the Sparse Voxelization for SPVCNN)
        # The preprocessor will only look for 'gt_pts_seg' if training=True
        data_batch = self.model.data_preprocessor(data_batch, training=False)

        # 5. Inference
        self.model.eval()
        with torch.no_grad():
            # Pass the preprocessed tensors directly
            results = self.model.predict(
                data_batch['inputs'],
                data_batch['data_samples']
            )[0]

        # 6. Extract results
        # MMD3D v1.x uses semantic_seg or pts_semantic_mask depending on config
        if hasattr(results.pred_pts_seg, 'semantic_seg'):
            return results.pred_pts_seg.semantic_seg.cpu().numpy()
        else:
            return results.pred_pts_seg.pts_semantic_mask.cpu().numpy()
        

    def write_colorized_ply(self, pt_cld: torch.Tensor, semantic_mask: torch.Tensor, filename: str):
        """
        Write a colorized point cloud to PLY file.

        Args:
            pt_cld: torch.Tensor of shape (N,4) - x,y,z,intensity
            semantic_mask: torch.Tensor of shape (N,) - predicted labels
            filename: str - path to save PLY file
        """
        pt_cld_np = pt_cld
        labels = semantic_mask

        # Map labels to colors using palette
        colors = self.palette[labels % len(self.palette)]  # handle unknown classes
        colors = colors.astype(np.float32) / 255.0  # normalize for Open3D

        # Create Open3D point cloud
        pcd_o3d = o3d.geometry.PointCloud()
        pcd_o3d.points = o3d.utility.Vector3dVector(pt_cld_np[:, :3])
        pcd_o3d.colors = o3d.utility.Vector3dVector(colors)
        
        self.point_cloud = pcd_o3d

        # Write to PLY
        o3d.io.write_point_cloud(filename, pcd_o3d)
        print(f"Colorized PLY saved to {filename}")
        
    def calculate_xy_hull(self, points: np.ndarray) -> Tuple[float, int]:
        """
        Calculates the Convex Hull area in the XY plane.
        
        Args:
            points: (N, 3) numpy array of LiDAR points
            
        Returns:
            (area, point_count)
        """
        # 1. Safety check: Convex hull requires at least 3 points
        if points is None or len(points) < 3:
            return 0.0, len(points) if points is not None else 0

        # 2. Project to XY plane (Take all rows, first 2 columns)
        xy_points = points[:, :2]

        try:
            # 3. Compute Hull
            hull = ConvexHull(xy_points)
            
            # ---------------------------------------------------------
            # CRITICAL SCIPY TRAP:
            # In 2D, hull.volume is the AREA of the polygon.
            # In 2D, hull.area is the PERIMETER of the polygon.
            # ---------------------------------------------------------
            return hull.volume, len(points)

        except Exception:
            # Fallback if points are collinear (form a straight line)
            return 0.0, len(points)
        
    def getCentroids(self,points,labels, ref_class):
        scene = SceneObjects()
        class_label_mapping =  self.checkpoint['meta']['dataset_meta']['label2cat']
        for key,val in class_label_mapping.items():
            if val in ref_class.values():
                idx = np.where(labels == key)
                filt_points = points[idx[0],:3]
                if len(filt_points) > 5:
                    all_centroids = getAllCentroids(filt_points)
                    for each_centroid in all_centroids:
                        geom = ObjectGeometry(point_count= each_centroid['points'].shape[0],
                                              height=each_centroid['points'][:,2].max() - each_centroid['points'][:,2].min(),
                                              footprint_area= self.calculate_xy_hull(each_centroid['points']),
                                              vertical_extent= (each_centroid['points'][:,2].min(),each_centroid['points'][:,2].max()),
                                              aspect_ratio= max(each_centroid['points'][:,0].ptp(), each_centroid['points'][:,1].ptp())/
                                              (each_centroid['points'][:,2].max() - each_centroid['points'][:,2].min()+1e-6))
                        obj = SemanticObject(label=val, 
                                             centroid=each_centroid['centroid'],
                                             points=each_centroid['points'],
                                             geom=geom)
                        
                        
                        scene.objects.append(obj)
                
        return(scene)
    
    def plot_centroids(self, centroids,filename):

        sphere_pcds = []
        
        def get_color(class_id):
            # The Golden Ratio conjugate helps spread out colors evenly
            golden_ratio_conjugate = 0.618033988749895
            
            # Generate a unique hue based on the class ID
            # We use (class_id * golden_ratio) % 1 to find a "gap" on the color wheel
            hue = (class_id * golden_ratio_conjugate) % 1
            
            # Convert HSV to RGB (Saturation 0.7 and Value 0.9 make it bright but not neon)
            rgb = colorsys.hsv_to_rgb(hue, 0.7, 0.5)
            
            # Convert to 0-255 scale for OpenCV/Torchvision
            return tuple(int(x * 255) for x in rgb)
        

        for i, obj in enumerate(centroids.objects):

            # 1. Create a sphere mesh (diameter 1m -> radius 0.5m)
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.25)
            
            # 2. Move sphere to the centroid location [x, y, z]
            sphere.translate(np.asarray(obj.centroid))
            
            # 3. Paint the sphere a specific color based on class
            # You can use a hash or a predefined color map here
            color = np.asarray(get_color(int(hashlib.md5(obj.label.encode()).hexdigest(),16)%17))/255 # Default Red
            sphere.paint_uniform_color(color)
            
            # 4. Convert mesh to point cloud to merge with self.point_cloud
            # Increase 'number_of_points' for a denser looking sphere
            sphere_pcd = sphere.sample_points_uniformly(number_of_points=1000)
            sphere_pcds.append(sphere_pcd)

        # 5. Merge all sphere point clouds with the original point cloud
        combined_pcd = self.point_cloud
        for s_pcd in sphere_pcds:
            combined_pcd += s_pcd

        # 6. Save the final merged cloud
        o3d.io.write_point_cloud(filename, combined_pcd)
        print(f"Point cloud with centroids saved to {filename}")
        
        return combined_pcd