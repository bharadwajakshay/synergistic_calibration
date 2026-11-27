import numpy as np
import cv2
import torch
import open3d as o3d
import matplotlib.pyplot as plt

# display points on image

def displayPointsOnImage(ptCld, color, origImage,filename,centroid=None,segment=True):

    """
    # ptCLD = Nx6 where 0:3 = xyz
                    and  3:6 = RGB
    # Image = HXWx3 where 3 = RGB
    # P = 4x3 => [R|t]
    """

    '''
    Step1: Get the 2D image pts from 3D points
    Step2: Filter 3D and 3D points
    Step3: Show the points on the image
    '''

    # PLOT points of the image over the image

    image = np.copy(origImage)


 
    for idx in range(1,ptCld.shape[0]):
        image[ptCld[idx,1],ptCld[idx,0]] = (color[idx][2],color[idx][1],color[idx][0])
        image = cv2.circle(image,(ptCld[idx,0],ptCld[idx,1]),radius=1,color=(255,0,0),thickness=-1)

    if centroid is not None:
        for idx in range(0,centroid.shape[0]):
            image = cv2.circle(image,(centroid[idx,0],centroid[idx,1]),radius=5,color=(255,255,255),thickness=-1)
    
    if not segment:
        image = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)

    cv2.imwrite(filename,image)

def visualize_yolop_segmentation(img, da_seg_out, ll_seg_out):
    h, w = img.shape[:2]

    da_mask = torch.argmax(da_seg_out, dim=1)[0][:h, :w]
    ll_mask = torch.argmax(ll_seg_out, dim=1)[0][:h, :w]

    da_mask = da_mask.cpu().numpy().astype(bool)
    ll_mask = ll_mask.cpu().numpy().astype(bool)

    vis = img.copy()

    # BGR colors
    vis[da_mask] = (0.6 * vis[da_mask] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    vis[ll_mask] = (0.6 * vis[ll_mask] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)

    return vis


NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck'
]

def visualize_detections(image, det_out, conf_thres=0.3, max_det=100):
    """
    det_out: tuple from YOLOP (pred, aux)
    pred shape: [1, N, 6] -> [x1,y1,x2,y2,conf,cls]
    """
    vis = image.copy()
    h, w = image.shape[:2]

    pred = det_out[0]          # [1, N, 6]
    pred = pred[0]             # [N, 6]

    if pred.numel() == 0:
        return vis

    # Confidence filter
    keep = pred[:, 4] > conf_thres
    pred = pred[keep]

    if pred.shape[0] == 0:
        return vis

    # Optional: limit number of boxes (VERY important)
    if pred.shape[0] > max_det:
        scores = pred[:, 4]
        topk = torch.topk(scores, max_det).indices
        pred = pred[topk]

    for row in pred:
        x1, y1, x2, y2, conf, cls = row

        x1 = int(x1.clamp(0, w - 1))
        x2 = int(x2.clamp(0, w - 1))
        y1 = int(y1.clamp(0, h - 1))
        y2 = int(y2.clamp(0, h - 1))

        conf = float(conf)

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"vehicle {conf:.2f}",
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    return vis


def visualize_prediction_pcd(points, labels, file_name, car_class_id=10):
    """
    Args:
        points: (N, 3) array of points
        labels: (N,) array of integer labels
        file_name: Output path
        car_class_id: The specific integer ID for 'Car' in your dataset 
                      (SemanticKITTI=10, NuScenes=17 usually)
    """
    # 1. Create Open3D PointCloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])

    # 2. Generate Colors
    # Start by making EVERY point Gray [0.5, 0.5, 0.5]
    # shape: (N, 3)
    colors = np.ones((points.shape[0], 3)) * 0.7 
    
    # 3. Highlight Cars
    # Find indices where the label matches the car class
    is_car = (labels == car_class_id)
    
    # Set those specific points to Red [1, 0, 0]
    colors[is_car] = [1, 0, 0] 

    # 4. Assign colors to point cloud
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 5. Visualize
    o3d.io.write_point_cloud(file_name, pcd)


import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

class NonBlockingVisualizer:
    def __init__(self, title="3D Centroids Viewer"):
        # 1. Initialize the Window ONCE
        self.app = gui.Application.instance
        self.app.initialize()
        self.window = self.app.create_window(title, 1024, 768)
        
        # 2. Setup Scene
        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.window.add_child(self.scene_widget)
        
        # 3. Create Materials (Re-use these for performance)
        self.mat_pcd = rendering.MaterialRecord()
        self.mat_pcd.shader = "defaultUnlit"
        self.mat_pcd.point_size = 3.0
        
        self.mat_sphere = rendering.MaterialRecord()
        self.mat_sphere.shader = "defaultLit"
        self.mat_sphere.base_color = [1.0, 0.0, 0.0, 1.0] # Red

    def update(self, pcd, centroids_objects):
        # --- FIX: WIPE SCENE BY RE-CREATING IT ---
        # Instead of self.scene_widget.scene.clear_geometry(), we replace the scene.
        # This forces Open3D to destroy the old labels that 'clear_geometry' might miss.
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        
        # 1. Add Point Cloud
        # Note: You might need to re-set the background color if you had a custom one
        # self.scene_widget.scene.set_background([0, 0, 0, 1]) 
        self.scene_widget.scene.add_geometry("cloud", pcd, self.mat_pcd)

        # 2. Add Centroids and Labels
        for idx, each in enumerate(centroids_objects):
            # Create Sphere
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.5)
            sphere.translate(each.centroid)
            
            # Add Sphere
            self.scene_widget.scene.add_geometry(f"c_{idx}", sphere, self.mat_sphere)
            
            # Add Label
            self.scene_widget.scene.add_3d_label(each.centroid, str(idx))

        # 3. Camera Setup
        # Only do this if you want the camera to "snap" to the object every frame.
        # If you want to rotate manually while it plays, comment this out!
        # bounds = pcd.get_axis_aligned_bounding_box()
        # self.scene_widget.setup_camera(60, bounds, bounds.get_center())

        # 4. Tick
        keep_running = self.app.run_one_tick()
        return keep_running

    def close(self):
        self.app.quit()