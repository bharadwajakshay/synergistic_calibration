import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
import torchvision.transforms.functional as F
import numpy as np
from collections import defaultdict
import cv2
import colorsys
import hashlib
from semantic_objects import ObjectGeometry, SceneObjects, SemanticObject
from scipy.spatial import ConvexHull
from typing import List, Tuple

class InstanceImgSeg():
    def __init__(self, method='maskrcnn'):
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        self.image_width = None
        self.image_height = None
        
        if 'maskrcnn' in  method.lower():
            weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            self.model = maskrcnn_resnet50_fpn_v2(weights=weights)
            self.model = self.model.to(device=self.device)
            self.model.eval()
            self.preprocess = weights.transforms()
        else:
            print('The requested backbone is not supported yet')
            exit(-1)
            

    def segment_image(self, image):
        
        self.image_height = image.height
        self.image_width = image.width
        
        batch = [self.preprocess(image)]
        
        batch = [img.to(self.device) for img in batch]

        with torch.no_grad():
            prediction = self.model(batch)[0]

        return prediction
    
    def visualize_segmetnation(self, image, prediction):
        # Convert original image to uint8 tensor for drawing
        img_uint8 = torch.as_tensor(np.array(image)).permute(2, 0, 1)

        # Filter out low-confidence predictions
        score_threshold = 0.95
        bool_masks = prediction['masks'] > 0.8  # Soft masks to binary
        bool_masks = bool_masks[prediction['scores'] > score_threshold].squeeze(1)
        boxes = prediction['boxes'][prediction['scores'] > score_threshold]

        # Draw results
        output_image = draw_segmentation_masks(img_uint8, bool_masks, alpha=0.5)
        #output_image = draw_bounding_boxes(output_image, boxes, colors="red")

        # Display
        F.to_pil_image(output_image).show()

    def filter_predictions(self, prediction, object_classes_coco):
        self.object_classes_coco = object_classes_coco

        filter_mask_score = prediction['scores'].cpu().numpy() > 0.9
        filter_mask_classes = np.isin(prediction['labels'].cpu().numpy(),np.asarray(list(self.object_classes_coco.keys())))
        mask = np.logical_and(filter_mask_score, filter_mask_classes)
        prediction['masks'] = prediction['masks'][mask]
        prediction['labels'] = prediction['labels'][mask]
        prediction['scores'] = prediction['scores'][mask]
        prediction['boxes'] = prediction['boxes'][mask]
        return prediction

    '''
    def get_centroids_for_each_class(self, prediction):
        centroids = defaultdict(list)

        if self.object_classes_coco is None:
            print("The filter is not initialized. Please filter the predictions first")
            return(-1)
        for each in self.object_classes_coco:
            class_mask = np.isin(prediction['labels'].cpu().numpy(), each)
            class_masks = prediction['masks'][class_mask]

            for each_mask in class_masks:
                mask_y, mask_x = np.where(each_mask.cpu().numpy().squeeze(0)>0)
                centroids[each].append([mask_y.mean(), mask_x.mean()])


        return centroids
    '''
    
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
    
    def get_centroids_for_each_class(self, prediction, dataset='kitti'):
        # Initialize centroids with descriptive keys from your dict
        centroids = defaultdict(list)
        scene = SceneObjects()

        if self.object_classes_coco is None:
            print("The filter is not initialized. Please filter the predictions first")
            return -1

        # Labels from the model (as numpy array)
        pred_labels = prediction['labels'].cpu().numpy()
        pred_masks = prediction['masks']

        # Iterate through the dictionary to find matching instances
        for class_id, class_name in self.object_classes_coco.items():
            # Get indices where the prediction matches the current COCO ID
            indices = np.where(pred_labels == class_id)[0]
            
            # Extract corresponding masks
            class_masks = pred_masks[indices]

            for each_mask in class_masks:
                # Squeeze to handle (1, H, W) or (H, W) shapes
                mask_np = each_mask.cpu().numpy().squeeze()
                mask_y, mask_x = np.where(mask_np > 0)
                
                if len(mask_x) > 0: # Ensure mask is not empty
                    # Store using the descriptive class_name (e.g., 'car')
                    points = np.asarray([mask_y,mask_x]).T
                    geom = ObjectGeometry(point_count = points.shape[0],
                                              height = (mask_y.max()-mask_y.min()),
                                              width = (mask_x.max()-mask_x.min()),
                                              footprint_area= self.calculate_xy_hull(points),
                                              vertical_extent= (mask_y.min(),mask_y.max()),
                                              aspect_ratio=  (mask_y.max()-mask_y.min())/ (mask_x.max()-mask_x.min()+1e-6))
                    obj = SemanticObject(label=class_name,
                                         centroid=[mask_y.mean(), mask_x.mean()],
                                         points = points,
                                         geom=geom)
                    
                    scene.objects.append(obj)
        
        if dataset == 'spidey_sense':
            min = self.image_height
            remove_idx = None
            for idx,each in enumerate(scene.objects):
                #print("Filtering out the car centroid")
                if each.centroid[0] < min:
                    min = each.centroid[0]
                    remove_idx = idx
                    
            _ = scene.objects.pop(remove_idx)
                
        '''
        car_list = np.array(centroids['car'])
        min_row_idx = np.argmin(car_list[:,0])
        filered_car_list = np.delete(car_list,min_row_idx,axis=0) 
        centroids['car'] = filered_car_list.tolist()
        '''

        return scene

    
    def plot_centroids(self, image, centroids, prediction, score_threshold=0.5):
        # 1. Prepare the base segmented image using Torchvision
        # Ensure image is a uint8 tensor [C, H, W]
        img_tensor = torch.as_tensor(np.array(image), dtype=torch.uint8).permute(2, 0, 1)
        
        # Threshold masks: squeeze(1) handles the [N, 1, H, W] -> [N, H, W] mismatch
        masks = prediction['masks'].squeeze(1) > 0.5
        
        # Only draw masks if they exist to prevent errors
        if masks.any():
            segmented_img_tensor = draw_segmentation_masks(img_tensor, masks, alpha=0.5)
        else:
            segmented_img_tensor = img_tensor

        # 2. Convert to NumPy (HWC) once for OpenCV drawing
        canvas = segmented_img_tensor.permute(1, 2, 0).cpu().numpy()
        #canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR) # OpenCV likes BGR

        # 3. Define a Color Map for classes
        # Uses a hash of the class name to generate a unique, consistent color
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

        # 4. Draw Centroids
        for centroid_num, each in enumerate(centroids.objects):
            class_name = each.label
            
            if class_name in self.object_classes_coco.values():
                color = get_color(int(hashlib.md5(class_name.encode()).hexdigest(),16)%17)
                # Assuming coord is (y, x), cv2.circle needs (x, y)
                center = (int(each.centroid[1]), int(each.centroid[0]))
                cv2.circle(canvas, center, radius=15, color=color, thickness=-1)
                cv2.putText(canvas,f"{centroid_num}",center,cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # Convert back to RGB before returning
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
                    
        


            

