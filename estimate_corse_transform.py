import cv2
import numpy as np
from itertools import combinations, permutations, product
from tqdm import tqdm
import multiprocessing as mp
from collections import defaultdict
import copy
from linear_centroid_sorter import LinearCentroidSorter
from typing import List
from semantic_objects import ObjectGeometry, SemanticObject, SceneObjects
import colorsys
import hashlib
import open3d as o3d
import matplotlib.pyplot as plt
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from visualize import NonBlockingVisualizer



class CoarseTEstimator():
    def __init__(self):
        pass

        self.tracked_pairs = [] 
        self.tracked_pose = np.eye(4)

    def set_scene(self,centroids_3d: defaultdict, centroids_2d: defaultdict, pt_cld:np.array, img: np.array, K: np.array, dist_coeffs = None):
        self.centroids_3d = centroids_3d
        self.centroids_2d = centroids_2d
        self.K = K
        self.pt_cld = o3d.geometry.PointCloud()
        self.pt_cld.points = o3d.utility.Vector3dVector(pt_cld[:,:3])
        self.image = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        if dist_coeffs is None: 
            self.dist_coeffs = np.zeros((4, 1))
        else:
            self.dist_coeffs = dist_coeffs
        self.linear_centroids = LinearCentroidSorter()
        #self.visualize = NonBlockingVisualizer()

    def clear_scene(self):
        self.centroids_3d = None
        self.centroids_2d = None
        self.K = None
        self.pt_cld = None

        self.image = None
        
        self.dist_coeffs = None

        self.linear_centroids = LinearCentroidSorter()


    def visualize_with_labels(self, centroids_objects):
        """
        pcd: o3d.geometry.PointCloud
        centroids_objects: list of objects with a .centroid attribute (x, y, z)
        """
        pcd = self.pt_cld

        # 1. Initialize the App
        gui.Application.instance.initialize()
        window = gui.Application.instance.create_window("Centroids & Labels", 1024, 768)
        
        # 2. Create the Scene Widget
        scene_widget = gui.SceneWidget()
        scene_widget.scene = rendering.Open3DScene(window.renderer)
        window.add_child(scene_widget)
        
        # 3. Add the main Point Cloud
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = 3.0
        scene_widget.scene.add_geometry("main_cloud", pcd, mat)

        # 4. Add Centroids and Text Labels
        for idx, each in enumerate(centroids_objects):
            # -- Add the Centroid Point --
            # We create a tiny sphere to represent the centroid clearly
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.1) # Adjust radius as needed
            sphere.paint_uniform_color([1, 0, 0]) # Red
            sphere.translate(each.centroid)
            
            # We give each sphere a unique name
            mat_sphere = rendering.MaterialRecord()
            mat_sphere.shader = "defaultLit"
            scene_widget.scene.add_geometry(f"centroid_{idx}", sphere, mat_sphere)
            
            # -- Add the 3D Text Label --
            # add_3d_label(position, text)
            scene_widget.add_3d_label(each.centroid, str(idx))

        # 5. Setup Camera
        bounds = pcd.get_axis_aligned_bounding_box()
        scene_widget.setup_camera(60, bounds, bounds.get_center())

        # 6. Run
        gui.Application.instance.run()
        
    def sort_key_2d(self, o: SemanticObject):
        ymax = o.geom.vertical_extent[1] if o.geom and o.geom.vertical_extent else -np.inf
        return (-ymax, o.centroid[0])
    
    def sort_key_3d(self, o: SemanticObject):
        return (o.centroid[2], o.centroid[0])  # Z first, then X
    
    def score_hypothesis(self, pairs):
        """
        pairs: list of (obj2d, obj3d)
        """
        score = 0.0

        # 1. Vertical ordering consistency
        for (o2d_a, o3d_a), (o2d_b, o3d_b) in combinations(pairs, 2):
            if o2d_a.geom.vertical_extent and o2d_b.geom.vertical_extent:
                ya = o2d_a.geom.vertical_extent[1]
                yb = o2d_b.geom.vertical_extent[1]

                za = o3d_a.centroid[2]
                zb = o3d_b.centroid[2]

                if (ya > yb) == (za < zb):
                    score += 1.0

        # 2. Relative distance ratio consistency
        if len(pairs) >= 3:
            d2d = []
            d3d = []
            for (o2d_a, o3d_a), (o2d_b, o3d_b) in combinations(pairs, 2):
                d2d.append(np.linalg.norm(np.asarray(o2d_a.centroid) - np.asarray(o2d_b.centroid)))
                d3d.append(np.linalg.norm(o3d_a.centroid - o3d_b.centroid))

            d2d = np.array(d2d)
            d3d = np.array(d3d)
            ratio_error = np.std(d2d / (d3d + 1e-6))
            score -= ratio_error

        return score
    
    def filter_2d_centroids(self, o: SemanticObject,
                      min_pixels=200,
                      min_height_px=20):
        if o.geom.point_count < min_pixels:
            return False
        if o.geom.height is not None and o.geom.height < min_height_px:
            return False
        return True
    
    def filter_3d_centroids(self, o: SemanticObject,
                      min_points=50,
                      max_range=30.0):
        if o.geom.point_count < min_points:
            return False
        if np.linalg.norm(o.centroid) > max_range:
            return False
        return True

    
    def plot_2d_centroids(self,filtered_centroids):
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
        
        image = copy.deepcopy(self.image)
        
        for centroid_num, each in enumerate(filtered_centroids.objects):
            class_name = each.label

            color = get_color(int(hashlib.md5(class_name.encode()).hexdigest(),16)%17)
            # Assuming coord is (y, x), cv2.circle needs (x, y)
            center = (int(each.centroid[1]), int(each.centroid[0]))
            cv2.circle(image, center, radius=15, color=color, thickness=-1)
            cv2.putText(image,f"{centroid_num}",center,cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # Convert back to RGB before returning
        return image


    
    def get_hypothesis(self, top_k=5):
        """
        Returns:
            List of hypotheses, each hypothesis is a list of (SemanticObject2D, SemanticObject3D)
        """

        hypotheses = []

        objs2d_by_class = self.centroids_2d.by_class()
        objs3d_by_class = self.centroids_3d.by_class()

        for label, objs2d in objs2d_by_class.items():
            if label not in objs3d_by_class:
                continue

            objs3d = objs3d_by_class[label]

            # Sort canonically
            objs2d_sorted = sorted(objs2d, key=self.sort_key_2d)
            objs3d_sorted = sorted(objs3d, key=self.sort_key_3d)

            n2d, n3d = len(objs2d_sorted), len(objs3d_sorted)
            m = min(n2d, n3d)

            # Generate pairings (limit permutations!)
            for perm in permutations(objs3d_sorted, m):
                pairs = list(zip(objs2d_sorted[:m], perm))
                score = self.score_hypothesis(pairs)
                hypotheses.append((score, pairs))

        # Rank and return
        hypotheses.sort(key=lambda x: x[0], reverse=True)
        return [h for _, h in hypotheses[:top_k]]
    
    def farthest_point_sampling(self, objects: List, no_pts: int):
        
        if len(objects) <= no_pts:
            return objects

        centroids = np.array([o.centroid for o in objects])
        selected = [np.random.randint(len(objects))]
        distances = np.full(len(objects), np.inf)

        for _ in range(1, no_pts):
            last = centroids[selected[-1]]
            dist = np.linalg.norm(centroids - last, axis=1)
            distances = np.minimum(distances, dist)
            selected.append(np.argmax(distances))

        return [objects[i] for i in selected]
    
    def score_2d_anchor(self,o: SemanticObject):
        score = 0.0

        # Bigger in image → closer
        score += 0.5 * o.geom.point_count
        score += 2.0 * o.geom.height

        # Penalize extreme image edges (optional)
        cy, cx = o.centroid
        score -= 0.001 * abs(cx - 0.5 * self.image.shape[0])

        return score
    
    def select_4_image_anchors(self, centroid2d):
        objs = centroid2d.objects
        if len(objs) < 4:
            return None

        # Rank first (important!)
        objs = sorted(objs, key=self.score_2d_anchor, reverse=True)

        # Keep only top candidates to avoid FPS on junk
        objs = objs[:10]

        # FPS to get spatial spread
        anchors = self.farthest_point_sampling(objs, 4)
        return anchors
    
    def build_3d_candidate_pool(self,anchor_2d, centroid3d, max_candidates=5):
        candidates = []

        for o3d in centroid3d.get_objects_by_class(anchor_2d.label):
            # Size consistency score
            score = 0.0

            score += 0.6 * o3d.geom.point_count
            score -= 0.4 * np.linalg.norm(o3d.centroid)  # closer is better

            candidates.append((score, o3d))

        # Sort and keep only best few
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [o for _, o in candidates[:max_candidates]]
    

    def generate_class_consistent_combinations(self, anchors_2d, centroid3d):
        candidate_sets = []

        for o2d in anchors_2d:
            pool = self.build_3d_candidate_pool(o2d, centroid3d)
            if len(pool) == 0:
                return []
            candidate_sets.append(pool)

        combinations = []
        for combo in product(*candidate_sets):
            # Reject reused 3D objects
            if len(set(id(o) for o in combo)) < len(combo):
                continue
            combinations.append(combo)

        return combinations

    def canonical_pairing(self, anchors_2d, anchors_3d):
        a2d = sorted(anchors_2d, key=lambda o: o.centroid[1])  # x-axis
        a3d = sorted(anchors_3d, key=lambda o: o.centroid[0])  # x-axis in LiDAR

        return list(zip(a2d, a3d))
    
    def manual_pairing(self, anchors_2d, anchors_3d):
        self.visualize_with_labels(anchors_3d.objects)

        while True:
            try:
                # 1. Get and parse inputs
                img_input = input("Enter 2D indices (e.g., 0 5 2): ").split()
                lidar_input = input("Enter 3D indices (e.g., 1 4 3): ").split()

                # 2. Convert to integers and catch non-numeric errors
                img_idx = [int(i) for i in img_input]
                lidar_idx = [int(i) for i in lidar_input]

                # 3. Validate lengths
                if len(img_idx) != len(lidar_idx):
                    print(f"❌ Mismatch: {len(img_idx)} image indices vs {len(lidar_idx)} LiDAR indices.")
                    continue

                # 4. Check for out-of-bounds errors
                if any(i >= len(anchors_2d) for i in img_idx) or any(i >= len(anchors_3d.objects) for i in lidar_idx):
                    print("❌ Error: One or more indices are out of range.")
                    continue

                # 5. Successful selection
                anchors_2d_sel = [anchors_2d[i] for i in img_idx]
                anchors_3d_sel = [anchors_3d.objects[i] for i in lidar_idx]

                print(f"✅ Successfully paired {len(img_idx)} objects.")
                return list(zip(anchors_2d_sel, anchors_3d_sel))

            except ValueError:
                print("❌ Invalid input: Please enter numbers only.")
    
    def test_epnp(self, pairs):
        pts2d = np.array([o2d.centroid[::-1] for o2d, _ in pairs])
        pts3d = np.array([o3d.centroid for _, o3d in pairs])

        success, rvec, tvec = cv2.solvePnP(
            pts3d, pts2d,
            self.K, self.dist_coeffs,
            flags=cv2.SOLVEPNP_EPNP
        )

        if not success:
            return None

        # Reprojection error
        proj, _ = cv2.projectPoints(
            pts3d, rvec, tvec, self.K, self.dist_coeffs
        )

        err = np.mean(np.linalg.norm(proj.squeeze() - pts2d, axis=1))
        return err, rvec, tvec


    def solve_pnp_linear_sorting(self, seq, use_anchor_selection=True):
        # status codes: -1 = no valid detections, 0 = accumulating, 1 = estimated & flushed
        # use_anchor_selection=True  → FPS-based 4-anchor subset
        # use_anchor_selection=False → all filtered centroids presented for manual pairing

        valid_objects = []
        for each in self.centroids_2d.objects:
            if each.label == 'person':
                height, count = 1, 10
            else:
                height, count = 1, 20
            if self.filter_2d_centroids(each, count, height):
                valid_objects.append(each)

        centroid2d = SceneObjects()
        centroid2d.objects = valid_objects

        if centroid2d.scene_count() < 4:
            print(f"[{seq}] Not enough valid 2D objects ({centroid2d.scene_count()}), skipping frame.")
            return (-1, [])

        if use_anchor_selection:
            anchors_2d = self.select_4_image_anchors(centroid2d)
            if anchors_2d is None:
                print(f"[{seq}] Could not select image anchors, skipping frame.")
                return (-1, [])
        else:
            anchors_2d = centroid2d.objects
            print(f"[{seq}] Using all {len(anchors_2d)} filtered centroids (anchor selection disabled).")

        anchro_obj_2d = SceneObjects()
        anchro_obj_2d.objects = anchors_2d
        anchor_img = self.plot_2d_centroids(anchro_obj_2d)
        cv2.imwrite(f"/home/akshay/codebase/synergistic_calibration/results/anchor_centroids/anchor_centroids_{seq}.jpg", anchor_img)


        valid_3d_objects = []
        for each in self.centroids_3d.objects:
            count = 40 if each.label == 'person' else 100
            if self.filter_3d_centroids(each, count):
                valid_3d_objects.append(each)

        centroid3d = SceneObjects()
        centroid3d.objects = valid_3d_objects

        new_pairs = self.manual_pairing(anchors_2d, centroid3d)
        self.tracked_pairs.extend(new_pairs)

        total = len(self.tracked_pairs)
        print(f"[{seq}] Added {len(new_pairs)} pairs. Total accumulated: {total}/4")

        if total < 4:
            need = 4 - total
            print(f"[{seq}] Carrying forward — need {need} more correspondence(s) from next frame(s).")
            return (0, [])

        # Enough pairs — estimate and flush
        res = self.test_epnp(self.tracked_pairs)
        if res is None:
            print(f"[{seq}] EPnP failed with {total} pairs, keeping correspondences.")
            return (0, [])

        err, rvec, tvec = res
        print(f"[{seq}] EPnP succeeded (reproj={err:.2f}px). Flushing {total} accumulated pairs.")
        self.tracked_pairs = []

        return (1, [(err, rvec, tvec)])
        
        
    
'''
def solve_pnp_with_class_constraints(centroids_3d, centroids_2d, camera_matrix):
    """
    Solves PnP by ensuring 2D-3D correspondences stay within the same class.
    centroids_3d/2d: dict { 'car': [[x,y,z], ...], 'person': [[x,y,z], ...] }
    """
    dist_coeffs = np.zeros((4, 1))
    best_fit = {"rvec": None, "tvec": None, "score": 0, "inliers": 0}

    # 1. Identify common classes
    common_classes = list(set(centroids_3d.keys()) & set(centroids_2d.keys()))
    
    # 2. Define a schema for the minimal set (4 points total)
    # This logic picks classes that have at least one match
    schema = []
    available_counts = {c: min(len(centroids_3d[c]), len(centroids_2d[c])) for c in common_classes}
    
    # Simple schema builder: try to get 4 points total across available classes
    points_found = 0
    for c in common_classes:
        take = min(available_counts[c], 4 - points_found)
        schema.append((c, take))
        points_found += take
    
    if points_found < 4:
        print("Not enough total points across all classes to solve PnP.")
        return None

    # 3. Generate combinations for each class in the schema
    # Example: if schema is [('car', 3), ('person', 1)]
    class_combos_3d = []
    class_combos_2d = []
    
    for cls, count in schema:
        class_combos_3d.append(list(combinations(range(len(centroids_3d[cls])), count)))
        class_combos_2d.append(list(combinations(range(len(centroids_2d[cls])), count)))

    # 4. Iterate through the cross-product of combinations
    # This ensures we pick (3 cars + 1 person) from 3D and match with (3 cars + 1 person) from 2D
    for indices_3d in product(*class_combos_3d):
        # Flattened 3D points for this iteration
        pts_3d_set = []
        for i, (cls, count) in enumerate(schema):
            pts_3d_set.extend([centroids_3d[cls][idx] for idx in indices_3d[i]])
        pts_3d_set = np.array(pts_3d_set, dtype=np.float32)

        for indices_2d in product(*class_combos_2d):
            # For the 2D side, we must also permute WITHIN the class to find the match
            # But we only permute the indices of the same class
            perm_options = []
            for i, (cls, count) in enumerate(schema):
                perm_options.append(list(permutations(indices_2d[i])))
            
            for p_set in product(*perm_options):
                pts_2d_set = []
                for i, (cls, count) in enumerate(schema):
                    pts_2d_set.extend([centroids_2d[cls][idx] for idx in p_set[i]])
                pts_2d_set = np.array(pts_2d_set, dtype=np.float32)

                # 5. Solve PnP for this specific class-consistent assignment
                success, rvec, tvec = cv2.solvePnP(pts_3d_set, pts_2d_set, camera_matrix, dist_coeffs,flags=cv2.SOLVEPNP_EPNP)
                
                if success:
                    # 6. Global Validation
                    score = calculate_multi_class_confidence(
                        centroids_3d, centroids_2d, rvec, tvec, camera_matrix
                    )
                    
                    if score > best_fit["score"]:
                        best_fit.update({"rvec": rvec, "tvec": tvec, "score": score})

    return best_fit
'''