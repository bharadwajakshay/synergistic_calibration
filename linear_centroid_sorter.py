import numpy as np
from sklearn.linear_model import RANSACRegressor
from sklearn.base import clone
import copy
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

class LinearCentroidSorter:
    def __init__(self):
        self.minimum_samples = 3
        residual_threshold_2d = 10
        self.residual_threshold_3d = 2
        
        self.ransac_2d = RANSACRegressor(
            min_samples=self.minimum_samples, 
            residual_threshold=residual_threshold_2d,
            random_state=30
        )
        self.ransac_3d = RANSACRegressor(
            min_samples=self.minimum_samples, 
            residual_threshold=self.residual_threshold_3d,
            random_state=30
        )     
        
        
    def get_ordered_line_2d(self, centroids_2d):
        """
        Fits a line to 2D image points, removes outliers, and orders them Bottom-to-Top.
        """
        points = np.array(centroids_2d)
        if len(points) < 3:
            return points # Not enough points for RANSAC

        # RANSAC requires X and y. For vertical-ish lines (lanes), 
        # fitting x = f(y) is often more stable than y = f(x).
        X = points[:, 1].reshape(-1, 1) # Y-coordinates (Rows)
        y = points[:, 0]                # X-coordinates (Cols)

        self.ransac_2d.fit(X, y)
        inlier_mask = self.ransac_2d.inlier_mask_

        # Extract Inliers
        inliers = points[inlier_mask]
        outliers = points[~inlier_mask]

        if len(inliers) == 0:
            print("2D RANSAC found no inliers.")
            return np.array([])

        # ORDERING:
        # In images, "Closest" usually means "Highest Y value" (Bottom of image).
        # We sort descending by Y (index 1).
        # (This assumes camera is upright. If camera is upside down, reverse this).
        sorted_indices = np.argsort(inliers[:, 1])[::-1]
        ordered_inliers = inliers[sorted_indices]
        
        self.plot_ransac_results(points, ransac_model=self.ransac_2d,ordered_inliers= ordered_inliers, )
        print(f"2D Image: Found {len(inliers)} inliers from {len(points)} points.")
        return ordered_inliers
    
    
    def get_ordered_lines_3d_RANSAC(self, centroids_3d):
        """
        Iteratively fits lines to 3D LiDAR points (using XY for fitting, XYZ for sorting).
        Returns a list of arrays, where each array is a detected line/lane 
        ordered by distance from the sensor.
        """
        points = np.array(centroids_3d)
        
        # Validation check
        if len(points) < self.minimum_samples:
            return [points] if len(points) > 0 else []

        remaining_points = copy.deepcopy(points)
        detected_lines = []
        
        # We loop until we run out of enough points to form a line
        while len(remaining_points) >= self.minimum_samples:
            # operate on X, Y for line fitting (Ground Plane)
            X_ground = remaining_points[:, :2] 

            # Fit RANSAC
            # Note: We try to fit y = f(x). If the line is vertical (constant x), 
            # standard linear regression struggles. 
            # A robust production implementation might check for verticality or use PCA.
            try:
                self.ransac_3d.fit(X_ground[:, 0].reshape(-1, 1), X_ground[:, 1])
            except ValueError:
                # This catches empty inputs or alignment errors
                break

            inlier_mask = self.ransac_3d.inlier_mask_
            num_inliers = np.sum(inlier_mask)

            # Stop if the 'line' found is too small to be significant
            if num_inliers < self.minimum_samples:
                break

            # 1. Extract the Line (Inliers)
            line_points = remaining_points[inlier_mask]

            # 2. ORDERING (using full XYZ)
            # Calculate Euclidean distance from sensor (0,0,0) for every point
            distances = np.linalg.norm(line_points, axis=1)
            
            # Sort by distance (Ascending: Closest -> Farthest)
            sorted_indices = np.argsort(distances)
            ordered_line = line_points[sorted_indices]
            
            # Add to our list of lines
            detected_lines.append(ordered_line)
            
            print(f"3D LiDAR: Found Line {len(detected_lines)} with {len(ordered_line)} objects.")

            # 3. PEELING (Remove these points from the cloud)
            # We keep only the outliers for the next iteration
            remaining_points = remaining_points[~inlier_mask]

        self.plot_ransac3d_results(points,detected_lines)
        return detected_lines
    
    
    
    def order_3d_line_PCA(self, centroids_3d):
        points = np.array(centroids_3d)
        if len(points) < 3:
            return points

        # 1. Fit Line (using PCA for robust 3D direction)
        # PCA is better than RANSAC slope here because it gives us a 
        # normalized 3D vector (vx, vy, vz) representing the lane direction.
        pca = PCA(n_components=1)
        pca.fit(points)
        
        # The principal component is the direction vector of the line
        line_vector = pca.components_[0]  # Shape (3,)
        
        # 2. Project all points onto this vector
        # scalar_projection = dot(point, vector)
        # This gives us the distance "along the line" relative to the mean
        projections = np.dot(points, line_vector)
        
        # 3. Sort by these scalar projections
        sorted_indices = np.argsort(projections)
        ordered_line = points[sorted_indices]
        
        # 4. CRITICAL: Ensure "Closest to Sensor" is first
        # PCA direction is arbitrary (it could point North or South).
        # We check which end of the sorted line is closer to the origin (0,0,0).
        dist_start = np.linalg.norm(ordered_line[0])
        dist_end = np.linalg.norm(ordered_line[-1])
        
        if dist_start > dist_end:
            # The line is sorted Farthest -> Closest, so flip it
            ordered_line = ordered_line[::-1]
            
        print(f"Sorted {len(ordered_line)} points along vector {line_vector}")
        return ordered_line
    
    
    
    def get_ordered_lines_3d(self, centroids_3d):
        
        def fit_line_pca(points):
            centroid = np.mean(points, axis=0)
            _, _, Vt = np.linalg.svd(points - centroid)
            direction = Vt[0]
            return centroid, direction / np.linalg.norm(direction)

        def point_line_distance(points, p0, d):
            diff = points - p0

            if points.shape[1] == 2:
                # 2D case: cross product is scalar
                return np.abs(diff[:, 0] * d[1] - diff[:, 1] * d[0])

            else:
                # 3D case
                return np.linalg.norm(np.cross(diff, d), axis=1)

        
        points = np.asarray(centroids_3d)

        if len(points) < self.minimum_samples:
            return [points] if len(points) > 0 else []

        remaining = points.copy()
        detected_lines = []

        while len(remaining) >= self.minimum_samples:
            best_inliers = None
            best_count = 0

            for _ in range(100):  # RANSAC iterations
                sample_idx = np.random.choice(
                    len(remaining), self.minimum_samples, replace=False
                )
                sample_xy = remaining[sample_idx, :2]

                p0, d = fit_line_pca(sample_xy)

                distances = point_line_distance(remaining[:, :2], p0, d)
                inliers = distances < self.residual_threshold_3d
                count = np.sum(inliers)

                if count > best_count:
                    best_count = count
                    best_inliers = inliers

            if best_inliers is None or best_count < self.minimum_samples:
                break

            line_points = remaining[best_inliers]

            # Order using full XYZ distance from sensor
            #dists = np.linalg.norm(line_points, axis=1)
            #ordered_line = line_points[np.argsort(dists)]
            ordered_line = self.order_3d_line_PCA(line_points)

            detected_lines.append(ordered_line)
            print(f"3D LiDAR: Found Line {len(detected_lines)} with {len(ordered_line)} objects.")

            remaining = remaining[~best_inliers]

        self.plot_ransac3d_results(points, detected_lines)
        return detected_lines


    def plot_ransac_results(self,original_points, ordered_inliers, ransac_model):
        """
        Visualizes the RANSAC line fitting and sorting order.
        
        Args:
            original_points: (N, 2) array of [x, y]
            ordered_inliers: (M, 2) array of inliers sorted by distance (bottom-to-top)
            ransac_model: The fitted sklearn RANSACRegressor object
        """
        plt.figure(figsize=(10, 8))
        
        # 1. Plot Outliers (All points first, in grey)
        plt.scatter(original_points[:, 0], original_points[:, 1], 
                    color='lightgrey', label='Outliers / Noise', s=50, edgecolors='black')

        # 2. Plot Inliers (The Sorted Ones, in Blue)
        # We use the ordered list to ensure we match the sorting logic
        plt.scatter(ordered_inliers[:, 0], ordered_inliers[:, 1], 
                    color='blue', label='Inliers (Lane)', s=100, edgecolors='white')

        # 3. Annotate Sorting Order
        # This verifies that Index 0 is indeed the point at the bottom of the image
        for i, point in enumerate(ordered_inliers):
            plt.annotate(str(i), (point[0], point[1]), 
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=12, color='white', fontweight='bold',
                        bbox=dict(boxstyle="circle,pad=0.3", fc="red", ec="none", alpha=0.7))

        # 4. Plot the RANSAC Line
        # Since we fit x = f(y), we generate a range of Y values to predict X
        y_min, y_max = original_points[:, 1].min(), original_points[:, 1].max()
        line_y = np.linspace(y_min - 50, y_max + 50, 100).reshape(-1, 1)
        
        # Predict X based on these Y values
        line_x = ransac_model.predict(line_y)
        
        plt.plot(line_x, line_y, color='limegreen', linewidth=3, label='RANSAC Line Model')

        # Formatting for Image Coordinates
        plt.gca().invert_yaxis()  # Standard Image coords: (0,0) is top-left
        plt.title(f"RANSAC Lane Detection & Sorting\n(0 = Closest to Camera/Bottom)")
        plt.xlabel("X Pixel")
        plt.ylabel("Y Pixel")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig("centroind_Linear_2d.png")
        
        
    def plot_ransac3d_results(self,original_points, ordered_inliers):
        """
        Visualizes the RANSAC line fitting and sorting order.
        
        Args:
            original_points: (N, 2) array of [x, y]
            ordered_inliers: (M, 2) array of inliers sorted by distance (bottom-to-top)
            ransac_model: The fitted sklearn RANSACRegressor object
        """
        plt.figure(figsize=(10, 8))
        
        colors = ['red', 'blue', 'green', 'black', 'megenta']
        
        # 1. Plot Outliers (All points first, in grey)
        plt.scatter(original_points[:, 0], original_points[:, 1], 
                    color='lightgrey', label='Outliers / Noise', s=50, edgecolors='black')

        for ii, each_sorted_centroid in enumerate(ordered_inliers):
            # 2. Plot Inliers (The Sorted Ones, in Blue)
            # We use the ordered list to ensure we match the sorting logic
            plt.scatter(each_sorted_centroid[:, 0], each_sorted_centroid[:, 1], 
                        color=colors[ii], label='Inliers (Lane)', s=100, edgecolors='white')

            # 3. Annotate Sorting Order
            # This verifies that Index 0 is indeed the point at the bottom of the image
            for i, point in enumerate(each_sorted_centroid):
                plt.annotate(str(i), (point[0], point[1]), 
                            xytext=(5, 5), textcoords='offset points',
                            fontsize=12, color='white', fontweight='bold',
                            bbox=dict(boxstyle="circle,pad=0.3", fc="red", ec="none", alpha=0.7))

        # Formatting for Image Coordinates
        plt.gca().invert_yaxis()  # Standard Image coords: (0,0) is top-left
        plt.title(f"RANSAC Lane Detection & Sorting\n(0 = Closest to Camera/Bottom)")
        plt.xlabel("X Pixel")
        plt.ylabel("Y Pixel")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.savefig("centroind_Linear_3d.png")