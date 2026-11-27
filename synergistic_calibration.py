from typing import Sequence
import numpy as np
import os
import sys
import csv
import open3d as o3d
import yaml
from scipy import spatial
from utils import *
from dataLoader import *
import glob
import cv2

from ptCldSegmentation import SegmentPointCloudCPVCNN
from segmentImg import SegmentImage, processImage
from visualize import *
from cylinder3d_segmentation import SegmentPointCld_C3d
from instance_img_seg import InstanceImgSeg
from PIL import Image
import torchvision.transforms.functional as F
from estimate_corse_transform import CoarseTEstimator

from semantic_objects import SemanticObject, SceneObjects
from pypcd4 import PointCloud
import pickle




dataset = 'spidey_sense'

K = np.array([1167.200611, 0, 1024.878515, 0, 1167.200611, 822.889919, 0, 0, 1]).reshape(3,3)
GT_RT = np.array([0.8250902629516339, 0.5649985156640278, 0.0016538681473516337, -0.033109889538085455,
  -0.009537978883749632, 0.011001800031875786, 0.9998939880581701, 0.08105870011033256,
  0.5649204235476151, -0.8250185680901394, 0.014466421992995082, -0.1016060340855804,
  0.0, 0.0, 0.0, 1.0]).reshape(4,4)

def rvec_tvec_to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.squeeze()
    return T

def rotation_to_rpy(R):
    """ZYX convention: yaw (z), pitch (y), roll (x). Returns degrees."""
    pitch = np.degrees(np.arctan2(-R[2, 0], np.sqrt(R[2, 1]**2 + R[2, 2]**2)))
    roll  = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw   = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw

def evaluate_transform(T_est, T_gt):
    R_est = T_est[:3, :3]
    R_gt  = T_gt[:3, :3]
    t_est = T_est[:3, 3]
    t_gt  = T_gt[:3, 3]

    # Overall rotation error
    R_err = R_gt.T @ R_est
    cos_angle = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    rot_err_deg = np.degrees(np.arccos(cos_angle))

    # Per-axis RPY errors
    roll_gt,  pitch_gt,  yaw_gt  = rotation_to_rpy(R_gt)
    roll_est, pitch_est, yaw_est = rotation_to_rpy(R_est)
    rpy_err = np.array([roll_est - roll_gt, pitch_est - pitch_gt, yaw_est - yaw_gt])

    # Overall and per-axis translation errors
    t_diff = t_est - t_gt
    trans_err_m = np.linalg.norm(t_diff)

    return rot_err_deg, rpy_err, trans_err_m, t_diff

def main():
    data_dir = "/home/akshay/codebase/synergistic_calibration/data"

    spvcnn_config_path = "/home/akshay/codebase/openmm/mmdetection3d/configs/spvcnn/spvcnn_w32_8xb2-amp-laser-polar-mix-3x_semantickitti.py"
    spvcnn_checkpoint_path = "/home/akshay/codebase/synergistic_calibration/.pretrainted_model/spvcnn_w32_8xb2-amp-laser-polar-mix-3x_semantickitti_20230425_125908-d68a68b7.pth"
    
    cylinder3d_config_path = "/home/akshay/codebase/openmm/mmdetection3d/configs/cylinder3d/cylinder3d_8xb2-laser-polar-mix-3x_semantickitti.py"
    cylinder3d_checkpoint_path = "/home/akshay/codebase/synergistic_calibration/.pretrainted_model/cylinder3d_8xb2-amp-laser-polar-mix-3x_semantickitti_20230425_144950-372cdf69.pth"

    #segment_pt_cld = segment_point_cld(spvcnn_config_path,spvcnn_checkpoint_path)
    segment_pt_cld = SegmentPointCloudCPVCNN(spvcnn_config_path,spvcnn_checkpoint_path)
    
    segment_img_instance = InstanceImgSeg()
    T_estimator = CoarseTEstimator()

    object_classes_coco = {1:'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 6: 'bus'}
    use_anchor_selection = False  # False → present all filtered centroids for manual pairing
    
    bin_files = glob.glob(data_dir+'/*.bin')
    pcd_file = glob.glob(data_dir+'/*.pcd')
    files = bin_files + pcd_file
    files.sort()

    eval_rows = []

    for filename in files:
        print(f"Processing {filename}")
        
        image_filename = f"{filename.split('.')[0]}.jpg"
        img = Image.open(image_filename).convert("RGB")

        # Since the image is upside down,
        if dataset == 'spidey_sense':
            rot_img = img.rotate(180)
        else:
            rot_img = img

        pred_img_file = ('.').join([f"{image_filename.split('.')[0]}_image_seg",'pkl'])
        if not os.path.exists(pred_img_file):  
            pred = segment_img_instance.segment_image(rot_img)
            for key,val in pred.items():
                pred[key] = val.to('cpu')
                
            with open(pred_img_file, 'wb') as f:
                pickle.dump(pred, f)

        else:
            with open(pred_img_file, 'rb') as f:
                pred = pickle.load(f)

            segment_img_instance.image_height = img.height
            segment_img_instance.image_width = img.width


        filt_pred = segment_img_instance.filter_predictions(pred, object_classes_coco)

        if dataset == 'spidey_sense':
            filt_pred['masks'] = F.rotate(filt_pred['masks'],angle=180.0)

        centroids_img = segment_img_instance.get_centroids_for_each_class(filt_pred,dataset='spidey_sense')

        img_with_mask = segment_img_instance.plot_centroids(img,centroids_img,filt_pred)

        cv2.imwrite(os.path.join(f"/home/akshay/codebase/synergistic_calibration/results/segmented_centroid_imgs/segmented_centroid_img_{filename.split('/')[-1].split('.')[0]}.jpg"), img_with_mask)
        
        if filename.endswith('.pcd'):
            pc: PointCloud = PointCloud.from_path(filename)
            pcd: np.ndarray = pc.numpy()
        elif filename.endswith('.bin'):
            pcd = np.fromfile(filename, dtype=np.float32).reshape(-1, 6)

        idx = segment_pt_cld.range_filter_idx(pcd[:,:3],2,80)
        pcd = pcd[idx,:]
        
        pred_ptcld_file = ('.').join([f"{filename.split('.')[0]}_ptcld_seg",'pkl'])
        if not os.path.exists(pred_ptcld_file):  
            mask = segment_pt_cld.segment(pcd[:,:4])

            with open(pred_ptcld_file, 'wb') as f:
                pickle.dump(mask, f)
        else:
            with open(pred_ptcld_file, 'rb') as f:
                mask = pickle.load(f)
        
        segment_pt_cld.write_colorized_ply(pcd[:,:4], mask, f"/home/akshay/codebase/synergistic_calibration/results/segmented_ptcld/segmented_color_{filename.split('/')[-1].split('.')[0]}.ply")
        
        # Get centroids 
        centroids_pc = segment_pt_cld.getCentroids(pcd, mask, object_classes_coco)
        segment_pt_cld.plot_centroids(centroids_pc,f"/home/akshay/codebase/synergistic_calibration/results/segmented_ptcld_w_centroid/segmented_color_w_centroid_{filename.split('/')[-1].split('.')[0]}.ply" )
 
        T_estimator.set_scene(centroids_pc, centroids_img, pcd, np.asarray(img), K)

         
        try:
            status, all_T = T_estimator.solve_pnp_linear_sorting(filename.split('/')[-1].split('.')[0], use_anchor_selection)
        except Exception as err:
            print(f"{err}")
            status, all_T = -1, []

        T_estimator.clear_scene()

        if status != 1:
            continue

        # Debug
        debug_path = f".Debug/{filename.split('/')[-1].split('.')[0]}"

        if not os.path.exists(debug_path):
            os.makedirs(debug_path)

        proj_dir = "/home/akshay/codebase/synergistic_calibration/results/projected_ptcld"
        os.makedirs(proj_dir, exist_ok=True)

        seq_name = filename.split('/')[-1].split('.')[0]
        img_base = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        try:
            for iter, each in enumerate(all_T):
                reproj_err, rvec, tvec = each[0], each[1], each[2]
                T_est = rvec_tvec_to_T(rvec, tvec)
                rot_err, rpy_err, trans_err, t_diff = evaluate_transform(T_est, GT_RT)
                print(
                    f"[{iter}] reproj={reproj_err:.2f}px  "
                    f"rot={rot_err:.2f}deg  "
                    f"roll={rpy_err[0]:.2f}deg  pitch={rpy_err[1]:.2f}deg  yaw={rpy_err[2]:.2f}deg  "
                    f"trans={trans_err:.4f}m  "
                    f"dx={t_diff[0]:.4f}m  dy={t_diff[1]:.4f}m  dz={t_diff[2]:.4f}m"
                )
                eval_rows.append({
                    "filename":     filename.split('/')[-1],
                    "hypothesis":   iter,
                    "reproj_err":   reproj_err,
                    "rot_err_deg":  rot_err,
                    "roll_err_deg": rpy_err[0],
                    "pitch_err_deg":rpy_err[1],
                    "yaw_err_deg":  rpy_err[2],
                    "trans_err_m":  trans_err,
                    "dx_m":         t_diff[0],
                    "dy_m":         t_diff[1],
                    "dz_m":         t_diff[2],
                })

                pts3d = np.ascontiguousarray(pcd[:, :3], dtype=np.float32)
                proj, _ = cv2.projectPoints(pts3d, rvec, tvec, K, np.zeros((4, 1)))
                proj = proj.squeeze(1)

                valid_idx = filter_lidar_to_image(pts3d, proj, rvec, tvec, img.width, img.height)
                proj_valid  = proj[valid_idx]
                depth_valid = np.linalg.norm(pts3d[valid_idx], axis=1)

                # depth → colour (turbo colormap: blue=far, red=near)
                d_min, d_max = depth_valid.min(), depth_valid.max()
                depth_norm = ((depth_valid - d_min) / (d_max - d_min + 1e-6) * 255).astype(np.uint8)
                colors = cv2.applyColorMap(depth_norm.reshape(-1, 1), cv2.COLORMAP_TURBO).squeeze(1)

                img_np = img_base.copy()
                for pt, color in zip(proj_valid, colors):
                    cv2.circle(img_np, (int(pt[0]), int(pt[1])), 2, color.tolist(), -1)

                out_path = os.path.join(proj_dir, f"{seq_name}_T{iter}_rot{rot_err:.1f}deg_t{trans_err:.3f}m.png")
                cv2.imwrite(out_path, img_np)
                print(f"  Saved projection -> {out_path}")

        except Exception as err:
            print(f"{err}")

    csv_path = os.path.join(data_dir, "..", "results", "eval_errors.csv")
    numeric_cols = ["reproj_err", "rot_err_deg", "roll_err_deg", "pitch_err_deg",
                    "yaw_err_deg", "trans_err_m", "dx_m", "dy_m", "dz_m"]

    if eval_rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
            writer.writeheader()
            writer.writerows(eval_rows)
        print(f"\nSaved {len(eval_rows)} rows -> {csv_path}")

        data = {col: np.array([r[col] for r in eval_rows]) for col in numeric_cols}
        col_w = max(len(c) for c in numeric_cols) + 2
        header = f"{'metric':<{col_w}}{'mean':>12}{'median':>12}{'std':>12}"
        print("\n" + header)
        print("-" * len(header))
        for col in numeric_cols:
            print(f"{col:<{col_w}}{np.mean(data[col]):>12.4f}{np.median(data[col]):>12.4f}{np.std(data[col]):>12.4f}")
    else:
        print("No evaluation rows collected — CSV not written.")


if __name__ == "__main__":
    main()
 