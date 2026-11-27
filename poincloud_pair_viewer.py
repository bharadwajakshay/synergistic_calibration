import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import os
import re
import numpy as np
import platform

class MultiModalViewer:
    def __init__(self):
        # 1. Initialize the Application
        gui.Application.instance.initialize()
        self.window = gui.Application.instance.create_window("Point Cloud & Image Viewer", 1280, 800)

        # 2. Data State
        self.img_folder = ""
        self.ply_folder = ""
        self.common_indices = [] # List of available file integers
        self.current_idx_pointer = 0 # Pointer to the index in common_indices
        
        # Regex patterns based on your description
        # Captures the integer <seq> from the filenames
        self.re_img = re.compile(r"segmented_centroid_img_(\d+)\.jpg")
        self.re_ply = re.compile(r"segmented_color_w_centroid_(\d+)\.ply")

        # 3. Create UI Layout
        em = self.window.theme.font_size
        
        # --- Main Layout (Left: Controls/Image, Right: 3D Scene) ---
        self.layout = gui.Horiz(0, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))
        
        # --- Left Panel (Controls + 2D Image) ---
        self.left_panel = gui.Vert(0.5 * em, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))
        self.left_panel.preferred_width = 400

        # File Controls
        self.btn_load_img = gui.Button("Load Image Folder...")
        self.btn_load_img.set_on_clicked(self._on_load_img_folder)
        
        self.btn_load_ply = gui.Button("Load PLY Folder...")
        self.btn_load_ply.set_on_clicked(self._on_load_ply_folder)
        
        self.lbl_status = gui.Label("Please load both folders.")
        self.lbl_status.text_color = gui.Color(1.0, 0.5, 0.0) # Orange warning

        # Navigation Controls
        nav_layout = gui.Horiz(0.5 * em)
        self.btn_prev = gui.Button(" < Prev ")
        self.btn_prev.set_on_clicked(self._on_prev)
        self.btn_prev.enabled = False
        
        self.btn_next = gui.Button(" Next > ")
        self.btn_next.set_on_clicked(self._on_next)
        self.btn_next.enabled = False
        
        self.lbl_seq = gui.Label("Seq: N/A")
        
        nav_layout.add_child(self.btn_prev)
        nav_layout.add_child(self.lbl_seq)
        nav_layout.add_child(self.btn_next)

        # 2D Image Widget
        self.image_widget = gui.ImageWidget()
        # Create a placeholder black image
        placeholder = o3d.geometry.Image(np.zeros((300, 400, 3), dtype=np.uint8))
        self.image_widget.update_image(placeholder)
        
        # Add to left panel
        self.left_panel.add_child(self.btn_load_img)
        self.left_panel.add_child(self.btn_load_ply)
        self.left_panel.add_child(self.lbl_status)
        self.left_panel.add_child(gui.Label("Navigation"))
        self.left_panel.add_child(nav_layout)
        self.left_panel.add_child(gui.Label("2D Image View"))
        self.left_panel.add_child(self.image_widget)
        self.left_panel.add_stretch() # Push everything up

        # --- Right Panel (3D Scene) ---
        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.1, 0.1, 0.1, 1.0]) # Dark Grey

        # Add panels to main layout
        self.layout.add_child(self.left_panel)
        self.layout.add_child(self.scene_widget)

        self.window.add_child(self.layout)

    def _on_load_img_folder(self):
        dlg = gui.FileDialog(gui.FileDialog.OPEN_DIR, "Select Image Folder", self.window.theme)
        dlg.set_on_cancel(self._on_cancel)
        dlg.set_on_done(self._set_img_folder)
        self.window.show_dialog(dlg)

    def _on_load_ply_folder(self):
        dlg = gui.FileDialog(gui.FileDialog.OPEN_DIR, "Select PLY Folder", self.window.theme)
        dlg.set_on_cancel(self._on_cancel)
        dlg.set_on_done(self._set_ply_folder)
        self.window.show_dialog(dlg)

    def _on_cancel(self):
        self.window.close_dialog()

    def _set_img_folder(self, path):
        self.img_folder = path
        self.window.close_dialog()
        self._check_files()

    def _set_ply_folder(self, path):
        self.ply_folder = path
        self.window.close_dialog()
        self._check_files()

    def _check_files(self):
        """Scans both directories and finds matching sequence numbers."""
        if not self.img_folder or not self.ply_folder:
            return

        img_indices = set()
        ply_indices = set()

        # Scan Images
        try:
            for f in os.listdir(self.img_folder):
                match = self.re_img.search(f)
                if match:
                    img_indices.add(int(match.group(1)))
        except FileNotFoundError:
             self.lbl_status.text = "Error: Image folder not found."
             return

        # Scan PLYs
        try:
            for f in os.listdir(self.ply_folder):
                match = self.re_ply.search(f)
                if match:
                    ply_indices.add(int(match.group(1)))
        except FileNotFoundError:
             self.lbl_status.text = "Error: PLY folder not found."
             return

        # Find intersection (files present in both folders)
        self.common_indices = sorted(list(img_indices.intersection(ply_indices)))

        if not self.common_indices:
            self.lbl_status.text = "No matching indices found!"
            self.lbl_status.text_color = gui.Color(1.0, 0.0, 0.0)
            self.btn_next.enabled = False
            self.btn_prev.enabled = False
        else:
            count = len(self.common_indices)
            self.lbl_status.text = f"Found {count} matched pairs."
            self.lbl_status.text_color = gui.Color(0.0, 1.0, 0.0)
            self.current_idx_pointer = 0
            self.btn_next.enabled = True
            self.btn_prev.enabled = True
            self._load_data()

    def _load_data(self):
        if not self.common_indices:
            return

        seq_num = self.common_indices[self.current_idx_pointer]
        self.lbl_seq.text = f"Seq: {seq_num} ({self.current_idx_pointer + 1}/{len(self.common_indices)})"

        # 1. Load Image
        img_name = f"segmented_centroid_img_{seq_num}.jpg"
        img_path = os.path.join(self.img_folder, img_name)
        try:
            o3d_img = o3d.io.read_image(img_path)
            self.image_widget.update_image(o3d_img)
        except:
            pass

        # 2. Load Point Cloud (The Fix)
        ply_name = f"segmented_color_w_centroid_{seq_num}.ply"
        ply_path = os.path.join(self.ply_folder, ply_name)
        
        try:
            pcd = o3d.io.read_point_cloud(ply_path)
            
            # --- STEP A: Clear Old Geometry Explicitly ---
            # We remove the specific name to force a clean refresh
            if self.scene_widget.scene.has_geometry("pcd_target"):
                self.scene_widget.scene.remove_geometry("pcd_target")

            # --- STEP B: Force Visibility (The Nuclear Option) ---
            # 1. Force all points to be BRIGHT RED to rule out black-on-black issues
            pcd.paint_uniform_color([1.0, 0.0, 0.0]) 
            
            # 2. Create a high-visibility material
            mat = rendering.MaterialRecord()
            mat.shader = "defaultUnlit"       # Ignore lighting
            mat.point_size = 10.0             # Huge points (impossible to miss)
            mat.base_color = [1.0, 1.0, 1.0, 1.0]  # Opaque white multiplier
            mat.sRGB_color = True

            # --- STEP C: Add Geometry with Unique Name ---
            self.scene_widget.scene.add_geometry("pcd_target", pcd, mat)
            
            # --- STEP D: Manually Place Camera ---
            # Instead of auto-setup, we manually back the camera up 
            # to z=200 looking at (0,0,0)
            center = [0, 0, 0]  # Your data is already centered
            eye = [0, 0, 200]   # Move camera WAY back
            up = [0, -1, 0]     # Standard Y-up
            
            self.scene_widget.look_at(center, eye, up)
            
            # Force UI refresh
            self.window.post_redraw()
            print(f"Force-Rendered {seq_num}: Red points, Camera at Z=200")

        except Exception as e:
            print(f"Error loading PLY: {e}")

    def _on_next(self):
        if self.current_idx_pointer < len(self.common_indices) - 1:
            self.current_idx_pointer += 1
            self._load_data()

    def _on_prev(self):
        if self.current_idx_pointer > 0:
            self.current_idx_pointer -= 1
            self._load_data()

    def run(self):
        gui.Application.instance.run()

if __name__ == "__main__":
    app = MultiModalViewer()
    app.run()