from dataclasses import dataclass, field
import numpy as np
from typing import List, Optional, Tuple, Dict
from collections import defaultdict

@dataclass
class ObjectGeometry:
    point_count: int
    height: Optional[float] = None
    width: Optional[float] = None
    footprint_area: Optional[float] = None
    vertical_extent: Optional[Tuple[float, float]] = None
    aspect_ratio: Optional[Tuple[float,float]] = None

@dataclass
class SemanticObject:
    label: str                    # Mandatory
    centroid: np.ndarray          # Mandatory
    geom: ObjectGeometry         
    
    points: Optional[np.ndarray] = None   # Optional
    geom: Optional[ObjectGeometry] = None
    confidence: float = 1.0       # Optional


@dataclass
class SceneObjects:
    # Fix 1: Allows "scene = SceneObjects()" to create an empty list safely
    objects: List[SemanticObject] = field(default_factory=list)

    # Fix 2: Added return type hint for autocomplete support
    def by_class(self) -> Dict[str, List[SemanticObject]]:
        # Fix 3: defaultdict is cleaner than setdefault
        out = defaultdict(list)
        for o in self.objects:
            out[o.label].append(o)
        return dict(out) # Convert back to standard dict (optional)
    
    def get_objects_by_class(self, class_name: str) -> List[SemanticObject]:
        return [o for o in self.objects if o.label == class_name]
    
    def scene_count(self)-> int:
        return len(self.objects)
    
    def get_unique_labels(self):
        return np.unique([each.label for each in self.objects])