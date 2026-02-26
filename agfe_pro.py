#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
    AGFE Pro - Automatic Geospatial Feature Extractor
    Version: 2.0
    
    Professional-grade feature extraction from satellite/aerial imagery.
    
    Features:
    - Buildings (polygons)
    - Roads (centerlines)  
    - Water Bodies (polygons)
    - Water Lines - Streams/Nalas/Rivers (centerlines)
    - Railway Lines (centerlines)
    - Vegetation (polygons)
    
    Capabilities:
    - Handles large GeoTIFF files (10GB+)
    - Overlapping tiles for seamless extraction
    - Preserves CRS/georeferencing
    - Fast processing (~1-2 minutes)
    
    Developed at Institute of Space Technology (IST)
    Survey of Pakistan - AGFE Project
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # Allow large images

import cv2
import rasterio
from rasterio.coords import BoundingBox
import geojson
from shapely.geometry import Polygon, LineString, MultiLineString, Point, mapping, shape, box
from shapely.ops import linemerge, unary_union
from shapely.validation import make_valid

# Advanced vectorization
from skimage.morphology import skeletonize, remove_small_objects, remove_small_holes
from skimage.morphology import binary_erosion, binary_dilation, disk
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy import ndimage

# Google AI
from google import genai
from google.genai import types
import io


__version__ = "2.0.0"
__author__ = "Institute of Space Technology (IST)"


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════════

FEATURES = {
    # ─────────────────────────────────────────────────────────────────────────
    # BUILDINGS - Polygons
    # ─────────────────────────────────────────────────────────────────────────
    "buildings": {
        "name": "Buildings",
        "emoji": "🏗️",
        "color_rgb": (139, 92, 246),
        "geometry_type": "polygon",
        "description": "Building footprints including houses, structures, warehouses",
        "prompt": """TASK: BUILDING FOOTPRINT EXTRACTION

Analyze this satellite image. Extract ONLY building footprints.

STRICT OUTPUT RULES:
═══════════════════════════════════════════════════════════════

✓ INCLUDE: All buildings, houses, structures, warehouses, sheds, industrial buildings
✗ EXCLUDE: Roads, vegetation, water, parking lots, shadows, text labels

COLORS:
• Buildings: Solid PURPLE (#8B5CF6)
• Outline: Thin BLACK border (1px)
• Background: Pure WHITE (#FFFFFF)

GEOMETRY REQUIREMENTS:
• Sharp clean edges - CAD-like precision
• Each building SEPARATE (never merge adjacent buildings)
• Preserve exact shapes and positions from image
• Leave small GAP between adjacent buildings
• Include all visible structures regardless of size

Generate the building footprint extraction map now."""
    },
    # ─────────────────────────────────────────────────────────────────────────
    # ROADS - LineStrings (Centerlines)
    # ─────────────────────────────────────────────────────────────────────────
    "roads": {
        "name": "Roads",
        "emoji": "🛣️",
        "color_rgb": (239, 68, 68),
        "geometry_type": "line",
        "description": "Road network including primary, secondary, tertiary roads, streets, tracks",
        "prompt": """TASK: ROAD NETWORK EXTRACTION

Analyze this satellite image. Extract the COMPLETE road and transportation network.

STRICT OUTPUT RULES:
═══════════════════════════════════════════════════════════════

✓ INCLUDE (ALL TYPES):
  • Primary roads / Highways / Main arteries
  • Secondary roads / Collector roads
  • Tertiary roads / Local roads
  • Residential streets
  • Unpaved tracks / Dirt roads
  • Driveways and access roads
  • Alleys and narrow paths

✗ EXCLUDE:
  • Buildings and structures
  • Parking lots (only access roads to them)
  • Vegetation areas
  • Water bodies
  • Railway lines (separate extraction)
  • Shadows

COLORS:
• All Roads: Solid RED (#EF4444)
• Background: Pure WHITE (#FFFFFF)

GEOMETRY REQUIREMENTS:
• Maintain road width proportions
• Preserve connectivity at ALL intersections
• Smooth curves, sharp corners at junctions
• Roads as continuous connected regions
• Extract roads that continue to image edges

Generate the complete road network extraction map now."""
    },

    # ─────────────────────────────────────────────────────────────────────────
    # RAILWAY - LineStrings (Centerlines)
    # ─────────────────────────────────────────────────────────────────────────
    "railway": {
        "name": "Railway Lines",
        "emoji": "🚂",
        "color_rgb": (75, 85, 99),
        "geometry_type": "line",
        "description": "Railway tracks and rail infrastructure",
        "prompt": """TASK: RAILWAY LINE EXTRACTION

Analyze this satellite image. Extract ONLY railway lines and tracks.

STRICT OUTPUT RULES:
═══════════════════════════════════════════════════════════════

✓ INCLUDE:
  • Main railway tracks
  • Railway sidings
  • Rail yards and junctions
  • Tram/light rail tracks (if visible)

✗ EXCLUDE:
  • Regular roads (separate extraction)
  • Buildings and stations (only the tracks)
  • Vegetation
  • Water bodies

IDENTIFICATION TIPS:
• Railways are typically straighter than roads
• Often have parallel lines (double tracks)
• Usually avoid sharp turns
• May have distinctive ballast/gravel bed
• Often elevated or in cuttings

COLORS:
• Railway Lines: Solid DARK GRAY (#4B5563)
• Background: Pure WHITE (#FFFFFF)

GEOMETRY REQUIREMENTS:
• Preserve track alignment and curves
• Show junction points clearly
• Maintain continuity through stations

Generate the railway line extraction map now."""
    },

    # ─────────────────────────────────────────────────────────────────────────
    # WATER BODIES - Polygons (Lakes, Reservoirs)
    # ─────────────────────────────────────────────────────────────────────────
    "water": {
        "name": "Water Bodies",
        "emoji": "💧",
        "color_rgb": (59, 130, 246),
        "geometry_type": "polygon",
        "description": "Permanent and semi-permanent water surfaces - lakes, reservoirs, ponds, rivers, streams, small water bodies",
        "prompt": """TASK: WATER BODY EXTRACTION (POLYGONS)

Analyze this satellite image. Extract water BODIES (area features).

STRICT OUTPUT RULES:
═══════════════════════════════════════════════════════════════

✓ INCLUDE (AREA FEATURES):
  • Lakes (natural and artificial)
  • Reservoirs and dams
  • Rivers
  • Streams
  • Small water bodies
  • Large ponds
  • Water tanks/storage
  • Permanent water bodies
  • Semi-permanent water bodies

✗ EXCLUDE:
  • Swimming pools (too small)
  • Buildings, roads, vegetation
  • Shadows that look like water

COLORS:
• Water Bodies: Solid BLUE (#3B82F6)
• Background: Pure WHITE (#FFFFFF)

GEOMETRY REQUIREMENTS:
• Accurate shoreline boundaries
• Include islands as holes in polygons
• Natural smooth curves for natural water bodies
• Sharp edges for artificial reservoirs

Generate the water body (polygon) extraction map now."""
    },

    # ─────────────────────────────────────────────────────────────────────────
    # WATER LINES - LineStrings (Streams, Rivers, Nalas)
    # ─────────────────────────────────────────────────────────────────────────
    "waterlines": {
        "name": "Water Lines (Streams/Nalas)",
        "emoji": "🌊",
        "color_rgb": (6, 182, 212),
        "geometry_type": "line",
        "description": "Linear water features - rivers, streams, nalas, drainage channels",
        "prompt": """TASK: WATER LINE EXTRACTION (STREAMS/NALAS/RIVERS)

Analyze this satellite image. Extract LINEAR water features as centerlines.

STRICT OUTPUT RULES:
═══════════════════════════════════════════════════════════════

✓ INCLUDE (LINEAR FEATURES):
  • Rivers (as centerlines)
  • Streams
  • Nalas (natural drainage channels)
  • Creeks
  • Irrigation channels
  • Drainage ditches
  • Canals
  • Seasonal water courses (dry nalas with visible channel)

✗ EXCLUDE:
  • Lakes and ponds (extract separately as polygons)
  • Large reservoirs
  • Buildings, roads
  • Vegetation

IDENTIFICATION TIPS:
• Look for meandering/winding patterns
• Often lined with vegetation (green edges)
• May be dry but show clear channel bed
• Natural nalas follow terrain low points
• Irrigation channels are usually straighter

COLORS:
• Water Lines: Solid CYAN (#06B6D4)
• Background: Pure WHITE (#FFFFFF)

GEOMETRY REQUIREMENTS:
• Extract as continuous lines (centerlines)
• Preserve natural meandering curves
• Show tributaries connecting to main channels
• Maintain flow connectivity

Generate the water line (stream/nala) extraction map now."""
    },

    # ─────────────────────────────────────────────────────────────────────────
    # VEGETATION - Polygons
    # ─────────────────────────────────────────────────────────────────────────
    "vegetation": {
        "name": "Vegetation",
        "emoji": "🌳",
        "color_rgb": (34, 197, 94),
        "geometry_type": "polygon",
        "description": "Vegetation areas including trees, forests, parks, gardens",
        "prompt": """TASK: VEGETATION EXTRACTION

Analyze this satellite image. Extract vegetation and green areas.

STRICT OUTPUT RULES:
═══════════════════════════════════════════════════════════════

✓ INCLUDE:
  • Trees and tree clusters
  • Forests and woodlands
  • Parks and gardens
  • Grass areas and lawns
  • Shrubs and bushes
  • Orchards
  • Green open spaces

✗ EXCLUDE:
  • Buildings and structures
  • Roads and paved areas
  • Water bodies
  • Bare soil / barren land
  • Agricultural crops (if distinguishable)
  • Shadows

COLORS:
• Vegetation: Solid GREEN (#22C55E)
• Background: Pure WHITE (#FFFFFF)

GEOMETRY REQUIREMENTS:
• Group connected vegetation areas
• Preserve natural boundaries
• Include isolated trees if significant

Generate the vegetation extraction map now."""
    },

    # ─────────────────────────────────────────────────────────────────────────
    # PARKING AREAS - Polygons
    # ─────────────────────────────────────────────────────────────────────────
    "parking": {
        "name": "Parking Areas",
        "emoji": "🅿️",
        "color_rgb": (156, 163, 175),
        "geometry_type": "polygon",
        "description": "Parking lots, parking spaces, and vehicle parking areas",
        "prompt": """TASK: PARKING AREA EXTRACTION

Analyze this satellite image. Extract ONLY parking areas and parking lots.

STRICT OUTPUT RULES:
═══════════════════════════════════════════════════════════════

✓ INCLUDE:
  • Parking lots (open surface parking)
  • Parking plazas
  • Vehicle parking areas
  • Paved areas with parked cars visible
  • Commercial/residential parking spaces
  • Multi-level parking structures (rooftop visible)

✗ EXCLUDE:
  • Roads and streets (even if cars are on them)
  • Buildings (unless parking structure roof)
  • Driveways
  • Vegetation and green areas
  • Water bodies

IDENTIFICATION TIPS:
• Look for rectangular/organized paved areas
• Often has line markings for parking spaces
• May have cars arranged in rows
• Usually adjacent to buildings
• Distinct from roads (wider, not for through traffic)

COLORS:
• Parking Areas: Solid GRAY (#9CA3AF)
• Background: Pure WHITE (#FFFFFF)

GEOMETRY REQUIREMENTS:
• Extract complete parking lot boundaries
• Include entire paved parking surface
• Separate distinct parking areas

Generate the parking area extraction map now."""
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TOWERS - Points
    # ─────────────────────────────────────────────────────────────────────────
    "towers": {
        "name": "Towers",
        "emoji": "🗼",
        "color_rgb": (249, 115, 22),
        "geometry_type": "point",
        "description": "Towers including cell towers, transmission towers, water towers",
        "prompt": """TASK: TOWER EXTRACTION

Analyze this satellite image. Extract ONLY towers and tall vertical structures.

STRICT OUTPUT RULES:
═══════════════════════════════════════════════════════════════

✓ INCLUDE:
  • Cell phone / Telecom towers
  • Transmission towers (electricity pylons)
  • Water towers
  • Radio/TV broadcast towers
  • Communication towers
  • Observation towers
  • Industrial chimneys/stacks (tall vertical)
  • Wind turbines (if visible)

✗ EXCLUDE:
  • Regular buildings (even tall ones)
  • Trees
  • Light poles / Street lamps (too small)
  • Vehicles
  • Roads and infrastructure

IDENTIFICATION TIPS:
• Towers cast long distinctive shadows
• Often have lattice/skeletal structure
• Usually isolated or in clusters
• Transmission towers follow linear paths
• Cell towers often have equipment boxes at base
• Water towers have distinctive bulb/tank shape

COLORS:
• Towers: Solid ORANGE (#F97316)
• Mark each tower as a FILLED CIRCLE/DOT
• Background: Pure WHITE (#FFFFFF)

GEOMETRY REQUIREMENTS:
• Mark CENTER POINT of each tower
• Each tower as distinct dot/circle
• Use consistent dot size

Generate the tower location map now."""
    }
}


# ═══════════════════════════════════════════════════════════════════════════════
# GEOTIFF LOADER
# ═══════════════════════════════════════════════════════════════════════════════

class GeoTIFFLoader:
    """Load GeoTIFF and extract metadata."""
    
    def __init__(self, path):
        self.path = path
        self._load_metadata()
    
    def _load_metadata(self):
        """Extract metadata without loading full image."""
        with rasterio.open(self.path) as src:
            self.width = src.width
            self.height = src.height
            self.bounds = src.bounds
            self.crs = src.crs
            self.transform = src.transform
            self.band_count = src.count
            
            # Try to get EPSG - multiple methods
            self.epsg = None
            self.crs_wkt = None
            self.crs_string = None
            
            if src.crs:
                # Method 1: Direct EPSG
                try:
                    self.epsg = src.crs.to_epsg()
                except:
                    pass
                
                # Method 2: Parse from CRS string
                if self.epsg is None:
                    try:
                        crs_str = str(src.crs)
                        if 'EPSG:' in crs_str:
                            self.epsg = int(crs_str.split('EPSG:')[1].split()[0])
                        elif 'epsg:' in crs_str.lower():
                            import re
                            match = re.search(r'epsg[:\s]*(\d+)', crs_str.lower())
                            if match:
                                self.epsg = int(match.group(1))
                    except:
                        pass
                
                # Method 3: Check for UTM in WKT
                if self.epsg is None:
                    try:
                        wkt = src.crs.to_wkt()
                        self.crs_wkt = wkt
                        if 'UTM zone 43N' in wkt or 'UTM_zone_43N' in wkt:
                            self.epsg = 32643
                        elif 'UTM' in wkt:
                            import re
                            match = re.search(r'UTM[_ ]zone[_ ](\d+)([NS])', wkt)
                            if match:
                                zone = int(match.group(1))
                                hemisphere = match.group(2)
                                self.epsg = 32600 + zone if hemisphere == 'N' else 32700 + zone
                    except:
                        pass
                
                try:
                    self.crs_string = str(src.crs)
                except:
                    pass
                
                if self.crs_wkt is None:
                    try:
                        self.crs_wkt = src.crs.to_wkt()
                    except:
                        pass
        
        # Method 4: Detect UTM from coordinate values
        if self.epsg is None:
            left, bottom, right, top = self.bounds
            if 100000 < left < 900000 and 100000 < right < 900000:
                if 0 < bottom < 10000000 and 0 < top < 10000000:
                    if 2500000 < bottom < 4500000:
                        self.epsg = 32643
                        print(f"   ℹ️ Auto-detected UTM Zone 43N from coordinates")
        
        self.file_size_gb = os.path.getsize(self.path) / (1024**3)
    
    def load_downsampled(self, max_size=4096):
        """Load image downsampled to max_size."""
        print(f"\n📖 Reading and downsampling image...")
        print(f"   Original: {self.width:,} × {self.height:,} pixels")
        
        scale = min(max_size / self.width, max_size / self.height, 1.0)
        new_width = int(self.width * scale)
        new_height = int(self.height * scale)
        
        print(f"   Downsampled: {new_width:,} × {new_height:,} pixels")
        print(f"   Scale factor: {scale:.4f}")
        
        with rasterio.open(self.path) as src:
            if self.band_count >= 3:
                r = src.read(1, out_shape=(new_height, new_width))
                g = src.read(2, out_shape=(new_height, new_width))
                b = src.read(3, out_shape=(new_height, new_width))
                img_array = np.dstack((r, g, b))
            else:
                gray = src.read(1, out_shape=(new_height, new_width))
                img_array = np.dstack((gray, gray, gray))
        
        if img_array.dtype != np.uint8:
            if img_array.max() <= 1.0:
                img_array = (img_array * 255).astype(np.uint8)
            elif img_array.max() > 255:
                p2, p98 = np.percentile(img_array, (2, 98))
                img_array = np.clip((img_array - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8)
            else:
                img_array = img_array.astype(np.uint8)
        
        print(f"   ✅ Image loaded!")
        return Image.fromarray(img_array), scale
    
    def print_info(self):
        """Print image information."""
        print(f"\n📁 GeoTIFF: {os.path.basename(self.path)}")
        print(f"   📐 Dimensions: {self.width:,} × {self.height:,} pixels")
        print(f"   💾 File size: {self.file_size_gb:.2f} GB")
        
        if self.epsg:
            print(f"   📍 CRS: EPSG:{self.epsg}")
        elif self.crs_string:
            print(f"   📍 CRS: {self.crs_string}")
        else:
            print(f"   📍 CRS: Not detected")
        
        print(f"   🌍 Bounds:")
        print(f"      Left:   {self.bounds.left:.6f}")
        print(f"      Right:  {self.bounds.right:.6f}")
        print(f"      Bottom: {self.bounds.bottom:.6f}")
        print(f"      Top:    {self.bounds.top:.6f}")


# ═══════════════════════════════════════════════════════════════════════════════
# SIMPLE 4 TILES - No overlap (cleaner results)
# ═══════════════════════════════════════════════════════════════════════════════

def create_tiles(image, geo_bounds):
    """
    Create 4 tiles (2x2 grid) without overlap.
    Simple and clean - no duplication issues.
    
    Args:
        image: PIL Image
        geo_bounds: Geographic bounds
    
    Returns:
        List of tile dicts with image and bounds
    """
    w, h = image.size
    half_w, half_h = w // 2, h // 2
    
    # Geographic dimensions
    geo_w = geo_bounds.right - geo_bounds.left
    geo_h = geo_bounds.top - geo_bounds.bottom
    geo_half_w = geo_w / 2
    geo_half_h = geo_h / 2
    
    tiles = []
    
    # Tile positions: (col, row)
    positions = [
        (0, 0),  # Top-left
        (1, 0),  # Top-right
        (0, 1),  # Bottom-left
        (1, 1),  # Bottom-right
    ]
    
    for idx, (col, row) in enumerate(positions):
        # Pixel bounds
        x1 = col * half_w
        y1 = row * half_h
        x2 = w if col == 1 else half_w
        y2 = h if row == 1 else half_h
        
        # Crop tile
        tile_img = image.crop((x1, y1, x2, y2))
        
        # Geographic bounds for this tile
        tile_left = geo_bounds.left + col * geo_half_w
        tile_right = geo_bounds.left + (col + 1) * geo_half_w
        tile_top = geo_bounds.top - row * geo_half_h
        tile_bottom = geo_bounds.top - (row + 1) * geo_half_h
        
        tile_bounds = BoundingBox(tile_left, tile_bottom, tile_right, tile_top)
        
        tiles.append({
            'index': idx,
            'image': tile_img,
            'bounds': tile_bounds,
            'pixel_size': (x2 - x1, y2 - y1)
        })
        
        print(f"   Tile {idx}: {tile_img.size[0]}×{tile_img.size[1]} px")
    
    return tiles


# ═══════════════════════════════════════════════════════════════════════════════
# VECTORIZATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def preprocess_mask(mask, feature_type, min_size=100):
    """Clean up binary mask."""
    binary = mask > 128
    binary = remove_small_objects(binary, min_size=min_size)
    binary = remove_small_holes(binary, area_threshold=min_size//2)
    
    if feature_type == "buildings":
        binary = binary_erosion(binary, disk(1))
        binary = binary_dilation(binary, disk(1))
    elif feature_type in ["roads", "railway", "waterlines"]:
        binary = binary_dilation(binary, disk(1))
        binary = binary_erosion(binary, disk(1))
    
    return (binary * 255).astype(np.uint8)


def separate_touching_objects(mask, min_distance=10):
    """Watershed segmentation."""
    binary = mask > 128
    distance = ndimage.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=min_distance, labels=binary.astype(int))
    markers = np.zeros(distance.shape, dtype=int)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    return watershed(-distance, markers, mask=binary)


def extract_centerlines(mask):
    """Skeletonize to centerlines - used for roads, railway, waterlines."""
    binary = mask > 128
    skeleton = skeletonize(binary)
    return trace_skeleton_lines(skeleton)


def trace_skeleton_lines(skeleton):
    """Trace lines through skeleton."""
    lines = []
    visited = np.zeros_like(skeleton, dtype=bool)
    h, w = skeleton.shape
    
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_count = cv2.filter2D(skeleton.astype(np.uint8), -1, kernel) - skeleton.astype(np.uint8)
    endpoints = (neighbor_count == 1) & skeleton
    junctions = (neighbor_count >= 3) & skeleton
    
    start_points = np.column_stack(np.where(endpoints | junctions))
    if len(start_points) == 0:
        start_points = np.column_stack(np.where(skeleton))
        if len(start_points) == 0:
            return []
        start_points = start_points[:1]
    
    def get_neighbors(y, x):
        neighbors = []
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if skeleton[ny, nx] and not visited[ny, nx]:
                        neighbors.append((ny, nx))
        return neighbors
    
    def trace_line(start_y, start_x):
        line = [(start_x, start_y)]
        visited[start_y, start_x] = True
        current = (start_y, start_x)
        while True:
            neighbors = get_neighbors(current[0], current[1])
            if not neighbors:
                break
            next_pt = neighbors[0]
            line.append((next_pt[1], next_pt[0]))
            visited[next_pt[0], next_pt[1]] = True
            current = next_pt
            if junctions[current[0], current[1]]:
                break
        return line
    
    for y, x in start_points:
        if not visited[y, x]:
            line = trace_line(y, x)
            if len(line) >= 2:
                lines.append(line)
    
    remaining = skeleton & ~visited
    while remaining.any():
        pts = np.column_stack(np.where(remaining))
        if len(pts) == 0:
            break
        y, x = pts[0]
        line = trace_line(y, x)
        if len(line) >= 2:
            lines.append(line)
        remaining = skeleton & ~visited
    
    return lines


def extract_polygons(mask, min_area=50, simplify_tolerance=1.0, use_watershed=False):
    """Extract polygons from mask."""
    if use_watershed:
        labels = separate_touching_objects(mask, min_distance=15)
        polygons = []
        for label_id in range(1, labels.max() + 1):
            obj_mask = (labels == label_id).astype(np.uint8) * 255
            contours, hierarchy = cv2.findContours(obj_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS)
            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                if area < min_area:
                    continue
                approx = cv2.approxPolyDP(contour, simplify_tolerance, True)
                if len(approx) >= 3:
                    is_hole = hierarchy[0][i][3] != -1 if hierarchy is not None else False
                    polygons.append((approx, is_hole))
        return polygons
    else:
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS)
        polygons = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            approx = cv2.approxPolyDP(contour, simplify_tolerance, True)
            if len(approx) >= 3:
                is_hole = hierarchy[0][i][3] != -1 if hierarchy is not None else False
                polygons.append((approx, is_hole))
        return polygons


def extract_points(mask, min_area=20, max_area=5000):
    """
    Extract point locations from mask (for towers, poles, etc.).
    Finds centroids of detected objects.
    
    Args:
        mask: Binary mask
        min_area: Minimum blob area to consider
        max_area: Maximum blob area (towers shouldn't be huge)
    
    Returns:
        List of (x, y) centroid coordinates
    """
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    points = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by area (towers are small-medium sized objects)
        if area < min_area or area > max_area:
            continue
        
        # Get centroid using moments
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            points.append((cx, cy))
    
    return points


def convert_to_mask(image, feature_type):
    """Convert colored image to binary mask."""
    target_rgb = FEATURES[feature_type]['color_rgb']
    img_array = np.array(image.convert('RGB'))
    
    tol = 60
    lower = np.array([max(0, c - tol) for c in target_rgb])
    upper = np.array([min(255, c + tol) for c in target_rgb])
    color_mask = cv2.inRange(img_array, lower, upper)
    
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    dark_mask = gray < 100
    
    return ((color_mask > 0) | dark_mask).astype(np.uint8) * 255


def detect_nodata_mask(image, threshold=250):
    """
    Detect no-data (blank/white) areas in the original image.
    These areas should not have features extracted.
    
    Args:
        image: PIL Image (original satellite image, not extraction result)
        threshold: Pixels above this in all channels are considered no-data
    
    Returns:
        Binary mask where True = valid data, False = no-data
    """
    img_array = np.array(image.convert('RGB'))
    
    # Detect near-white pixels (no-data areas)
    # All channels must be above threshold to be considered no-data
    white_mask = np.all(img_array > threshold, axis=2)
    
    # Also detect near-black (some no-data is black)
    black_mask = np.all(img_array < 5, axis=2)
    
    # Valid data = NOT white AND NOT black
    valid_mask = ~white_mask & ~black_mask
    
    return valid_mask


# ═══════════════════════════════════════════════════════════════════════════════
# API EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def extract_with_api(client, image, feature_type, model_name="nano-banana-pro-preview"):
    """Call API to extract features."""
    feature = FEATURES[feature_type]
    
    buffer = io.BytesIO()
    if image.mode == 'RGBA':
        image = image.convert('RGB')
    image.save(buffer, format='JPEG', quality=95)
    image_bytes = buffer.getvalue()
    
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                feature['prompt']
            ],
            config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"])
        )
        
        if response.candidates and response.candidates[0].content.parts:
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'inline_data') and part.inline_data:
                    return Image.open(io.BytesIO(part.inline_data.data))
        
        return None
        
    except Exception as e:
        print(f"   ⚠️ API Error: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# TILE TO GEOJSON
# ═══════════════════════════════════════════════════════════════════════════════

def tile_to_features(extracted_image, tile_info, feature_type, config, original_tile_image=None):
    """Convert extracted tile to GeoJSON features."""
    feature = FEATURES[feature_type]
    geometry_type = feature['geometry_type']
    
    target_w, target_h = tile_info['pixel_size']
    extracted_image = extracted_image.resize((target_w, target_h), Image.LANCZOS)
    
    mask = convert_to_mask(extracted_image, feature_type)
    mask = preprocess_mask(mask, feature_type, min_size=config['min_area']//2)
    
    # Detect no-data areas from original image and mask them out
    if original_tile_image is not None:
        original_resized = original_tile_image.resize((target_w, target_h), Image.LANCZOS)
        valid_data_mask = detect_nodata_mask(original_resized)
        # Remove features in no-data areas
        mask = mask & (valid_data_mask.astype(np.uint8) * 255)
    
    bounds = tile_info['bounds']
    minx, miny = bounds.left, bounds.bottom
    maxx, maxy = bounds.right, bounds.top
    
    def pixel_to_geo(px, py):
        x = minx + (px / target_w) * (maxx - minx)
        y = maxy - (py / target_h) * (maxy - miny)
        return (x, y)
    
    features_list = []
    
    # LINE FEATURES (roads, railway, waterlines)
    if geometry_type == 'line':
        lines = extract_centerlines(mask)
        for line_coords in lines:
            if len(line_coords) < 2:
                continue
            total_len = sum(
                np.sqrt((line_coords[j+1][0] - line_coords[j][0])**2 +
                        (line_coords[j+1][1] - line_coords[j][1])**2)
                for j in range(len(line_coords) - 1)
            )
            if total_len < config['min_line_length']:
                continue
            
            geo_coords = [pixel_to_geo(px, py) for px, py in line_coords]
            try:
                line = LineString(geo_coords)
                if config['simplify'] > 0:
                    geo_simplify = config['simplify'] * (maxx - minx) / target_w
                    line = line.simplify(geo_simplify, preserve_topology=True)
                if line.is_valid and line.length > 0:
                    features_list.append(geojson.Feature(
                        geometry=mapping(line),
                        properties={
                            "type": feature_type,
                            "name": feature['name'],
                            "length": round(line.length, 6)
                        }
                    ))
            except:
                pass
    
    # POINT FEATURES (towers)
    elif geometry_type == 'point':
        points = extract_points(mask, min_area=config['min_area']//4, max_area=config['min_area']*50)
        for px, py in points:
            geo_x, geo_y = pixel_to_geo(px, py)
            try:
                point = Point(geo_x, geo_y)
                features_list.append(geojson.Feature(
                    geometry=mapping(point),
                    properties={
                        "type": feature_type,
                        "name": feature['name']
                    }
                ))
            except:
                pass
    
    # POLYGON FEATURES (buildings, water, vegetation, parking)
    else:
        use_ws = config['use_watershed'] and feature_type == 'buildings'
        polygons = extract_polygons(mask, config['min_area'], config['simplify'], use_ws)
        
        for contour, is_hole in polygons:
            if is_hole:
                continue
            coords = [pixel_to_geo(pt[0][0], pt[0][1]) for pt in contour]
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            if len(coords) < 4:
                continue
            try:
                poly = Polygon(coords)
                if not poly.is_valid:
                    poly = make_valid(poly)
                if config['simplify'] > 0:
                    geo_simplify = config['simplify'] * (maxx - minx) / target_w
                    poly = poly.simplify(geo_simplify, preserve_topology=True)
                if poly.is_valid and poly.area > 0:
                    features_list.append(geojson.Feature(
                        geometry=mapping(poly),
                        properties={
                            "type": feature_type,
                            "name": feature['name'],
                            "area": round(poly.area, 6)
                        }
                    ))
            except:
                pass
    
    return features_list


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def process_geotiff(
    input_path,
    output_path,
    feature_type,
    api_key,
    max_size=4096,
    use_tiles=False,
    config=None,
    model_name="nano-banana-pro-preview",
    override_epsg=None
):
    """
    Main processing pipeline.
    
    Args:
        use_tiles: If True, split into 4 tiles. If False, process as single image.
    """
    if config is None:
        config = {
            'min_area': 100,
            'simplify': 1.5,
            'use_watershed': True,
            'min_line_length': 30
        }
    
    print("\n" + "═" * 70)
    print(f"   🛰️ AGFE Pro - Automatic Geospatial Feature Extractor v{__version__}")
    print("   Institute of Space Technology (IST)")
    print("═" * 70)
    
    # Load GeoTIFF metadata
    geo = GeoTIFFLoader(input_path)
    
    if override_epsg:
        geo.epsg = override_epsg
        print(f"\n   ⚠️ Using manual EPSG override: {override_epsg}")
    
    geo.print_info()
    
    # Load downsampled image
    image, scale = geo.load_downsampled(max_size=max_size)
    
    # Connect to API
    print(f"\n🔌 Connecting to API...")
    client = genai.Client(api_key=api_key)
    
    # Extract features
    feature = FEATURES[feature_type]
    print(f"\n🎯 Extracting: {feature['emoji']} {feature['name']}")
    print(f"   {feature['description']}")
    
    all_features = []
    
    if use_tiles:
        # TILED MODE: Split into 4 tiles
        print(f"\n🧩 Creating 4 tiles...")
        tiles = create_tiles(image, geo.bounds)
        
        for tile in tiles:
            print(f"\n   Processing tile {tile['index']}...", end=" ")
            
            extracted = extract_with_api(client, tile['image'], feature_type, model_name)
            
            if extracted:
                # Pass original tile image for no-data detection
                features = tile_to_features(extracted, tile, feature_type, config, tile['image'])
                all_features.extend(features)
                print(f"✅ {len(features)} features")
            else:
                print("❌ Failed")
    else:
        # SINGLE IMAGE MODE: Process entire image at once
        print(f"\n📷 Processing as single image (no tiling)...")
        
        # Create a single "tile" representing the whole image
        single_tile = {
            'index': 0,
            'image': image,
            'bounds': geo.bounds,
            'pixel_size': image.size
        }
        
        extracted = extract_with_api(client, image, feature_type, model_name)
        
        if extracted:
            features = tile_to_features(extracted, single_tile, feature_type, config, image)
            all_features.extend(features)
            print(f"   ✅ {len(features)} features extracted")
        else:
            print("   ❌ Extraction failed")
    
    print(f"\n📊 Total features: {len(all_features)}")
    
    # Merge line features
    if feature['geometry_type'] == 'line' and len(all_features) > 0:
        print(f"🔗 Merging line features...")
        try:
            lines = [shape(f['geometry']) for f in all_features if shape(f['geometry']).is_valid]
            merged = linemerge(lines)
            
            all_features = []
            if merged.geom_type == 'LineString':
                all_features.append(geojson.Feature(
                    geometry=mapping(merged),
                    properties={"type": feature_type, "name": feature['name'], "length": round(merged.length, 6)}
                ))
            elif merged.geom_type == 'MultiLineString':
                for line in merged.geoms:
                    if line.length > 0:
                        all_features.append(geojson.Feature(
                            geometry=mapping(line),
                            properties={"type": feature_type, "name": feature['name'], "length": round(line.length, 6)}
                        ))
            print(f"   Features after merge: {len(all_features)}")
        except Exception as e:
            print(f"   ⚠️ Merge warning: {e}")
    
    # Assign IDs
    for i, feat in enumerate(all_features):
        feat['properties']['id'] = i + 1
    
    # Build GeoJSON
    geojson_data = geojson.FeatureCollection(all_features)
    
    # Add CRS
    if geo.epsg:
        geojson_data['crs'] = {
            "type": "name",
            "properties": {"name": f"urn:ogc:def:crs:EPSG::{geo.epsg}"}
        }
        print(f"\n   📍 Output CRS: EPSG:{geo.epsg}")
    elif geo.crs_wkt:
        geojson_data['crs'] = {
            "type": "name",
            "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84", "wkt": geo.crs_wkt}
        }
        print(f"\n   📍 Output CRS from WKT")
    else:
        print(f"\n   ⚠️ No CRS detected")
    
    # Add metadata
    geojson_data['metadata'] = {
        "generator": f"AGFE Pro v{__version__}",
        "organization": "Institute of Space Technology (IST)",
        "feature_type": feature_type,
        "feature_name": feature['name'],
        "geometry_type": feature['geometry_type'],
        "original_size": [geo.width, geo.height],
        "processed_size": [image.size[0], image.size[1]],
        "bounds": [geo.bounds.left, geo.bounds.bottom, geo.bounds.right, geo.bounds.top],
        "tiling": "4 tiles" if use_tiles else "single image",
        "timestamp": datetime.now().isoformat()
    }
    
    # Save
    print(f"\n💾 Saving: {output_path}")
    with open(output_path, 'w') as f:
        json.dump(geojson_data, f, indent=2)
    
    file_size = os.path.getsize(output_path) / 1024
    print(f"   ✅ Saved! ({file_size:.1f} KB, {len(all_features)} features)")
    
    print("\n" + "═" * 70)
    print(f"   ✅ EXTRACTION COMPLETE!")
    print(f"   📂 Output: {os.path.basename(output_path)}")
    print("═" * 70 + "\n")
    
    return geojson_data


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description=f"AGFE Pro v{__version__} - Automatic Geospatial Feature Extractor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
═══════════════════════════════════════════════════════════════════════════════
AVAILABLE FEATURES:
═══════════════════════════════════════════════════════════════════════════════

  buildings   - Building footprints (polygons)
  roads       - Road network including all road types (centerlines)
  railway     - Railway lines and tracks (centerlines)
  water       - Water bodies - lakes, reservoirs (polygons)
  waterlines  - Streams, rivers, nalas, drainage (centerlines)
  vegetation  - Trees, forests, parks, green belts (polygons)
  parking     - Parking lots and parking areas (polygons)
  towers      - Cell towers, transmission towers, water towers (points)

═══════════════════════════════════════════════════════════════════════════════
EXAMPLES:
═══════════════════════════════════════════════════════════════════════════════

  # Extract roads (single image - faster)
  python agfe_pro.py image.tif -f roads -k YOUR_API_KEY

  # Extract roads with tiling (4 tiles - more detail)
  python agfe_pro.py image.tif -f roads -k YOUR_API_KEY --tiles

  # Extract buildings without watershed segmentation
  python agfe_pro.py image.tif -f buildings -k YOUR_API_KEY --no-watershed

  # Extract streams and nalas
  python agfe_pro.py image.tif -f waterlines -k YOUR_API_KEY

  # Extract railway lines
  python agfe_pro.py image.tif -f railway -k YOUR_API_KEY

  # Extract parking areas
  python agfe_pro.py image.tif -f parking -k YOUR_API_KEY

  # Extract towers (points)
  python agfe_pro.py image.tif -f towers -k YOUR_API_KEY

  # Force specific EPSG code
  python agfe_pro.py image.tif -f roads -k YOUR_API_KEY --epsg 32643

═══════════════════════════════════════════════════════════════════════════════
        """
    )
    
    parser.add_argument("input", help="Input GeoTIFF file")
    parser.add_argument("-f", "--feature", required=True,
                        choices=list(FEATURES.keys()),
                        help="Feature type to extract")
    parser.add_argument("-k", "--api-key", required=True, help="Google API key")
    parser.add_argument("-o", "--output", default=None, help="Output GeoJSON path")
    parser.add_argument("--max-size", type=int, default=4096,
                        help="Max image dimension after downsampling (default: 4096)")
    parser.add_argument("--tiles", action="store_true",
                        help="Split image into 4 tiles for better detail (optional)")
    parser.add_argument("--epsg", type=int, default=None,
                        help="Force EPSG code (e.g., 32643 for UTM 43N)")
    parser.add_argument("--min-area", type=int, default=100,
                        help="Minimum polygon area in pixels²")
    parser.add_argument("--simplify", type=float, default=1.5,
                        help="Simplification tolerance")
    parser.add_argument("--min-line-length", type=int, default=30,
                        help="Minimum line length in pixels")
    parser.add_argument("--no-watershed", action="store_true",
                        help="Disable watershed segmentation for buildings")
    parser.add_argument("--model", default="nano-banana-pro-preview",
                        help="AI model name")
    parser.add_argument("--version", action="version", version=f"AGFE Pro v{__version__}")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"❌ File not found: {args.input}")
        sys.exit(1)
    
    if args.output is None:
        base = os.path.splitext(args.input)[0]
        args.output = f"{base}_{args.feature}.geojson"
    
    config = {
        'min_area': args.min_area,
        'simplify': args.simplify,
        'use_watershed': not args.no_watershed,
        'min_line_length': args.min_line_length
    }
    
    process_geotiff(
        args.input,
        args.output,
        args.feature,
        args.api_key,
        max_size=args.max_size,
        use_tiles=args.tiles,
        config=config,
        model_name=args.model,
        override_epsg=args.epsg
    )


if __name__ == "__main__":
    main()
