# 🛰️ AGFE Pro - Automatic Geospatial Feature Extractor

**Version 2.0** | Institute of Space Technology (IST) | Survey of Pakistan

Professional-grade feature extraction from satellite and aerial imagery using AI.

---

## ✨ Features

| Feature | Type | Description |
|---------|------|-------------|
| `buildings` | Polygon | Building footprints - houses, structures, warehouses |
| `roads` | LineString | Complete road network - primary, secondary, tertiary, streets, tracks |
| `railway` | LineString | Railway lines and tracks |
| `water` | Polygon | Water bodies - lakes, reservoirs, ponds |
| `waterlines` | LineString | Streams, rivers, nalas, drainage channels |
| `vegetation` | Polygon | Trees, forests, parks, green belts |
| `parking` | Polygon | Parking lots and parking areas |
| `towers` | Point | Cell towers, transmission towers, water towers |

---

## 🚀 Quick Start

### Installation

```bash
pip install numpy pillow opencv-python-headless rasterio geopandas shapely geojson scikit-image scipy google-genai
```

### Usage

```bash
python agfe_pro.py <input.tif> -f <feature> -k <API_KEY>
```

### Examples

```bash
# Extract roads (all types)
python agfe_pro.py satellite.tif -f roads -k YOUR_API_KEY

# Extract buildings
python agfe_pro.py satellite.tif -f buildings -k YOUR_API_KEY

# Extract streams and nalas
python agfe_pro.py satellite.tif -f waterlines -k YOUR_API_KEY

# Extract railway lines
python agfe_pro.py satellite.tif -f railway -k YOUR_API_KEY

# Extract water bodies (lakes, reservoirs)
python agfe_pro.py satellite.tif -f water -k YOUR_API_KEY

# Extract vegetation / green belts
python agfe_pro.py satellite.tif -f vegetation -k YOUR_API_KEY

# Extract parking areas
python agfe_pro.py satellite.tif -f parking -k YOUR_API_KEY

# Extract towers (points)
python agfe_pro.py satellite.tif -f towers -k YOUR_API_KEY
```

---

## ⚙️ Options

| Option | Description | Default |
|--------|-------------|---------|
| `-f, --feature` | Feature type to extract | Required |
| `-k, --api-key` | Google AI Studio API key | Required |
| `-o, --output` | Output GeoJSON path | `<input>_<feature>.geojson` |
| `--max-size` | Max image dimension for processing | 4096 |
| `--tiles` | Split into 4 tiles for more detail | Off (single image) |
| `--epsg` | Force EPSG code | Auto-detect |
| `--no-watershed` | Disable building separation | False |
| `--min-area` | Minimum polygon area (px²) | 100 |
| `--simplify` | Simplification tolerance | 1.5 |
| `--min-line-length` | Minimum line length (px) | 30 |

---

## 📐 How It Works

```
┌─────────────────────────────────────────────────────────────┐
│  Large GeoTIFF (any size, e.g., 13GB)                       │
│  • CRS and bounds preserved                                 │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Downsample to manageable size (~4096px)                    │
│  • Maintains geographic reference                           │
└─────────────────────┬───────────────────────────────────────┘
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
┌─────────────────────┐  ┌─────────────────────┐
│  DEFAULT MODE       │  │  --tiles MODE       │
│  (single image)     │  │  (4 tiles)          │
│  • 1 API call       │  │  • 4 API calls      │
│  • Faster           │  │  • More detail      │
│  • No edge gaps     │  │  • May have gaps    │
└─────────┬───────────┘  └─────────┬───────────┘
          └───────────┬───────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  AI Extraction (Nano Banana Pro)                            │
│  • No-data areas automatically excluded                     │
│  • Professional prompts per feature type                    │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Vectorization                                              │
│  • Lines: Skeletonization → Centerlines                     │
│  • Polygons: Contours / Watershed                           │
│  • Points: Centroid extraction                              │
└─────────────────────┬───────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  Output GeoJSON                                             │
│  • Correct CRS (EPSG code)                                  │
│  • Accurate georeferencing                                  │
│  • Ready for QGIS/ArcGIS                                    │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎯 Client Requirements Mapping

### Buildings/Structures ✅
```bash
python agfe_pro.py image.tif -f buildings -k KEY   # Building footprints (polygons)
python agfe_pro.py image.tif -f parking -k KEY     # Parking areas (polygons)
python agfe_pro.py image.tif -f vegetation -k KEY  # Green belts/forest (polygons)
python agfe_pro.py image.tif -f towers -k KEY      # Towers (points)
```

### Transportation Networks ✅
```bash
python agfe_pro.py image.tif -f roads -k KEY       # Primary, secondary, tertiary, streets, tracks
python agfe_pro.py image.tif -f railway -k KEY     # Railway lines
```

### Water Features ✅
```bash
python agfe_pro.py image.tif -f water -k KEY       # Lakes, reservoirs (polygons)
python agfe_pro.py image.tif -f waterlines -k KEY  # Rivers, streams, nalas (lines)
```

---

## 💡 Tips

### Single Image vs Tiling
```bash
# Default: Single image (recommended for most cases)
python agfe_pro.py image.tif -f roads -k KEY

# Use --tiles for more detail on large/complex images
python agfe_pro.py image.tif -f roads -k KEY --tiles
```

| Mode | API Calls | Speed | Detail | Edge Gaps |
|------|-----------|-------|--------|-----------|
| Single (default) | 1 | Fast | Good | None |
| --tiles | 4 | Slower | Better | Possible |

### For Large Images (10GB+)
- Default settings handle 13GB+ images
- Processing time: ~1-2 minutes

### For Better Building Separation
```bash
# With watershed (default) - separates touching buildings
python agfe_pro.py image.tif -f buildings -k KEY

# Without watershed - keeps buildings whole but may merge adjacent
python agfe_pro.py image.tif -f buildings -k KEY --no-watershed
```

### If CRS Not Detected
```bash
# Force UTM Zone 43N (Pakistan)
python agfe_pro.py image.tif -f roads -k KEY --epsg 32643
```

---

## 📄 Output Format

GeoJSON with:
- Correct CRS in header
- Feature properties: `id`, `type`, `name`, `length`/`area`
- Metadata: source, timestamp, bounds, processing info

---

## 🔧 Requirements

- Python 3.8+
- Google AI Studio API key ([Get one here](https://aistudio.google.com/apikey))
- Dependencies: numpy, pillow, opencv, rasterio, geopandas, shapely, geojson, scikit-image, scipy, google-genai

---

## 📜 License

Developed at Institute of Space Technology (IST) for Survey of Pakistan AGFE Project.

---

**Version 2.0** | December 2024
