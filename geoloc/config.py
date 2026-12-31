from dataclasses import dataclass, field

TILE_SOURCES = {
    "esri": "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    "osm": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}

@dataclass
class IndexConfig:
    zoom: int = 18
    tile_size: int = 256
    patch_sizes: tuple = (128, 256)
    patch_stride: int = 64
    source: str = "esri"
    tile_url: str | None = None
    embed_model: str = "mobilenet_v3_small"
    embed_batch: int = 16
    max_tiles: int = 400
    rotation_steps: int = 8

@dataclass
class LocateConfig:
    interval_sec: float = 5.0
    start_sec: float = 0.0
    crop_sizes: tuple = (256, 384, 512, 768)  # 1080p baseline; auto-select picks 720p/1080p/4k by frame size
    crop_stride_ratio: float = 0.5
    topk: int = 5
    max_crops: int = 48
    embed_batch: int = 16
    vote_radius_m: float = 60.0
    min_confidence: float = 0.20
    refine: bool = True
    refine_topn: int = 3
    min_inliers: int = 15
    max_error_m: float = 50.0
    max_speed_mps: float = 25.0
