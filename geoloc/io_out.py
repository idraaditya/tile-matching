from __future__ import annotations

import csv
import json
from pathlib import Path


class ResultWriter:
    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out_dir / "track.csv"
        self.geojson_path = self.out_dir / "track.geojson"
        self._rows: list[dict] = []
        self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._fieldnames = [
            "timestamp_s",
            "frame_idx",
            "lat",
            "lon",
            "confidence",
            "confidence_m",
            "status",
            "method",
            "match_patch_id",
        ]
        self._writer = csv.DictWriter(self._csv_file, fieldnames=self._fieldnames)
        self._writer.writeheader()
        self._csv_file.flush()

    def write(self, row: dict) -> None:
        clean = {k: row.get(k) for k in self._fieldnames}
        self._writer.writerow(clean)
        self._csv_file.flush()
        self._rows.append(clean)
        self._write_geojson()

    def _write_geojson(self) -> None:
        features = []
        coords = []
        for r in self._rows:
            lat = r.get("lat")
            lon = r.get("lon")
            if lat is None or lon is None:
                continue
            try:
                latf = float(lat)
                lonf = float(lon)
            except Exception:
                continue
            if latf == 0.0 and lonf == 0.0 and r.get("status") == "no_match":
                continue
            coords.append([lonf, latf])
            props = dict(r)
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [lonf, latf]},
                    "properties": props,
                }
            )
        if len(coords) >= 2:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": {"name": "drone_track", "points": len(coords)},
                }
            )
        fc = {"type": "FeatureCollection", "features": features}
        self.geojson_path.write_text(json.dumps(fc, indent=2), encoding="utf-8")

    def close(self) -> None:
        try:
            self._csv_file.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
