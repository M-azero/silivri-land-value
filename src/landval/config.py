"""Project-wide settings: paths, study area, grid and project metadata."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
LAYERS = DATA / "layers"            # 30 m feature rasters + vector layers used by the backend
RAW = DATA / "raw_downloads"        # source downloads (re-creatable, not committed)
PRIVATE = DATA / "private"          # listing ids / URLs (report appendix only, not committed)
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"

for _p in (LAYERS, RAW, PRIVATE, MODELS, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# Study area
DISTRICT_NAME = "Silivri"
PROVINCE_NAME = "İstanbul"
CRS = "EPSG:32635"                  # WGS 84 / UTM zone 35N (metres)
RES = 30.0                          # grid resolution in metres
PAD = 5_000.0                       # distances are computed on the district extent + 5 km

# Project metadata shown on every page / README (edit config/project.yml)
PROJECT_FILE = ROOT / "config" / "project.yml"


def project() -> dict:
    with PROJECT_FILE.open(encoding="utf-8") as f:
        return yaml.safe_load(f)
