"""Build the 30 m feature rasters in data/layers/features from the OSM layers and the remote-sensing layers."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landval import features  # noqa: E402

steps = sys.argv[1:] or ["distance", "rs"]
if "distance" in steps:
    features.build_distance_rasters()
if "rs" in steps:
    print(features.build_rs_rasters())
