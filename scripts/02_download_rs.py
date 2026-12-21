"""Remote-sensing layers on the 30 m grid: DEM, Sentinel-2 indices, WorldCover shares, GHSL, and the RGB figure."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landval import rs  # noqa: E402
from landval.grid import study_grid  # noqa: E402

g = study_grid()
print("grid", g["width"], "x", g["height"], "cells at", g["res"], "m")
steps = sys.argv[1:] or ["dem", "worldcover", "ghsl", "sentinel2", "rgb"]
if "dem" in steps: rs.dem()
if "worldcover" in steps: rs.worldcover()
if "ghsl" in steps: rs.ghsl()
if "sentinel2" in steps: rs.sentinel2()
if "sentinel2_2018" in steps: rs.sentinel2(years=(2018,))
if "rgb" in steps: rs.sentinel2_rgb_figure()
