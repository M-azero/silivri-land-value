"""Download the district boundary, mahalle boundaries and OSM feature layers into data/layers/osm.gpkg."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landval.osm import download_all  # noqa: E402

download_all()
