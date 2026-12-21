"""Global Moran's I and LISA map of land value (log TL/m²)."""
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landval import spatial_stats  # noqa: E402

for k, v in spatial_stats.run().items():
    print(f"{k:22s} {v}")
