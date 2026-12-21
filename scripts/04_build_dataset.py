"""Remote-sensing feature rasters + join all features to the 300 listing points.

Outputs: data/regression_dataset.csv, data/value_points.gpkg, data/shp/value_points.shp, data/data_dictionary.md
(private copies with İlan No and URL go to data/private/).
"""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landval import dataset, features  # noqa: E402
from landval.config import LAYERS  # noqa: E402

used = features.build_rs_rasters()
meta = json.loads((LAYERS / "layer_sources.json").read_text(encoding="utf-8"))
if not used["ghsl"]:
    meta.pop("ghsl", None)
(LAYERS / "layer_sources.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
full, pub = dataset.build()
dataset.write_data_dictionary(pub)
print("listings:", len(pub), "| columns:", len(pub.columns))
print("location features:", features.location_feature_names())
