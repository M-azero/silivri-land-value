"""Predict land value (TL/m²) on the 30 m grid over Silivri with the best model; price index maps."""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landval import models as M, predict as P  # noqa: E402
from landval.config import DATA, TABLES  # noqa: E402

df = pd.read_csv(DATA / "regression_dataset.csv")
refs = P.reference_parcels(df)
summary = P.save_static_maps(M.load_model(), refs, df)
clean = lambda d: {k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}  # NaN -> null
out = {g: {"reference_parcel": clean(refs[g]), **summary[g]} for g in summary}
(TABLES / "value_grid_summary.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
print(json.dumps(out, indent=1, default=str))
