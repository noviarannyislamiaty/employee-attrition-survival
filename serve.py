"""Optional: serve the API locally (uvicorn serve:app). Requires outputs/cox_model_full.json (run demo.py first)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from attrition_survival.api import create_app  # noqa: E402
from attrition_survival.cox import CoxPH  # noqa: E402

app = create_app(CoxPH.load(os.path.join(HERE, "outputs", "cox_model_full.json")))
