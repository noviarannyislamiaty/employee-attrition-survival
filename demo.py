"""Run the full attrition survival pipeline: python demo.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from attrition_survival.pipeline import run  # noqa: E402

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    run(os.path.join(here, "data"), os.path.join(here, "outputs"))
