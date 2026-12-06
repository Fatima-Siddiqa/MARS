"""Train the forensics models and write the evaluation report.

Run from backend/:  python -m scripts.forensics_train [--no-save]
"""
import json
import sys

from app.agents.forensics.evaluation import run

if __name__ == "__main__":
    rep = run(save="--no-save" not in sys.argv)
    print(json.dumps(rep, indent=2, default=float))
