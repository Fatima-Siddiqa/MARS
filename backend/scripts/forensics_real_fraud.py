"""Test the Forensics scores on real fraud labels (Bao et al., 2020).

Run from backend/:  python -m scripts.forensics_real_fraud          (amendment 3 comparison)
                    python -m scripts.forensics_real_fraud --model  (amendment 4 model)
Needs data/raw/fraud_bao2020/data_FraudDetection_JAR2020.csv (github.com/JarFraud/FraudDetection).
"""
import json
import sys

from app.agents.forensics.real_fraud import run, run_real_model

if __name__ == "__main__":
    print(json.dumps(run_real_model() if "--model" in sys.argv else run(), indent=2))
