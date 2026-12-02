"""Test the Forensics scores on real fraud labels (Bao et al., 2020).

Run from backend/:  python -m scripts.forensics_real_fraud
Needs data/raw/fraud_bao2020/data_FraudDetection_JAR2020.csv (github.com/JarFraud/FraudDetection).
"""
import json

from app.agents.forensics.real_fraud import run

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
