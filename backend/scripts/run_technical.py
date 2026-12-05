"""Run the technical agent from the terminal.

python -m scripts.run_technical HBL --as-of 2026-07-14             # fast: template/cached report
python -m scripts.run_technical HBL --as-of 2026-07-14 --report llm # write the report with Ollama
python -m scripts.run_technical HBL --report refresh                # ignore the cache, regenerate
"""

import argparse
import asyncio
import json

from app.agents.technical.agent import TechnicalAgent

p = argparse.ArgumentParser()
p.add_argument("ticker")
p.add_argument("--as-of", default=None)
p.add_argument("--chart", action="store_true", help="include chart series in the printout")
p.add_argument("--report", choices=["template", "auto", "llm", "refresh"], default=None)
a = p.parse_args()
out = asyncio.run(TechnicalAgent().run(a.ticker, a.as_of, a.report)).model_dump(mode="json")
if not a.chart:
    out["metrics"].pop("chart", None)
print(json.dumps(out, indent=2))
