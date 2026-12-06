"""Pack the data the deployed agents read into one archive for the VM (run on the laptop).

    python infra/azure/pack_data.py C:/MARS/MARS mars_data.tar.gz

The data is not in git (licences, size), so it travels separately. Only what the running agents
read is packed: no training sets (the Bao et al. fraud data), backups or zips. The archive unpacks
into /srv/mars/data (mounted at /data in the backend) and /srv/mars/macro-data (the Macro service).
"""
import sys
import tarfile
from pathlib import Path

repo = Path(sys.argv[1])
out = Path(sys.argv[2])

ITEMS = [
    # (source under the repo, name in the archive, required)
    ("data/ticker_map.csv", "data/ticker_map.csv", True),
    ("data/fx_exposure_profiles.json", "data/fx_exposure_profiles.json", False),
    ("data/raw/stocks", "data/raw/stocks", True),               # Technical
    ("data/raw/KSE_100_index.csv", "data/raw/KSE_100_index.csv", True),
    ("data/raw/psx_eod", "data/raw/psx_eod", False),            # official PSX daily prices
    ("data/raw/fx", "data/raw/fx", False),                      # FX Impact
    ("data/raw/statements", "data/raw/statements", True),       # Forensics
    ("data/raw/filings", "data/raw/filings", False),            # Forensics audit-text checks
    ("data/raw/fundamentals", "data/raw/fundamentals", False),  # Fundamentals
    ("data/processed/forensics", "data/processed/forensics", False),
    ("data/processed/fundamentals", "data/processed/fundamentals", False),
    ("data/processed/fx", "data/processed/fx", False),
    ("data/processed/technical", "data/processed/technical", False),
    ("backend/app/agents/sentiment/data/news.db", "data/sentiment/news.db", True),  # Sentiment
    ("agents/macro/data/macro.db", "macro-data/macro.db", True),                     # Macro
    ("agents/macro/data/drop", "macro-data/drop", True),
    ("agents/macro/data/manual", "macro-data/manual", False),
    ("agents/macro/data/downloads", "macro-data/downloads", False),
]
SKIP = ("backup", ".zip", "__pycache__")

missing = [s for s, _, req in ITEMS if req and not (repo / s).exists()]
if missing:
    sys.exit(f"missing required data: {missing}")


def keep(info):
    return None if any(s in info.name for s in SKIP) else info


with tarfile.open(out, "w:gz") as tar:
    for src, name, _ in ITEMS:
        p = repo / src
        if p.exists():
            tar.add(p, arcname=name, filter=keep)
            print("packed ", src)
        else:
            print("absent ", src)
print(f"{out}: {out.stat().st_size / 1e6:.0f} MB")
