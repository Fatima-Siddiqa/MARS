"""Re-apply the current cleaning + entity-linking rules to articles already stored.

FinBERT scores are kept (they depend only on the headline); only article_entities
changes. PSX announcements keep their filing ticker. A snapshot of the database is
written first.

    python -m app.agents.sentiment.newsagent.relink            # apply
    python -m app.agents.sentiment.newsagent.relink --dry-run  # report only
"""
import argparse
import json
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from app.agents.sentiment.newsagent import cleaning, config
from app.agents.sentiment.newsagent.entities import link_article


def _snapshot(conn, db_path: Path) -> Path:
    snap_dir = config.SNAPSHOT_DIR
    snap_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = snap_dir / f"news_before_relink_{stamp}.db"
    dst = sqlite3.connect(str(target))
    try:
        conn.backup(dst)
    finally:
        dst.close()
    return target


def _key(ents):
    return sorted((e["entity_type"], e["entity_id"], float(e["relevance"])) for e in ents)


def relink(conn, dry_run=False):
    conn.row_factory = sqlite3.Row
    stats = Counter()
    before, after = Counter(), Counter()
    examples = {"junk": [], "unlinked": [], "changed": []}
    articles = conn.execute(
        "SELECT id, kind, source, outlet, headline, summary, text, psx_symbol FROM articles"
    ).fetchall()
    for a in articles:
        old = [dict(r) for r in conn.execute(
            "SELECT entity_type, entity_id, relevance, matched_name "
            "FROM article_entities WHERE article_id = ?", (a["id"],))]
        for e in old:
            if e["entity_type"] == "ticker":
                before[e["entity_id"]] += 1
        if a["kind"] == "announcement" and a["psx_symbol"]:
            new = old  # the filing itself names the company
        elif cleaning.is_junk(a["headline"]):
            new = []
            stats["junk"] += 1
            if len(examples["junk"]) < 15:
                examples["junk"].append(a["headline"])
        else:
            _, is_pk = cleaning.credibility(a["outlet"])
            new = link_article(a["headline"], a["summary"], a["text"] or "", is_pk,
                               a["source"] or "")
        for e in new:
            if e["entity_type"] == "ticker":
                after[e["entity_id"]] += 1
        if _key(old) == _key(new):
            stats["unchanged"] += 1
            continue
        stats["changed"] += 1
        if not new:
            stats["now_unlinked"] += 1
            if len(examples["unlinked"]) < 25:
                examples["unlinked"].append(
                    (a["headline"], [e["entity_id"] for e in old]))
        elif len(examples["changed"]) < 25:
            examples["changed"].append(
                (a["headline"], [e["entity_id"] for e in old], [e["entity_id"] for e in new]))
        if not dry_run:
            conn.execute("DELETE FROM article_entities WHERE article_id = ?", (a["id"],))
            for e in new:
                conn.execute(
                    "INSERT INTO article_entities "
                    "(article_id, entity_type, entity_id, relevance, matched_name) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (a["id"], e["entity_type"], e["entity_id"], e["relevance"],
                     e.get("matched_name")),
                )
    if not dry_run:
        conn.commit()
    return {
        "articles": len(articles),
        **stats,
        "ticker_links_before": dict(before),
        "ticker_links_after": dict(after),
        "examples": examples,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=str(config.DB_PATH))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    db_path = Path(a.db)
    conn = sqlite3.connect(str(db_path))
    try:
        if not a.dry_run:
            print(f"Snapshot: {_snapshot(conn, db_path)}")
        report = relink(conn, a.dry_run)
    finally:
        conn.close()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
