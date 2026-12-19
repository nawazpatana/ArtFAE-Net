"""Append the works viewers identified with "Know the artwork?" links to the curated list, scripts/extra_works.csv.

The app writes each such work to the server log once, as a line containing
    SUGGESTED_EXTRA_WORK {"artist": ..., "date": ..., "image_url": ..., "in_index": ..., "link": ...,
                          "title": ..., "wikidata_id": ...}
(iconography.log_suggested_work; on Streamlit Cloud: "Manage app" -> the log). Paste log text (any amount, any
other lines, timestamps in front) into a file or stdin; this finds those lines and appends the valid new rows:

  - valid: a Wikidata item ID, an image URL (https), artist, title and a year (3-4 digits), as add_extra_works.py
    requires; rows without them are reported and left out (fill them in by hand if you want the work)
  - left out as well: works already in the artwork index (in_index), and duplicates: the same Wikidata ID twice in
    the paste or already in the list (the first one wins)

The list is checked with add_extra_works.read_list before it is replaced (written to a temporary file first), so a
bad row never reaches it. Then run add_extra_works.py, upload the index to Hugging Face and pin it again.

    /workspace/.venv/bin/python scripts/import_suggested_works.py pasted_log.txt
    pbpaste | /workspace/.venv/bin/python scripts/import_suggested_works.py --dry-run
"""
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
import add_extra_works as extra  # noqa: E402

TAG = "SUGGESTED_EXTRA_WORK"  # = iconography.SUGGEST_TAG (tests/test_suggested_works.py checks it)


def parse_lines(text: str) -> tuple[list[dict], list[str]]:
    """The JSON objects after each SUGGESTED_EXTRA_WORK tag in the text, in order -> (rows, problems)."""
    rows, problems, dec = [], [], json.JSONDecoder()
    for n, line in enumerate(text.splitlines(), start=1):
        at = line.find(TAG)
        if at < 0:
            continue
        rest = line[at + len(TAG):].lstrip()
        try:
            obj, _ = dec.raw_decode(rest)
        except ValueError:
            problems.append(f"line {n}: no JSON after {TAG}")
            continue
        if not isinstance(obj, dict):
            problems.append(f"line {n}: not a JSON object")
            continue
        rows.append({**{k: str(v if v is not None else "").strip() for k, v in obj.items()}, "_line": str(n)})
    return rows, problems


def why_invalid(r: dict) -> str:
    """"" when the row can go into extra_works.csv, else the reason."""
    if r.get("in_index"):
        return f"already in the artwork index ({r['in_index']})"
    if not extra._QID.fullmatch(r.get("wikidata_id", "")):
        return "no Wikidata item"
    if not re.match(r"https://\S+$", r.get("image_url", "")):
        return "no image URL (Wikidata records no image)"
    if not r.get("artist") or not r.get("title"):
        return "no artist or title"
    if not re.fullmatch(r"\d{3,4}", r.get("date", "")):
        return "no year"
    if any("\n" in r.get(k, "") or "\r" in r.get(k, "") for k in extra.COLUMNS):
        return "a line break in a field"
    return ""


def select(rows: list[dict], existing: set) -> tuple[list[dict], list[tuple[dict, str]]]:
    """-> (new valid rows in extra_works.csv's columns, [(row, reason left out)])."""
    new, left, seen = [], [], set(existing)
    for r in rows:
        reason = why_invalid(r)
        if not reason and r["wikidata_id"] in seen:
            reason = "already in the list" if r["wikidata_id"] in existing else "duplicate in the paste"
        if reason:
            left.append((r, reason))
            continue
        seen.add(r["wikidata_id"])
        new.append({k: r[k] for k in extra.COLUMNS})
    return new, left


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to the list; the result is checked with read_list before it replaces the file."""
    old = path.read_text(encoding="utf-8")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=extra.COLUMNS, lineterminator="\n")
    for r in rows:
        w.writerow(r)
    tmp = path.with_suffix(".tmp.csv")
    tmp.write_text(old + ("" if old.endswith("\n") or not old else "\n") + buf.getvalue(), encoding="utf-8")
    try:
        extra.read_list(tmp)
    except ValueError:
        tmp.unlink()
        raise
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", help="files with pasted log text (default: stdin)")
    ap.add_argument("--list", default=str(extra.CSV))
    ap.add_argument("--dry-run", action="store_true", help="report, do not change the list")
    a = ap.parse_args(argv)
    text = "\n".join(Path(f).read_text(encoding="utf-8", errors="replace") for f in a.logs) if a.logs \
        else sys.stdin.read()
    path = Path(a.list)
    existing = {r["wikidata_id"] for r in extra.read_list(path)}
    rows, problems = parse_lines(text)
    new, left = select(rows, existing)
    print(f"{len(rows)} {TAG} line(s); {len(new)} new, {len(left)} left out; {len(existing)} already in {path.name}")
    for p in problems:
        print(f"  ! {p}")
    for r, why in left:
        print(f"  - line {r['_line']}: {r.get('wikidata_id') or '?'} {r.get('artist', '')}, {r.get('title', '')}: {why}")
    for r in new:
        print(f"  + {r['wikidata_id']} {r['artist']}, {r['title']} ({r['date']})")
    if new and not a.dry_run:
        append_rows(path, new)
        print(f"appended to {path}; next: scripts/add_extra_works.py, upload the index, pin it")
    elif a.dry_run:
        print("dry run: the list is not changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
