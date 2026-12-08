"""Refresh the Smogon usage snapshot the crystal_battle corpus and the tools read.

Manual on purpose. The gold answers in eval/ are tied to the snapshot ("Leftovers 45%",
"Great Tusk is the most used"), so a new month can fail the eval and the pre-push hook
without anything being broken. Nothing here runs on a timer.

Three steps, each its own invocation, run from the repo root:
  .venv/bin/python api/refresh_stats.py              fetch the newest month to a staging
                                                     directory and report what moved;
                                                     the live data is not touched
  .venv/bin/python api/refresh_stats.py --apply      back up the live files, swap the
                                                     staged month in, re-ingest
  .venv/bin/python api/refresh_stats.py --rollback   put the backup back, re-ingest

What is refreshed (all under CRYSTAL_BATTLE_PATH):
  showdown/<fmt>_chaos.json         every format already there, at the rating cutoff the
                                    current file was fetched with
  monotype/smogon_stats/<month>/    via crystal-battle's own fetch_smogon_stats.py; the
                                    newest month directory is the one that gets read

After --apply: restart the service (the tools cache the old files), run the evals, and
for each failing gold row read the new passage and re-derive the expected answer.
"""
import argparse
import asyncio
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from config import settings

BASE = "https://www.smogon.com/stats"
UA = "grounded-rag stats refresh"
CACHE = Path.home() / ".cache" / "grounded-rag"
STAGING = CACHE / "stats-staging"
BACKUP = CACHE / "stats-backup"
TOP = 15


def _root() -> Path:
    if not settings.crystal_battle_path:
        sys.exit("CRYSTAL_BATTLE_PATH is not set in .env")
    return Path(settings.crystal_battle_path)


def _get(url: str) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": UA}), timeout=120) as r:
        return r.read()


def latest_remote_month() -> str:
    """Newest plain YYYY-MM directory on the stats index (DLC splits are skipped)."""
    months = re.findall(r'href="(20\d\d-\d\d)/"', _get(f"{BASE}/").decode())
    if not months:
        sys.exit(f"no month directories found at {BASE}/")
    return max(months)


def _chaos_files(root: Path) -> list[Path]:
    return sorted((root / "showdown").glob("*_chaos.json"))


def _monotype_months(root: Path) -> list[str]:
    sdir = root / "monotype" / "smogon_stats"
    return sorted(p.name for p in sdir.glob("20*-*") if p.is_dir())


# ============================================================
# REPORT
# ============================================================


def ranking(chaos: dict[str, Any]) -> list[tuple[str, float]]:
    """(name, usage percent) for every Pokemon, most used first."""
    rows = [(name, 100 * mon.get("usage", 0.0)) for name, mon in chaos["data"].items()]
    return sorted(rows, key=lambda r: -r[1])


def diff_lines(old: list[tuple[str, float]], new: list[tuple[str, float]],
               top: int = TOP) -> list[str]:
    """The new top of the ranking, each row with where it stood before."""
    was = {name: (i + 1, pct) for i, (name, pct) in enumerate(old)}
    out: list[str] = []
    for i, (name, pct) in enumerate(new[:top], 1):
        if name in was:
            rank, old_pct = was[name]
            move = "same rank" if rank == i else f"was #{rank}"
            out.append(f"  #{i:<2} {name:<22} {pct:5.1f}%  ({move}, {old_pct:.1f}%)")
        else:
            out.append(f"  #{i:<2} {name:<22} {pct:5.1f}%  (new to the format)")
    gone = [name for name, _ in old[:top] if name not in {n for n, _ in new[:top]}]
    if gone:
        out.append(f"  left the top {top}: {', '.join(gone)}")
    return out


def _report(root: Path, stage: Path) -> None:
    for live in _chaos_files(root):
        staged = stage / "showdown" / live.name
        if not staged.exists():
            print(f"\n{live.name}: not staged (fetch failed), the live file would stay")
            continue
        old, new = json.loads(live.read_text()), json.loads(staged.read_text())
        print(f"\n{live.name}: {old['info']['number of battles']} battles live, "
              f"{new['info']['number of battles']} staged")
        print("\n".join(diff_lines(ranking(old), ranking(new))))
    n = len(list((stage / "monotype").rglob("*.txt")))
    months = _monotype_months(root)
    print(f"\nmonotype: {n} files staged; the live month is {months[-1] if months else 'none'}")


# ============================================================
# FETCH, APPLY, ROLLBACK
# ============================================================


def fetch(root: Path, month: str) -> Path:
    stage = STAGING / month
    (stage / "showdown").mkdir(parents=True, exist_ok=True)
    for live in _chaos_files(root):
        fmt = live.stem.removesuffix("_chaos")
        cutoff = int(json.loads(live.read_text())["info"]["cutoff"])
        dest = stage / "showdown" / live.name
        if dest.exists():
            continue
        url = f"{BASE}/{month}/chaos/{fmt}-{cutoff}.json"
        t = time.perf_counter()
        try:
            data = _get(url)
            json.loads(data)["data"]            # a truncated download must not be staged
        except Exception as e:
            print(f"  ! {url}: {e}")
            continue
        dest.write_bytes(data)
        print(f"  {url} ({len(data) / 1e6:.1f} MB, {time.perf_counter() - t:.1f} s)")
    script = root / "monotype" / "smogon_stats" / "fetch_smogon_stats.py"
    done = subprocess.run([sys.executable, str(script), "--month", month,
                           "--out-root", str(stage / "monotype")])
    if done.returncode:
        print("  ! some monotype files failed; rerun to retry them before applying")
    return stage


def _ingest() -> None:
    import ingest
    asyncio.run(ingest.main(["crystal_battle"]))


def apply(root: Path, month: str) -> None:
    stage = STAGING / month
    if not stage.exists():
        sys.exit(f"nothing staged for {month}; run without --apply first")
    mono_live = root / "monotype" / "smogon_stats" / month
    if mono_live.exists():
        sys.exit(f"{mono_live} already exists; that month is already live")
    if BACKUP.exists():
        shutil.rmtree(BACKUP)                   # one level of undo
    (BACKUP / "showdown").mkdir(parents=True)
    swapped: list[str] = []
    for live in _chaos_files(root):
        staged = stage / "showdown" / live.name
        if staged.exists():
            shutil.copy2(live, BACKUP / "showdown" / live.name)
            shutil.copy2(staged, live)
            swapped.append(live.name)
    has_mono = any((stage / "monotype").rglob("*.txt"))
    if has_mono:
        shutil.copytree(stage / "monotype", mono_live)
    (BACKUP / "applied.json").write_text(json.dumps(
        {"month": month, "chaos": swapped, "monotype": has_mono}))
    print(f"swapped in {month}: {', '.join(swapped) or 'no chaos files'}"
          f"{', monotype' if has_mono else ''}; backup in {BACKUP}")
    _ingest()
    print("\nNext, by hand:\n"
          "  systemctl --user restart grounded-rag.service   (the tools cache the old files)\n"
          "  .venv/bin/python -m eval.run_eval\n"
          "  .venv/bin/python -m eval.run_multistep\n"
          "A failing row whose expected answer quotes a usage figure or a ranking is stale\n"
          "gold: read the new passage and re-derive it. Anything else is a real regression;\n"
          "--rollback undoes this refresh.")


def rollback(root: Path) -> None:
    note = BACKUP / "applied.json"
    if not note.exists():
        sys.exit(f"no backup in {BACKUP}")
    done = json.loads(note.read_text())
    for name in done["chaos"]:
        shutil.copy2(BACKUP / "showdown" / name, root / "showdown" / name)
    if done["monotype"]:
        shutil.rmtree(root / "monotype" / "smogon_stats" / done["month"])
    shutil.rmtree(BACKUP)
    print(f"rolled back {done['month']}")
    _ingest()
    print("\nRestart the service: systemctl --user restart grounded-rag.service")


def main() -> None:
    ap = argparse.ArgumentParser(description="Refresh the Smogon usage snapshot by hand.")
    ap.add_argument("--month", help="YYYY-MM; default is the newest month Smogon has published")
    ap.add_argument("--apply", action="store_true", help="swap the staged month in and re-ingest")
    ap.add_argument("--rollback", action="store_true", help="undo the last --apply")
    args = ap.parse_args()
    root = _root()
    if args.rollback:
        return rollback(root)
    month = args.month or latest_remote_month()
    if args.apply:
        return apply(root, month)
    print(f"staging {month} in {STAGING / month}")
    _report(root, fetch(root, month))
    print(f"\nNothing live was changed. To use it: api/refresh_stats.py --apply --month {month}")


if __name__ == "__main__":
    main()
