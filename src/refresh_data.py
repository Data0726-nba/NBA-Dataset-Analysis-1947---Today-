"""Brings the data up to date with the Kaggle dataset, then rebuilds everything the app reads.

    python src/refresh_data.py                  # download the latest data and rebuild
    python src/refresh_data.py --skip-download  # rebuild from the files already in data/
    python src/refresh_data.py --all-files      # also download the files the app does not use

Steps:
  1. Download the raw files from Kaggle (no API key needed) and check them against the
     files in data/: same columns, no fewer rows, last game not older. Only if every file
     passes are they copied into data/.
  2. Write PlayerStatistics.parquet (and PlayerStatisticsExtended.parquet) from the CSVs.
  3. Run the cleaning / feature notebooks in order (outputs are not saved into the .ipynb files).
  4. Run build_app_data.py.

The models (models/*.pkl), the Elo settings and the season-level clusters / archetypes
(mod_c_clusters, player_season_*) are not rebuilt: the app's features for new games are
computed from the new data with the trained models. Retrain by running the model notebooks.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA, SRC = ROOT / "data", ROOT / "src"
KAGGLE = "eoinamoore/historical-nba-data-and-player-box-scores"

# Files the app pipeline reads
RAW = ["Games.csv", "TeamStatistics.csv", "PlayerStatistics.csv", "Players.csv",
       "TeamHistories.csv", "LeagueSchedule26_27.csv"]
# Files in the dataset that only the analysis notebooks use (with --all-files)
RAW_EXTRA = ["PlayerStatisticsExtended.csv", "TeamStatisticsExtended.csv", "PlayerAwards.csv",
             "PlayByPlay.parquet", "LeagueSchedule24_25.csv", "LeagueSchedule25_26.csv"]
# Files with one row per game (or per player / team in a game): must not lose games
DATED = ["Games.csv", "TeamStatistics.csv", "PlayerStatistics.csv",
         "PlayerStatisticsExtended.csv", "TeamStatisticsExtended.csv"]
PARQUET_COPIES = {"PlayerStatistics.csv": "PlayerStatistics.parquet",
                  "PlayerStatisticsExtended.csv": "PlayerStatisticsExtended.parquet"}

NOTEBOOKS = [
    "games_clean",                 # Games.csv            -> games_clean.csv
    "team_statistics",             # TeamStatistics.csv   -> team_statistics_clean.parquet
    "Games_join_TeamStatistics",   #                      -> Games_join_TeamStatistics.parquet
    "player_statistics_cleaning",  # PlayerStatistics     -> player_stats_clean.parquet
    "clean_players",               #                      -> clean_players.parquet
    "features_mod_b",              #                      -> features_mod_b.parquet
]


def step(title):
    print(f"\n=== {title}", flush=True)


def columns(path):
    if path.suffix == ".parquet":
        return pq.read_schema(path).names
    return pd.read_csv(path, nrows=0).columns.tolist()


def game_dates(path):
    """Number of rows and last game time of a file with a gameDateTimeEst column."""
    d = pd.read_csv(path, usecols=["gameDateTimeEst"], low_memory=False)["gameDateTimeEst"]
    return len(d), pd.to_datetime(d, errors="coerce", format="mixed").max()


def check(name, new):
    """Reasons the downloaded file must not replace data/<name> (empty list: it may)."""
    old = DATA / name
    if not old.exists():
        return []
    problems = []
    if columns(new) != columns(old):
        added, gone = set(columns(new)) - set(columns(old)), set(columns(old)) - set(columns(new))
        problems.append(f"columns changed (added {sorted(added)}, removed {sorted(gone)}, or reordered)")
    elif name in DATED:
        (n_old, last_old), (n_new, last_new) = game_dates(old), game_dates(new)
        if n_new < n_old:
            problems.append(f"fewer rows ({n_new:,} < {n_old:,})")
        if last_new < last_old:
            problems.append(f"last game older ({last_new} < {last_old})")
        print(f"  {name:<30}{n_old:>10,} -> {n_new:>10,} rows   last game {last_old} -> {last_new}")
    return problems


def download(files):
    import kagglehub

    step(f"Download from Kaggle: {KAGGLE}")
    got = {}
    for name in files:
        print(f"  {name}", flush=True)
        got[name] = Path(kagglehub.dataset_download(KAGGLE, path=name))

    step("Check the downloaded files")
    problems = {name: p for name, path in got.items() if (p := check(name, path))}
    if problems:
        for name, p in problems.items():
            print(f"  {name}: " + "; ".join(p))
        sys.exit("Nothing was copied into data/: the dataset changed, check it before updating.")

    for name, path in got.items():
        shutil.copyfile(path, DATA / name)
    print(f"  copied {len(got)} files into data/")


def write_parquet(files):
    step("CSV -> parquet")
    for csv, out in PARQUET_COPIES.items():
        if csv not in files or not (DATA / csv).exists():
            continue
        tmp = DATA / f"{out}.tmp"
        pd.read_csv(DATA / csv, low_memory=False).to_parquet(tmp, index=False)
        if (DATA / out).exists() and pq.read_schema(tmp).names != pq.read_schema(DATA / out).names:
            print(f"  warning: columns of {out} changed")
        tmp.replace(DATA / out)
        print(f"  {out}")


def run_notebooks():
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    step("Notebooks")
    for name in NOTEBOOKS:
        t = time.time()
        print(f"  {name:<30}", end="", flush=True)
        nb = nbformat.read(SRC / f"{name}.ipynb", as_version=4)
        client = NotebookClient(nb, timeout=None, kernel_name="python3",
                                resources={"metadata": {"path": str(SRC)}})
        try:
            client.execute()
        except CellExecutionError as e:
            print("FAILED")
            sys.exit(f"{name}.ipynb failed (later steps not run):\n{e}")
        print(f"{time.time() - t:6.0f} s")


def last_game():
    g = pd.read_csv(DATA / "Games.csv", usecols=["gameId", "gameDateTimeEst"], low_memory=False)
    return set(g["gameId"]), pd.to_datetime(g["gameDateTimeEst"], format="mixed").max()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-download", action="store_true", help="use the files already in data/")
    ap.add_argument("--all-files", action="store_true", help="also download the files the app does not use")
    args = ap.parse_args()

    files = RAW + (RAW_EXTRA if args.all_files else [])
    ids_before, last_before = last_game()
    if not args.skip_download:
        download(files)
    write_parquet(files)
    run_notebooks()

    step("build_app_data.py")
    subprocess.run([sys.executable, str(SRC / "build_app_data.py")], cwd=ROOT, check=True)

    ids_after, last_after = last_game()
    step("Done")
    print(f"  last game {last_before} -> {last_after}, {len(ids_after - ids_before):,} new games")


if __name__ == "__main__":
    main()
