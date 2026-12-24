"""How good is the season simulation? Runs it on 13 December of the test seasons.

python src/season_sim_backtest.py   ->   data/app_ready/season_backtest.json
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import mod_a_features as maf
import season_sim as ss

ROOT = Path(__file__).resolve().parents[1]
CUP_FINALS = ["2023-12-09", "2024-12-17", "2025-12-16"]      # do not count in the standings


def main(seasons=(2023, 2024, 2025), n=3000):
    path = ROOT / "data" / "Games_join_TeamStatistics.parquet"
    tg = maf.load_team_games(path).merge(pd.read_parquet(path, columns=["gameId", "teamId", "gameType"]), on=["gameId", "teamId"])
    bundle = pickle.load(open(ROOT / "models" / "mod_a_winner.pkl", "rb"))
    out = []
    for y in seasons:
        cut = pd.Timestamp(f"{y}-12-13")
        g = tg[(tg["season_start"] == y) & (tg["home"] == 1) & (tg["gameType"] == "Regular Season")].sort_values(["gameDay", "gameId"])
        cup = g["gameDay"].isin(pd.to_datetime(CUP_FINALS)) & (g.groupby("gameDay")["gameId"].transform("size") == 1)
        g = g[~cup].tail(1230)                                # older rows are preseason games
        rows = [(ss.to_day(r.gameDay), ss.COL[r.teamId], ss.COL[r.opponentTeamId], r.win == 1) for r in g.itertuples()]
        played = [x[1:] for x in rows if x[0] <= ss.to_day(cut)]
        past = tg[tg["gameDay"] <= cut]
        bundle["home_shift"] = maf.home_shift(bundle, past)   # home court as known on that day
        wins, _, stage, _, _ = ss.rest_of_season(ss.Season(past, bundle, n, y), played,
                                                 [x[:3] for x in rows if x[0] > ss.to_day(cut)])
        real = ss.head_to_head([x[1:] for x in rows]).sum(1)
        lo, hi = np.percentile(wins, [10, 90], axis=0)
        po = tg[(tg["season_start"] == y) & (tg["gameType"] == "Playoffs")].sort_values("gameDay")
        champion = ss.COL[po[po["win"] == 1]["teamId"].iloc[-1]]
        title = (stage == 6).mean(0)
        out.append({"season": y, "wins_mae": round(float(np.abs(wins.mean(0) - real).mean()), 2),
                    "in_80_band": round(float(((real >= lo) & (real <= hi)).mean()), 3),
                    "playoff_teams_correct": int(np.isin(ss.TEAMS[np.argsort(-(stage >= 2).mean(0))[:16]], po["teamId"].unique()).sum()),
                    "champion_prob": round(float(title[champion]), 3), "champion_rank": int((title > title[champion]).sum() + 1)})
        print(out[-1], flush=True)
    json.dump(out, open(ROOT / "data" / "app_ready" / "season_backtest.json", "w"))


if __name__ == "__main__":
    main()
