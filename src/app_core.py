"""Data access and predictions for app.py (no Streamlit layout here)."""
import json
from copy import deepcopy
from itertools import combinations
from math import factorial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import mod_a_features as maf
import mod_b_features as mbf
import season_sim as ss

ROOT = Path(__file__).resolve().parents[1]
READY = ROOT / "data" / "app_ready"

TEAMS = {  # teamId: (city + name, short code)
    1610612737: ("Atlanta Hawks", "ATL"), 1610612738: ("Boston Celtics", "BOS"),
    1610612739: ("Cleveland Cavaliers", "CLE"), 1610612740: ("New Orleans Pelicans", "NOP"),
    1610612741: ("Chicago Bulls", "CHI"), 1610612742: ("Dallas Mavericks", "DAL"),
    1610612743: ("Denver Nuggets", "DEN"), 1610612744: ("Golden State Warriors", "GSW"),
    1610612745: ("Houston Rockets", "HOU"), 1610612746: ("Los Angeles Clippers", "LAC"),
    1610612747: ("Los Angeles Lakers", "LAL"), 1610612748: ("Miami Heat", "MIA"),
    1610612749: ("Milwaukee Bucks", "MIL"), 1610612750: ("Minnesota Timberwolves", "MIN"),
    1610612751: ("Brooklyn Nets", "BKN"), 1610612752: ("New York Knicks", "NYK"),
    1610612753: ("Orlando Magic", "ORL"), 1610612754: ("Indiana Pacers", "IND"),
    1610612755: ("Philadelphia 76ers", "PHI"), 1610612756: ("Phoenix Suns", "PHX"),
    1610612757: ("Portland Trail Blazers", "POR"), 1610612758: ("Sacramento Kings", "SAC"),
    1610612759: ("San Antonio Spurs", "SAS"), 1610612760: ("Oklahoma City Thunder", "OKC"),
    1610612761: ("Toronto Raptors", "TOR"), 1610612762: ("Utah Jazz", "UTA"),
    1610612763: ("Memphis Grizzlies", "MEM"), 1610612764: ("Washington Wizards", "WAS"),
    1610612765: ("Detroit Pistons", "DET"), 1610612766: ("Charlotte Hornets", "CHA"),
}
TEAM_IDS = sorted(TEAMS, key=lambda t: TEAMS[t][0])


def team_name(t):
    return TEAMS[int(t)][0]


def code(t):
    return TEAMS[int(t)][1]


def logo_url(t):
    """Official NBA CDN logo; team ids in this project are NBA.com team ids."""
    return f"https://cdn.nba.com/logos/nba/{int(t)}/global/L/logo.svg"


def logo(t, size=24):
    """<img> tag for inline use in st.markdown / html() blocks."""
    return (f'<img class="team-logo" src="{logo_url(t)}" alt="{code(t)}" width="{size}" height="{size}" '
            f'loading="lazy" style="width:{size}px;height:{size}px">')


@st.cache_data(show_spinner=False)
def table(name):
    return pd.read_parquet(READY / f"{name}.parquet")


@st.cache_data(show_spinner=False, max_entries=200)
def player_box(game_id):
    return pd.read_parquet(READY / "player_box.parquet", filters=[("gameId", "==", int(game_id))])


@st.cache_data(show_spinner=False, max_entries=200)
def player_dnp(game_id):
    """Players of the game who did not play, with the reason. Empty if the table has not been built."""
    path = READY / "player_dnp.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["gameId", "personId", "name", "playerteamId", "comment"])
    return pd.read_parquet(path, filters=[("gameId", "==", int(game_id))])


@st.cache_resource(show_spinner=False)
def model_a():
    return maf.load_model(ROOT)


@st.cache_resource(show_spinner=False)
def model_b():
    return joblib.load(ROOT / "models" / "mod_b_player.pkl")


@st.cache_data(show_spinner=False)
def band_b():
    return json.loads((READY / "mod_b_band.json").read_text())


def mae_for(target, prediction):
    """Test MAE of predictions at a similar level."""
    b = band_b()[target]
    return b["mae"][int(np.digitize(prediction, b["edges"]))]


# ------------------------------------------------------------------ Mod A
FACTORS = {
    "Elo farkı": ["elo_diff"],
    "Hücum / savunma verimliliği": ["net_rtg_diff", "off_rtg_diff", "def_rtg_diff"],
    "Sezon galibiyet yüzdesi": ["win_pct_diff"],
    "Son 5 maç formu": ["win_rate_last5_diff", "avg_points_last5_diff", "avg_points_allowed_diff"],
    "Dinlenme ve art arda maç": ["rest_diff", "home_b2b", "away_b2b"],
}


@st.cache_data(show_spinner=False)
def feature_cov():
    """How Mod A's features move together (covariance, written by build_app_data.py)."""
    c = json.loads((READY / "mod_a_cov.json").read_text())
    return pd.DataFrame(c["cov"], index=c["features"], columns=c["features"])


def shapley(predict, x, groups, cov):
    """Exact Shapley values against x = 0 (two equal, equally rested teams).

    base + sum(values) == predict(x), so the values are percentage points.
    A subset knows only some of the features. The others get the value expected from the known ones
    (cov): a team with a low Elo is expected to have a low win % too, so the two share their effect.
    With 0 instead, win % pointed the wrong way, because it was judged between teams of equal Elo.
    """
    names, n = list(groups), len(groups)
    row = x.iloc[0].to_numpy(float)
    cov = cov.loc[x.columns, x.columns].to_numpy(float)
    sd = np.where(np.diag(cov) > 0, np.sqrt(np.diag(cov)), 1)
    corr = cov / np.outer(sd, sd)
    subsets = [s for r in range(n + 1) for s in combinations(range(n), r)]
    X = np.zeros((len(subsets), x.shape[1]))
    for k, s in enumerate(subsets):
        known = [x.columns.get_loc(c) for i in s for c in groups[names[i]]]
        if known:
            weights = corr[:, known] @ np.linalg.pinv(corr[np.ix_(known, known)], rcond=1e-4)
            X[k] = weights @ (row[known] / sd[known]) * sd
            X[k, known] = row[known]
    v = dict(zip(subsets, predict(pd.DataFrame(X, columns=x.columns))))
    phi = {}
    for i, name in enumerate(names):
        phi[name] = round(sum(factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
                              * (v[tuple(sorted(s + (i,)))] - v[s]) for s in subsets if i not in s), 12) + 0.0
    return v[()], phi


@st.cache_data(show_spinner=False)
def predict_game(home, away, date):
    """Home win probability, factor contributions and both teams' pre-game numbers."""
    s = table("team_state_a").set_index("teamId")
    h, a = s.loc[home].copy(), s.loc[away].copy()
    for t in (h, a):
        t["days_rest"] = min(max((pd.Timestamp(date).normalize() - t["last_game"]).days, 0), maf.REST_CAP)
        t["b2b"] = int(t["days_rest"] <= 1)
    x = {f"{c}_diff": h[c] - a[c] for c in ["elo", "net_rtg", "off_rtg", "def_rtg", "win_pct", "win_rate_last5",
                                           "avg_points_last5", "avg_points_allowed"]}
    x.update(rest_diff=h["days_rest"] - a["days_rest"], home_b2b=h["b2b"], away_b2b=a["b2b"])
    bundle = model_a()
    X = pd.DataFrame([x])[bundle["features"]].astype(float)

    def predict(d):
        return maf.win_prob(bundle, d)

    base, phi = shapley(predict, X, FACTORS, feature_cov())
    elo = 1 / (1 + 10 ** (-(x["elo_diff"] + bundle["elo"]["home_adv"]) / 400))
    return {"p": float(predict(X)[0]), "base": float(base), "factors": phi, "elo": float(elo),
            "home": h.to_dict(), "away": a.to_dict()}


@st.cache_data(show_spinner=False)
def last_games(team, season_start=None, n=5):
    """Newest first; preseason games left out."""
    t = table("team_box")
    t = t[(t["teamId"] == team) & (t["gameId"] // 10_000_000 != 1)]
    if season_start is not None:
        t = t[t["season"].str[:4].astype(int) == season_start]
    return t.head(n)


@st.cache_data(show_spinner=False)
def team_seasons():
    return table("team_seasons").set_index(["teamId", "season_start"])


def seasons_of(team):
    return sorted(team_seasons().loc[team].index, reverse=True)


def season_name(team, season_start):
    return team_seasons().loc[(int(team), int(season_start)), "name"]


def season_code(team, season_start):
    return team_seasons().loc[(int(team), int(season_start)), "code"]


SEASON_FACTORS = {"Elo farkı": FACTORS["Elo farkı"],
                  "Sezon galibiyet yüzdesi": ["win_pct_diff", "win_rate_last5_diff"],
                  "Hücum / savunma verimliliği": FACTORS["Hücum / savunma verimliliği"],
                  "Sayı ortalamaları": ["avg_points_last5_diff", "avg_points_allowed_diff"]}


def season_profile(t):
    """Model inputs of one team-season, or of the whole table, against the league average of its season."""
    return {"elo": t["elo"], "win_pct": t["win_pct"], "win_rate_last5": t["win_pct"],
            "off_rtg": t["off_rtg"] - t["lg_rtg"], "def_rtg": t["def_rtg"] - t["lg_rtg"],
            "net_rtg": t["off_rtg"] - t["def_rtg"],
            "avg_points_last5": t["pts"] - t["lg_pts"], "avg_points_allowed": t["opp"] - t["lg_pts"]}


@st.cache_data(show_spinner=False)
def season_cov():
    """feature_cov for the season averages that predict_seasons uses."""
    f = model_a()["features"]
    c = pd.DataFrame(season_profile(team_seasons())).add_suffix("_diff").cov()
    return c.reindex(index=f, columns=f, fill_value=0.0)


@st.cache_data(show_spinner=False)
def predict_seasons(home, away):
    """Two teams from any seasons: home / away = (teamId, season_start).

    Ratings and points are differences from the team's own league average, because scoring
    levels differ between eras. Last-5 form is replaced by the season average; rest is equal.
    Home court counts as in the training seasons (1999-2023), not as today (no home_shift).
    """
    s = team_seasons()
    h, a = s.loc[home], s.loc[away]
    rh, ra = season_profile(h), season_profile(a)
    x = {f"{c}_diff": rh[c] - ra[c] for c in rh}
    x.update(rest_diff=0, home_b2b=0, away_b2b=0)
    bundle = model_a()
    X = pd.DataFrame([x])[bundle["features"]].astype(float)

    def predict(d):
        return bundle["model"].predict_proba(d)[:, 1]

    base, phi = shapley(predict, X, SEASON_FACTORS, season_cov())
    elo = 1 / (1 + 10 ** (-(x["elo_diff"] + bundle["elo"]["home_adv"]) / 400))
    return {"p": float(predict(X)[0]), "base": float(base), "factors": phi, "elo": float(elo),
            "home": h.to_dict(), "away": a.to_dict()}


# ------------------------------------------------------------------ Mod B
def predict_player(pid, opp, is_home, date, out=(), starter=None):
    state, teams = table("player_state_b"), table("team_state_b").set_index("teamId")
    me = state[state["personId"] == pid].iloc[0]
    starters = set(state.loc[state["starter_now"] == 1, "personId"])
    if starter is not None:
        (starters.add if starter else starters.discard)(pid)
    rows = mbf.predict_rows(state, teams, me["playerteamId"], opp, is_home, date,
                            [o for o in out if o != pid], starters)
    b = model_b()
    x = rows[rows["personId"] == pid][b["features"]].astype(float).fillna(b["fill"])
    return {t: max(float(m.predict(x)[0]), 0.0) for t, m in b["models"].items()}


def next_game(team):
    s = table("schedule")
    s = s[(s["homeTeamId"] == team) | (s["awayTeamId"] == team)]
    return None if s.empty else s.iloc[0]


# ------------------------------------------------------------------ season simulation
@st.cache_resource(show_spinner=False)
def season_start():
    tg = maf.load_team_games(ROOT / "data" / "Games_join_TeamStatistics.parquet")
    return ss.Season(tg, model_a(), 1), *ss.season_games(table("team_box"), table("schedule"))


@st.cache_data(show_spinner=False, max_entries=50)
def play_one_season(seed):
    """One random season: standings and bracket with the results that happened in it."""
    start, played, schedule = season_start()
    s = deepcopy(start)
    s.rng = np.random.default_rng(seed)
    wins, seeds, _, log, _ = ss.rest_of_season(s, played, schedule)
    t = table("season_table")[["teamId", "conf", "wins_now", "losses_now"]].copy()
    col = t["teamId"].map(ss.COL)
    t["wins"], t["seed"] = wins[0][col], seeds[0][col]
    return t.sort_values(["conf", "seed"]), ss.bracket_table(log, seeds[0])


@st.cache_data(show_spinner=False)
def season_backtest():
    return json.loads((READY / "season_backtest.json").read_text())


# ------------------------------------------------------------------ Mod D
SPACES = {"PCA": ["PC1", "PC2", "PC3", "PC4", "PC5"], "Autoencoder": ["AE_1", "AE_2", "AE_3"]}
ARCHETYPES = {"Oyun kurucu (0)": "Skorer oyun kurucu", "Oyun kurucu (3)": "Top çalan oyun kurucu"}


@st.cache_data(show_spinner=False)
def player_space():
    d = table("player_space").copy()
    d["arketip"] = d["arketip"].replace(ARCHETYPES)
    return d


def similar(pid, season, space, same_season, n=5):
    """n closest other players (each player once, with the closest season).

    The space holds per-36 rates only, so minutes per game is added as one more axis (the role):
    otherwise a bench player's numbers, scaled up to 36 minutes, put him next to the stars.
    It is scaled to the space's typical axis spread, so it weighs like one more component.
    """
    d = player_space()
    me = d[(d["personId"] == pid) & (d["season"] == season)].iloc[0]
    pool = d[(d["personId"] != pid) & ((d["season"] == season) | (not same_season))]
    cols = SPACES[space]
    role = (pool["mpg"] - me["mpg"]) / d["mpg"].std() * d[cols].std().mean()
    dist = np.sqrt(((pool[cols] - me[cols].astype(float)) ** 2).sum(axis=1) + role ** 2)
    return me, pool.assign(mesafe=dist).sort_values("mesafe").drop_duplicates("personId").head(n)
