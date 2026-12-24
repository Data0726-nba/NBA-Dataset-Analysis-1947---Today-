"""Plays the rest of the season with Mod A, many times at once (Monte Carlo).

Every simulated game uses Mod A's win probability, and its result updates the
same values the model reads (Elo, ratings, win %, last-5 form, rest), so a hot
or cold run changes the games after it - as in a real season.
Arrays have one row per simulation and one column per team.
"""
from statistics import NormalDist

import numpy as np
import pandas as pd

import mod_a_features as maf

MARGIN_SD, TOTAL_SD = 13.0, 18.0      # spread of point margin / total points around the expectation
EAST = [1610612737, 1610612738, 1610612739, 1610612741, 1610612748, 1610612749, 1610612751, 1610612752,
        1610612753, 1610612754, 1610612755, 1610612761, 1610612764, 1610612765, 1610612766]
WEST = [1610612740, 1610612742, 1610612743, 1610612744, 1610612745, 1610612746, 1610612747, 1610612750,
        1610612756, 1610612757, 1610612758, 1610612759, 1610612760, 1610612762, 1610612763]
TEAMS = np.array(EAST + WEST)         # column order: 0-14 East, 15-29 West
COL = {t: i for i, t in enumerate(TEAMS)}
CONFS = {"Doğu": np.arange(15), "Batı": np.arange(15, 30)}
HOSTS = [1, 1, 0, 0, 1, 0, 1]         # 2-2-1-1-1: 1 = better record at home
STAGES = ["Playoff dışı", "Play-in", "1. tur", "Yarı final", "Konferans finali", "Final", "Şampiyon"]

_grid = np.linspace(1e-4, 1 - 1e-4, 2001)
_probit = np.array([NormalDist().inv_cdf(p) for p in _grid])


class ModelA:
    """Mod A's calibrated logistic regression as plain arrays (fast for many rows), with today's home court."""

    def __init__(self, bundle):
        self.features, self.parts, self.shift = bundle["features"], [], bundle["home_shift"]
        for c in bundle["model"].calibrated_classifiers_:
            scaler, lr = c.estimator[0], c.estimator[-1]
            w = lr.coef_[0] / scaler.scale_
            self.parts.append((w, lr.intercept_[0] - w @ scaler.mean_, c.calibrators[0].a_, c.calibrators[0].b_))

    def __call__(self, f):
        X = np.column_stack([f[c] for c in self.features])
        p = np.mean([1 / (1 + np.exp(a * (X @ w + b0) + b)) for w, b0, a, b in self.parts], axis=0)
        return maf.shifted(p, self.shift)


class Season:
    """State of every team in n simulations, starting from the games in tg."""

    def __init__(self, tg, bundle, n=1, seed=0):
        self.n, self.rng, self.model = n, np.random.default_rng(seed), ModelA(bundle)
        self.elo_cfg = bundle["elo"]
        tg = tg.sort_values(["teamId", "gameDay", "gameId"]).copy()
        tg["poss"] = (tg["fieldGoalsAttempted"] + 0.44 * tg["freeThrowsAttempted"]
                      - tg["reboundsOffensive"] + tg["turnovers"])
        tg["poss"] = tg.groupby("gameId")["poss"].transform("mean")
        year = tg["season_start"].max()
        now, prev = tg[tg["season_start"] == year], tg[tg["season_start"] == year - 1]

        def cols(s):
            return s.reindex(TEAMS).to_numpy(float)

        def full(a):
            return np.repeat(np.asarray(a, float)[None], n, axis=0)

        g, q = now.groupby("teamId"), prev.groupby("teamId")
        self.games, self.wins = full(cols(g.size())), full(cols(g["win"].sum()))
        self.pts, self.opp, self.poss = (full(cols(g[c].sum())) for c in ["teamScore", "opponentScore", "poss"])
        poss = cols(q["poss"].sum())
        self.prev_off = 100 * cols(q["teamScore"].sum()) / poss
        self.prev_def = 100 * cols(q["opponentScore"].sum()) / poss
        self.prev_win = cols(q["win"].mean())
        self.last5 = {c: np.stack([full(cols(tg.groupby("teamId")[c].nth(-k - 1).set_axis(
            tg.groupby("teamId")["teamId"].nth(-k - 1)))) for k in range(5)], axis=2)
            for c in ["win", "teamScore", "opponentScore"]}
        self.last_day = full((cols(g["gameDay"].max().astype("int64")) // 86_400_000_000_000))
        state = _elo_after(tg, **self.elo_cfg)
        self.elo = full([state[t] for t in TEAMS])

    def _team(self, r, t, day):
        n, poss = self.games[r, t], self.poss[r, t]
        w = n / (n + maf.PRIOR_GAMES)
        off = w * 100 * self.pts[r, t] / poss + (1 - w) * self.prev_off[t]
        dfn = w * 100 * self.opp[r, t] / poss + (1 - w) * self.prev_def[t]
        rest = np.clip(day - self.last_day[r, t], 0, maf.REST_CAP)
        return {"elo": self.elo[r, t], "off_rtg": off, "def_rtg": dfn, "net_rtg": off - dfn,
                "win_pct": w * self.wins[r, t] / n + (1 - w) * self.prev_win[t],
                "win_rate_last5": self.last5["win"][r, t].mean(-1),
                "avg_points_last5": self.last5["teamScore"][r, t].mean(-1),
                "avg_points_allowed": self.last5["opponentScore"][r, t].mean(-1),
                "days_rest": rest, "b2b": (rest <= 1).astype(float), "poss": poss / n}

    def home_prob(self, home, away, day, rows=None):
        r = np.arange(self.n) if rows is None else rows
        h, a = self._team(r, home, day), self._team(r, away, day)
        f = {f"{c}_diff": h[c] - a[c] for c in ["elo", "off_rtg", "def_rtg", "net_rtg", "win_pct", "win_rate_last5",
                                               "avg_points_last5", "avg_points_allowed"]}
        f.update(rest_diff=h["days_rest"] - a["days_rest"], home_b2b=h["b2b"], away_b2b=a["b2b"])
        return self.model(f), h, a

    def play(self, home, away, day, rows=None, result=None):
        """Play one game in every simulation (or in `rows`). Returns home_win.
        home / away: a team column, or one per simulation. result: real (home pts, away pts, poss)."""
        r = np.arange(self.n) if rows is None else rows
        p, h, a = self.home_prob(home, away, day, r)
        if result is None:
            win = self.rng.random(len(r)) < p
            margin = MARGIN_SD * (np.interp(p, _grid, _probit) + self.rng.standard_normal(len(r)))
            margin = np.where(win, np.maximum(np.abs(margin), 1), -np.maximum(np.abs(margin), 1))
            poss = (h["poss"] + a["poss"]) / 2
            mean = poss * (h["off_rtg"] + a["off_rtg"] + h["def_rtg"] + a["def_rtg"]) / 200
            total = mean + TOTAL_SD * self.rng.standard_normal(len(r))
            hp, ap = (total + margin) / 2, (total - margin) / 2
        else:
            hp, ap, poss = result
            win = np.full(len(r), hp > ap)
        k, adv = self.elo_cfg["k"], self.elo_cfg["home_adv"]
        delta = k * (win - 1 / (1 + 10 ** (-(h["elo"] + adv - a["elo"]) / 400)))
        for t, d, won, own, other in [(home, delta, win, hp, ap), (away, -delta, ~win, ap, hp)]:
            self.elo[r, t] += d
            self.games[r, t] += 1
            self.wins[r, t] += won
            self.pts[r, t] += own
            self.opp[r, t] += other
            self.poss[r, t] += poss
            self.last_day[r, t] = day
            for name, v in [("win", won), ("teamScore", own), ("opponentScore", other)]:
                x = self.last5[name][r, t]
                x[:, 1:] = x[:, :-1].copy()
                x[:, 0] = v
                self.last5[name][r, t] = x
        return win


def _elo_after(tg, k, home_adv, carry):
    """Every team's Elo after the last game (elo_table gives values BEFORE each game)."""
    cur = tg[tg["season_start"] == tg["season_start"].max()]
    teams = sorted(cur["teamId"].unique())
    extra = [{"gameId": -(i // 2 + 1), "gameDay": cur["gameDay"].max() + pd.Timedelta(days=1),
              "season_start": cur["season_start"].iloc[0], "win": np.nan, "teamId": t,
              "opponentTeamId": teams[i ^ 1], "home": i % 2} for i, t in enumerate(teams)]
    e = maf.elo_table(pd.concat([tg, pd.DataFrame(extra)], ignore_index=True), k, home_adv, carry)
    e = e[e["gameId"] < 0].set_index("gameId")
    return {x["teamId"]: e.loc[x["gameId"], "elo_home" if x["home"] else "elo_away"] for x in extra}


# ------------------------------------------------------------------ regular season
def head_to_head(games):
    """30x30 matrix: wins of the row team over the column team. games: home, away (columns), home_win."""
    m = np.zeros((30, 30))
    for h, a, w in games:
        m[(h, a) if w else (a, h)] += 1
    return m


def play_regular(s, played, schedule):
    """played: finished games [(home col, away col, home_win)]; schedule: [(day, home col, away col)].
    Returns head-to-head wins (n, 30, 30); its row sums are the standings."""
    H = np.repeat(head_to_head(played)[None], s.n, axis=0)
    r = np.arange(s.n)
    for day, h, a in schedule:
        win = s.play(h, a, day)
        H[r, h, a] += win
        H[r, a, h] += ~win
    return H


def rank(H, rng):
    """Seed (1-15) of every team in its conference. Ties: head-to-head among the tied
    teams, then conference record, then a draw (NBA's division rule is left out)."""
    wins, seed = H.sum(2), np.zeros(H.shape[:2], int)
    pct = wins / np.maximum(wins + H.sum(1), 1)
    for c in CONFS.values():
        h = H[:, c][:, :, c]
        tied = np.isclose(pct[:, c, None], pct[:, None, c])
        w, l = (h * tied).sum(2), (h * tied).sum(1)
        h2h = np.where(w + l > 0, w / np.maximum(w + l, 1), .5)
        conf = h.sum(2) / np.maximum(h.sum(2) + h.sum(1), 1)
        order = np.lexsort((rng.random(h2h.shape), conf.round(6), h2h.round(6), pct[:, c].round(9)), axis=1)[:, ::-1]
        np.put_along_axis(seed, c[order], np.arange(1, 16)[None], axis=1)
    return seed


# ------------------------------------------------------------------ play-in and playoffs
def series(s, high, low, start):
    """Best of 7, a game every second day. Returns (high wins, low wins)."""
    hw, lw = np.zeros(s.n, int), np.zeros(s.n, int)
    for g in range(7):
        r = np.flatnonzero((hw < 4) & (lw < 4))
        if not len(r):
            break
        x, y = (high[r], low[r]) if HOSTS[g] else (low[r], high[r])
        won = s.play(x, y, start + 2 * g, r) == bool(HOSTS[g])
        hw[r] += won
        lw[r] += ~won
    return hw, lw


def postseason(s, seed, wins, end_day, favourites=False):
    """Play-in, playoffs and final. favourites=True: the more likely winner always goes
    through, which gives one single 'most likely' bracket.
    Returns stage reached (n, 30) and the list of matchups."""
    n, r = s.n, np.arange(s.n)
    stage, log = np.zeros((n, 30), int), []

    def decide(high_won):
        return np.full(n, high_won.mean() >= .5) if favourites else high_won

    def note(name, conf, high, low, high_won, through, hw=None, lw=None):
        log.append(dict(round=name, conf=conf, high=high, low=low, won=high_won, through=through, hw=hw, lw=lw))
        return np.where(through, high, low), np.where(through, low, high)

    def game(name, conf, home, away, day):
        w = s.play(home, away, day)
        return note(name, conf, home, away, w, decide(w))

    def best_of_7(name, conf, a, b, better, day):
        high, low = np.where(better, a, b), np.where(better, b, a)
        hw, lw = series(s, high, low, day)
        return note(name, conf, high, low, hw > lw, decide(hw > lw), hw, lw)[0]

    champs = {}
    for conf, c in CONFS.items():
        at = np.zeros((n, 16), int)
        np.put_along_axis(at, seed[:, c], np.repeat(c[None], n, axis=0), axis=1)     # at[:, k] = team seeded k
        seven, lost = game("Play-in", conf, at[:, 7], at[:, 8], end_day + 2)
        won, _ = game("Play-in", conf, at[:, 9], at[:, 10], end_day + 3)
        eight, _ = game("Play-in", conf, lost, won, end_day + 5)
        for k in range(7, 11):
            stage[r, at[:, k]] = 1
        sd = seed.copy()
        sd[r, seven], sd[r, eight] = 7, 8
        t = [at[:, 1], eight, at[:, 4], at[:, 5], at[:, 3], at[:, 6], at[:, 2], seven]
        for rnd, name in enumerate(["1. tur", "Yarı final", "Konferans finali"]):
            for x in t:
                stage[r, x] = 2 + rnd
            t = [best_of_7(name, conf, a, b, sd[r, a] < sd[r, b], end_day + 7 + 16 * rnd)
                 for a, b in zip(t[::2], t[1::2])]
        champs[conf] = t[0]
        stage[r, t[0]] = 5
    e, w = champs["Doğu"], champs["Batı"]
    better = wins[r, e] + s.rng.random(n) - .5 > wins[r, w]
    stage[r, best_of_7("Final", "Final", e, w, better, end_day + 7 + 16 * 3 + 2)] = 6
    return stage, log


# ------------------------------------------------------------------ whole season
def to_day(ts):
    return pd.Timestamp(ts).normalize().value // 86_400_000_000_000


def season_games(team_box, schedule):
    """Finished and remaining games of the current season from the app tables."""
    now = team_box[(team_box["season"] == team_box["season"].max()) & (team_box["home"] == 1)]
    played = [(COL[h], COL[a], w == 1) for h, a, w in zip(now["teamId"], now["opponentTeamId"], now["win"])]
    left = schedule.sort_values(["date", "gameId"])
    return played, [(to_day(d), COL[h], COL[a]) for d, h, a in zip(left["date"], left["homeTeamId"], left["awayTeamId"])]


def rest_of_season(start, played, schedule):
    """Plays `start` to the final. Returns wins, seeds, stage, matchups and the state before the play-in."""
    from copy import deepcopy
    H = play_regular(start, played, schedule)
    wins, seed = H.sum(2), rank(H, start.rng)
    before = deepcopy(start)
    stage, log = postseason(start, seed, wins, schedule[-1][0])
    return wins, seed, stage, log, before


def likely_bracket(before, order_wins, end_day):
    """One bracket: seeds from the expected wins, the more likely winner always goes through."""
    seed = np.zeros(30, int)
    for c in CONFS.values():
        seed[c[np.argsort(-order_wins[c], kind="stable")]] = np.arange(1, 16)
    n = before.n
    return seed, postseason(before, np.repeat(seed[None], n, 0), np.repeat(order_wins[None], n, 0), end_day, True)[1]


def bracket_table(log, seed):
    """Matchups as a table; for many simulations with the winner's probability and average score."""
    rows = []
    for m in log:
        high, low, top = m["high"][0], m["low"][0], bool(m["through"][0])
        p = m["won"].mean()
        row = dict(round=m["round"], conf=m["conf"], high=int(TEAMS[high]), low=int(TEAMS[low]), high_seed=int(seed[high]),
                   low_seed=int(seed[low]), high_won=top, prob=float(p if top else 1 - p), high_wins=None, low_wins=None)
        if m["hw"] is not None:
            mine = m["won"] == top
            loser = round((m["lw"] if top else m["hw"])[mine].mean())
            row.update(high_wins=4 if top else int(loser), low_wins=int(loser) if top else 4)
        rows.append(row)
    return pd.DataFrame(rows)
