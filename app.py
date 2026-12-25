"""NBA analytics demo.   Run:  streamlit run app.py"""
import base64
import re
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
import app_core as core
from i18n import T, fmt, init_language, language_picker, percent

st.set_page_config(
    page_title="NBA Analytics",
    page_icon="🏀",
    layout="centered",
    initial_sidebar_state="expanded",
)
init_language()

# ------------------------------------------------------------------ Palette
RED, WHITE, MUTED, GRID = "#C9082A", "#E2E8F0", "#94A3B8", "#1E293B"
BLUE, ORANGE, AQUA = "#3B82F6", "#EA580C", "#00A888"

# ------------------------------------------------------------------ Custom CSS
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Ana atmosferik mavi -> koyu lacivert -> kırmızı arka plan */
.stApp {
    background:
        radial-gradient(circle at 0% 42%, rgba(23, 64, 139, 0.45) 0%, rgba(11, 17, 32, 0) 46%),
        radial-gradient(circle at 100% 48%, rgba(140, 20, 42, 0.42) 0%, rgba(11, 17, 32, 0) 44%),
        #0B1120 !important;
    color: #F8FAFC;
}

/* Üst boşluk ve içerik genişliği */
.block-container {
    padding-top: 1.6rem !important;
    max-width: 1260px;
}

section[data-testid="stSidebar"] {
    background: transparent !important;
    border-right: none !important;
}
section[data-testid="stSidebar"] > div {
    padding: 1rem 0.75rem 1rem 1rem;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 6px 14px 6px;
    margin-bottom: 6px;
}
.brand-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 1.18rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    color: #FFFFFF;
    line-height: 1.1;
}
.brand-sub {
    font-size: 0.65rem;
    color: #94A3B8;
    letter-spacing: 0.06em;
    margin-top: 3px;
}

/* Hareketli basketbol topu */
.bball-wrap {
    display: inline-flex;
    align-items: flex-end;
    justify-content: center;
    height: 36px;
    width: 28px;
}
.bball {
    font-size: 22px;
    line-height: 1;
    display: inline-block;
    animation: bounce-spin 1.1s infinite ease-in-out;
    transform-origin: center bottom;
    filter: drop-shadow(0 0 6px rgba(234, 88, 12, 0.55));
}
@keyframes bounce-spin {
    0%, 100% {
        transform: translateY(0px) rotate(0deg) scaleY(0.92);
    }
    50% {
        transform: translateY(-14px) rotate(180deg) scaleY(1);
    }
}

/* Sidebar Cam Menü Kartı (st.button tabanlı) */
section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, rgba(16, 26, 48, 0.78) 0%, rgba(10, 16, 30, 0.88) 100%) !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 22px !important;
    padding: 18px 12px !important;
}

section[data-testid="stSidebar"] .stButton button,
section[data-testid="stSidebar"] button[kind="secondary"],
section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    display: flex !important;
    width: 100% !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    border-radius: 14px !important;
    padding: 12px 16px !important;
    font-size: 0.94rem !important;
}

section[data-testid="stSidebar"] .stButton button > div,
section[data-testid="stSidebar"] .stButton button [data-testid="stMarkdownContainer"] {
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    flex: 1 1 auto !important;
    width: 100% !important;
    text-align: left !important;
    margin: 0 !important;
}

section[data-testid="stSidebar"] .stButton button p {
    width: 100% !important;
    text-align: left !important;
    margin: 0 !important;
}

section[data-testid="stSidebar"] button[kind="secondary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #E2E8F0 !important;
    font-weight: 500 !important;
    transition: background 0.16s ease, border-color 0.16s ease;
}

section[data-testid="stSidebar"] button[kind="secondary"]:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
    background: rgba(255, 255, 255, 0.04) !important;
}

section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    position: relative !important;
    background: radial-gradient(circle at 18% 50%, rgba(201, 8, 42, 0.30) 0%, rgba(28, 18, 34, 0.72) 72%) !important;
    border: 1px solid rgba(201, 8, 42, 0.36) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: inset 4px 0 0 #C9082A !important;
}
/* Cam Efektli Kartlar (Panels) */
.panel {
    background: rgba(17, 28, 51, 0.72);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
}

.panel-hero {
    background: linear-gradient(304deg, rgb(14, 27, 54) 0%, rgb(14, 27, 55) 50%, #f83a4b 100%);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px;
    padding: 24px 28px;
    margin: 10px 0 20px 0;
}

.score {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 18px;
    text-align: center;
}
.score .t { font-size: 1.2rem; font-weight: 700; color: #c4c4c4; }
.score .t .team-logo { display: block; margin: 0 auto 8px; }
.team-logo { vertical-align: middle; object-fit: contain; filter: drop-shadow(0 0 1.5px rgba(255,255,255,.45)); }
.team-name { display: inline-flex; align-items: center; gap: 8px; }
.score .vs { font-size: 1rem; font-weight: 800; color: #CBD5E1; letter-spacing: 0.12em; margin-bottom: 4px; }
.score .s { font-size: 2.3rem; font-weight: 800; white-space: nowrap; color: #FFFFFF; letter-spacing: 0.02em; }
.muted { color: #c4c4c4; font-size: 0.84rem; opacity: 0.85; }

.prob {
    display: flex;
    gap: 3px;
    height: 12px;
    border-radius: 99px;
    overflow: hidden;
    margin: 14px 0 8px;
    background: rgba(11, 17, 32, 0.6);
}

/* Karşılaştırma Barları */
.stat { margin: 0 0 14px; }
.stat .top {
    display: flex;
    justify-content: space-between;
    font-weight: 600;
    font-size: 0.88rem;
    margin-bottom: 6px;
    color: #F8FAFC;
}
.stat .top span:nth-child(2) { font-weight: 500; color: #CBD5E1; text-align: center; }
.stat .bars { display: flex; gap: 3px; }
.stat .half {
    flex: 1;
    height: 8px;
    background: rgba(11, 17, 32, 0.65);
    display: flex;
    border-radius: 3px;
    overflow: hidden;
}
.stat .half:first-child { justify-content: flex-end; }

/* Son 5 Maç Satırları */
.form { display: flex; align-items: center; gap: 10px; padding: 6px 0; font-size: 0.88rem; color: #E2E8F0; }
.chip {
    width: 22px; height: 22px; border-radius: 5px;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.76rem; flex: none; color: #fff;
}

/* Puan Durumu & Playoff Bracket */
.st { width: 100%; border-collapse: collapse; font-size: 0.86rem; border: 0 !important; }
.st th { color: #94A3B8; font-weight: 500; }
.st td, .st th { padding: 6px 7px; text-align: right; border: 0 !important; border-bottom: 1px solid rgba(148, 163, 184, 0.12) !important; white-space: nowrap; }
.st td:nth-child(2), .st th:nth-child(2) { text-align: left; width: 99%; white-space: normal; }
.st tr.cut td { border-bottom: 2px solid #475569 !important; }
.zone { display: inline-block; width: 4px; height: 15px; border-radius: 2px; margin-right: 7px; vertical-align: -2px; }

.bracket { display: flex; gap: 10px; overflow-x: auto; padding-bottom: 8px; }
.bracket .col { flex: 1 0 128px; display: flex; flex-direction: column; justify-content: space-around; gap: 10px; }
.bracket .games { flex: 1; display: flex; flex-direction: column; justify-content: space-around; gap: 10px; }
.bracket .h { color: #94A3B8; font-size: 0.8rem; text-align: center; }
.m { background: rgba(17, 28, 51, 0.78); border: 1px solid rgba(148, 163, 184, 0.12); border-radius: 8px; padding: 7px 9px; font-size: 0.84rem; }
.m .r { display: flex; gap: 7px; padding: 2px 0; color: #94A3B8; }
.m .r.w { color: #fff; font-weight: 700; }
.m .r .sd { width: 16px; text-align: right; font-weight: 400; color: #64748B; }
.m .r .sc { margin-left: auto; }
.m .p { font-size: 0.76rem; color: #94A3B8; padding-top: 3px; border-top: 1px solid rgba(148, 163, 184, 0.12); margin-top: 3px; }
.m.final { outline: 2px solid #C9082A; }

.q { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
.q th { color: #94A3B8; font-weight: 500; }
.q td, .q th { padding: 5px 8px; text-align: center; border-bottom: 1px solid rgba(148, 163, 184, 0.12); }
.q td:first-child, .q th:first-child { text-align: left; }

@media(max-width:640px) {
    .score { gap: 8px; }
    .score .t { font-size: 0.95rem; min-width: 0; }
    .score .s { font-size: 1.5rem; }
    .panel, .panel-hero { padding: 14px; }
}
header[data-testid="stHeader"] {
    background: transparent !important;
}
.st-emotion-cache-8u0544 {
    background-color: rgb(14, 27, 55) !important;
    background: rgb(14, 27, 55) !important;
}


[data-testid="stMetricDelta"] {
    display: inline-flex !important;
    align-items: center !important;
    gap: 5px;
    border-radius: 999px !important;
    padding: 4px 11px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    line-height: 1.2 !important;
    margin-top: 6px !important;
}

[data-testid="stMetricDelta"]:has(svg[data-testid="stMetricDeltaIcon-Down"]),
[data-testid="stMetricDelta"][aria-label*="down" i] {
    background: rgba(239, 68, 68, 0.14) !important;
    color: #FCA5A5 !important;
    border: 1px solid rgba(239, 68, 68, 0.28) !important;
}

/* Pozitif değişim */
[data-testid="stMetricDelta"]:has(svg[data-testid="stMetricDeltaIcon-Up"]),
[data-testid="stMetricDelta"][aria-label*="up" i] {
    background: rgba(16, 185, 129, 0.14) !important;
    color: #6EE7B7 !important;
    border: 1px solid rgba(16, 185, 129, 0.28) !important;
}

/* delta_color="off" kullanıldığında metin üzerinden ayırma */
[data-testid="stMetricDelta"] > div {
    color: inherit !important;
}

/* Sunum için sade not / özet kutusu */
.note-box {
    margin-top: 10px;
    padding: 10px 14px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.62);
    border-left: 3px solid #3B82F6;
    color: #E2E8F0;
    font-size: 0.88rem;
}

@media (max-width: 768px) {
    /* Ana menü arka planı (istediğin rengi burada değiştir) */
    section[data-testid="stSidebar"] {
        background: #0B1120 !important;
        background-color: #0B1120 !important;
    }

    /* İç katmanlar rengi ezmesin veya iz yapmasın diye şeffaf bırak */
    section[data-testid="stSidebar"] > div,
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
        background: transparent !important;
        background-color: transparent !important;
    }
}

/* Menü ikonları: sabit genişlik + ayarlanabilir boşluk */
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button p {
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    text-align: left !important;
    margin: 0 !important;
}


section[data-testid="stSidebar"] div[class*="st-key-nav_"] button {
    display: flex !important;
    width: 100% !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
}

section[data-testid="stSidebar"] div[class*="st-key-nav_"] button > div,
section[data-testid="stSidebar"] div[class*="st-key-nav_"] button [data-testid="stMarkdownContainer"] {
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    flex: 1 1 auto !important;
    width: 100% !important;
    text-align: left !important;
    margin: 0 !important;
}

section[data-testid="stSidebar"] div[class*="st-key-nav_"] button p {
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    text-align: left !important;
    margin: 0 !important;
}

section[data-testid="stSidebar"] div[class*="st-key-nav_"] button p::before {
    display: inline-block !important;
    width: 20px !important;
    margin-right: 12px !important; /* İkon ile başlık arası boşluk */
    text-align: center !important;
    flex-shrink: 0 !important;
    line-height: 1 !important;
}

</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def num(v, d=1, sign=False):
    return f"{v:{'+' if sign else ''}.{d}f}".replace(".", fmt("decimal"))


def pct(v, d=1):
    return percent(num(100 * v, d))


def pct_axis():
    """Tick labels with the percent sign on the side the language puts it."""
    before, after = percent("|").split("|")
    return dict(tickprefix=before, ticksuffix=after)


def day(d, year=False):
    d = pd.Timestamp(d)
    return f"{fmt('day').format(d.day)} {fmt('months')[d.month - 1]}" + (f" {d.year}" if year else "")


def label(s):
    return f"{int(s)}-{(int(s) + 1) % 100:02d}"


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def stat_bars(rows):
    """rows: (name, left value, right value, left text, right text, lower_is_better)."""
    out = []
    for name, l, r, lt, rt, low in rows:
        l, r = (0 if pd.isna(v) else float(v) for v in (l, r))
        total = l + r
        lw, rw = (100 * l / total, 100 * r / total) if total else (0, 0)
        lead = 0 if l == r else (1 if (l > r) != low else -1)
        lc, rc = (ORANGE if lead == 1 else WHITE), (ORANGE if lead == -1 else WHITE)
        out.append(
            f'<div class="stat"><div class="top"><span>{lt}</span><span>{escape(name)}</span><span>{rt}</span></div>'
            f'<div class="bars"><div class="half"><div style="width:{lw:.1f}%;background:{lc}"></div></div>'
            f'<div class="half"><div style="width:{rw:.1f}%;background:{rc}"></div></div></div></div>'
        )
    html('<div class="panel">' + "".join(out) + "</div>")


def style(fig, height=320, legend=False, **layout):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=30 if legend else 12, b=8),
        showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0", size=13, family="Inter, sans-serif"),
        legend=dict(orientation="h", y=1.12, x=0),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#fff"),
        separators=fmt("decimal") + fmt("thousands"),
        **layout,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def plot(fig, key):
    st.plotly_chart(fig, key=key, use_container_width=True, config={"displayModeBar": False})


def insight(number, meaning=None, advice=None):
    st.caption(f" {number}")
    #html(f'<div class="note-box"><strong style="color:#F8FAFC;">Sayı:</strong> {escape(number)}</div>')


# ------------------------------------------------------------------ 1. match winner
OLD_NAMES = {1610612760: "eski Seattle", 1610612751: "eski New Jersey", 1610612763: "eski Vancouver", 1610612766: "eski Bobcats"}


def pick_team(col, title, key, default):
    """Team and season selectors; returns (teamId, season_start)."""
    c1, c2 = col.columns([1.9, 1])
    team = c1.selectbox(title, core.TEAM_IDS, index=core.TEAM_IDS.index(default), key=key,
                        format_func=lambda t: core.team_name(t) + (f" ({T(OLD_NAMES[t])})" if t in OLD_NAMES else ""))
    return team, c2.selectbox(T("Sezon"), core.seasons_of(team), format_func=label, key=f"{key}_season_{team}")


def season_logo(team, season, size):
    """Today's logo, or the short code when the team had another name that season."""
    if core.season_name(team, season) == core.team_name(team):
        return core.logo(team, size)
    return (f'<span class="team-logo" style="display:{"flex" if size > 40 else "inline-flex"};align-items:center;justify-content:center;width:{size}px;'
            f'height:{size}px;border-radius:50%;border:1px solid {MUTED};color:{WHITE};font-weight:700;font-size:{max(size * .3, 7):.0f}px">'
            f'{core.season_code(team, season)}</span>')


def season_story(t):
    s = f"{T('Normal sezon')} {t['reg_w']:.0f}-{t['reg_l']:.0f}"
    if t["po_w"] + t["po_l"] > 0:
        s += f" · {T('Playoff')} {t['po_w']:.0f}-{t['po_l']:.0f}"
    return s + {"champion": " · 🏆 " + T("Şampiyon"), "finalist": " · " + T("Finalist")}.get(t["final"], "")


@st.fragment
def tab_winner():
    sched = core.table("schedule")
    now = int(core.team_seasons().index.get_level_values("season_start").max())
    hs = as_ = now
    top_l, top_r = st.columns([1, 1.3], gap="large")
    with top_l:
        mode = st.segmented_control(
            T("Maç seçimi"),
            ["Fikstürden", "Serbest eşleşme"],
            format_func=T,
            default="Fikstürden",
            key="a_mode",
        )
    if mode != "Serbest eşleşme" and len(sched):
        s = sched.head(120).reset_index(drop=True)
        with top_r:
            i = st.selectbox(
                T("Maç (ev sahibi – deplasman)"),
                s.index,
                key="a_game",
                format_func=lambda i: f"{day(s.date[i])} · {core.team_name(s.homeTeamId[i])} – {core.team_name(s.awayTeamId[i])}",
            )
        home, away, date = int(s.homeTeamId[i]), int(s.awayTeamId[i]), s.date[i].normalize()
    else:
        c1, c2 = st.columns(2, gap="large")
        home, hs = pick_team(c1, T("Ev sahibi"), "a_home", 1610612747)
        away, as_ = pick_team(c2, T("Deplasman"), "a_away", 1610612750)
        if (home, hs) == (away, as_):
            st.warning(T("Aynı takımın aynı sezonunu kendisiyle eşleştiremezsin. Farklı bir takım ya da sezon seç."))
            return
        if hs == as_ == now:
            first = core.table("team_state_a")["last_game"].max() + pd.Timedelta(days=1)
            date = pd.Timestamp(st.columns([1, 3])[0].date_input(T("Tarih"), first, min_value=first, format=fmt("date_input"), key="a_date"))

    history = not hs == as_ == now            # at least one team from a past season
    if history:
        r = core.predict_seasons((home, hs), (away, as_))
        H, A = (f"{label(y)} {core.season_name(t, y)}" for t, y in [(home, hs), (away, as_)])
        sub_h, sub_a = season_story(r["home"]), season_story(r["away"])
        when = T("Farklı sezonlardan varsayımsal maç") if hs != as_ else T("{season} sezon performansına göre", season=label(hs))
    else:
        r = core.predict_game(home, away, date)
        H, A = core.team_name(home), core.team_name(away)
        sub_h = sub_a = ""
        when = day(date, True)
    note = T("Kazanma olasılığı · {when} · Yalnızca Elo'ya göre ev sahibi {p}", when=when, p=pct(r["elo"], 0))
    html(
        f'<div class="panel-hero">'
        f'<div class="score">'
        f'  <div class="t">{season_logo(home, hs, 64)}{H}<div class="muted">{T("Ev sahibi")}</div><div class="muted">{sub_h}</div></div>'
        f'  <div><div class="vs">VS</div><div class="s">{pct(r["p"], 0)} – {pct(1 - r["p"], 0)}</div></div>'
        f'  <div class="t">{season_logo(away, as_, 64)}{A}<div class="muted">{T("Deplasman")}</div><div class="muted">{sub_a}</div></div>'
        f'</div>'
        f'<div class="prob">'
        f'  <div style="width:{100 * r["p"]:.1f}%;background:rgb(222 218 218)"></div>'
        f'  <div style="flex:1;background:rgb(198 32 32)"></div>'
        f'</div>'
        f'<div class="muted">{note}</div>'
        f'</div>'
    )

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown(f"**{T('Tahmini ne etkiledi? (SHAP)')}**")
        f = sorted(r["factors"].items(), key=lambda kv: abs(kv[1]))
        v = [100 * x for _, x in f]
        fig = go.Figure(go.Bar(
            x=v,
            y=[T(k) for k, _ in f],
            orientation="h",
            width=.55,
            marker=dict(color=[BLUE if x >= 0 else ORANGE for x in v], cornerradius=4),
            text=[num(x, 1, True) for x in v],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: " + T("{x} puan", x="%{x:+.1f}") + "<extra></extra>",
        ))
        m = max(map(abs, v)) * 1.35 + .5
        fig.add_vline(x=0, line_color=MUTED, line_width=1)
        plot(style(fig, 290, xaxis=dict(range=[-m, m], title=T("Ev sahibinin olasılığına etkisi (yüzde puan)"))), "a_shap")
        st.caption(
            T("Başlangıç: eşit güçte ve eşit dinlenmiş iki takımda ev sahibi {base} kazanır. "
              "Etkiler eklenince {p} olur. Mavi ev sahibinin, turuncu deplasmanın lehine.", base=pct(r["base"]), p=pct(r["p"]))
        )
    with right:
        st.markdown(f"**{T('Sezonun son 5 maçı') if history else T('Son 5 maç')}**")
        for t, y, n in [(home, hs, H), (away, as_, A)]:
            g = core.last_games(t, y)
            rows = "".join(
                f'<div class="form"><span class="chip" style="background:{"#15803D" if w.win else "#9F1239"}">{T("G") if w.win else T("M")}</span>'
                f'<span>{int(w.teamScore)}–{int(w.opponentScore)}</span><span class="team-name" style="gap:6px">{season_logo(w.opponentTeamId, y, 18)}{core.season_code(w.opponentTeamId, y)} {T("(ev)") if w.home else T("(dep)")}</span>'
                f'<span class="muted" style="margin-left:auto">{day(w.gameDate, y != now)}</span></div>'
                for w in g.itertuples()
            )
            html(f'<div class="panel" style="padding:12px 16px"><b class="team-name">{season_logo(t, y, 28)}{n}</b>{rows}</div>')
        if history:
            st.caption(T("Bu maçlar bilgi amaçlı. Tahmin, sezonun geneline dayanır."))

    st.markdown(f"**{T('Takım karşılaştırması')}** · " + T("{home} (sol), {away} (sağ)", home=H, away=A))
    h, a = r["home"], r["away"]
    if history:
        def index(name, c, lg, low):
            x, z = 100 * h[c] / h[lg], 100 * a[c] / a[lg]
            return name, x, z, num(x), num(z), low
        stat_bars([
            ("Elo", h["elo"], a["elo"], num(h["elo"], 0), num(a["elo"], 0), False),
            (T("Galibiyet yüzdesi"), h["win_pct"], a["win_pct"], pct(h["win_pct"]), pct(a["win_pct"]), False),
            index(T("Hücum verimliliği (lig ortalaması = 100)"), "off_rtg", "lg_rtg", False),
            index(T("Savunma verimliliği (lig ortalaması = 100, düşük iyi)"), "def_rtg", "lg_rtg", True),
            index(T("Attığı sayı (lig ortalaması = 100)"), "pts", "lg_pts", False),
            index(T("Yediği sayı (lig ortalaması = 100, düşük iyi)"), "opp", "lg_pts", True),
        ])
        st.caption(
            T("Turuncu: o istatistikte önde olan takım. Ham sayı ortalamaları {h} ve {a}; lig ortalamaları o sezonlarda {lh} ve {la}. "
              "Her takım kendi sezonunun lig ortalamasına göre ölçülür. Bu, takımların kendi rakiplerine ne kadar üstün olduğunu karşılaştırır; "
              "dönemler arasında oyunun ne kadar geliştiğini ölçmez. Gerçekte oynanmadığı için sonucu doğrulanamaz.",
              h=num(h["pts"]), a=num(a["pts"]), lh=num(h["lg_pts"]), la=num(a["lg_pts"]))
        )
        if 1999 in (hs, as_):
            st.caption(T("1999-00 sezonunun ayrıntılı istatistikleri Ocak 2000'de başlıyor."))
        return
    stat_bars([
        ("Elo", h["elo"], a["elo"], num(h["elo"], 0), num(a["elo"], 0), False),
        (T("Galibiyet yüzdesi"), h["win_pct"], a["win_pct"], pct(h["win_pct"]), pct(a["win_pct"]), False),
        (T("Hücum verimliliği (100 pozisyonda sayı)"), h["off_rtg"], a["off_rtg"], num(h["off_rtg"]), num(a["off_rtg"]), False),
        (T("Savunma verimliliği (100 pozisyonda yenen)"), h["def_rtg"], a["def_rtg"], num(h["def_rtg"]), num(a["def_rtg"]), True),
        (T("Son 5 maç sayı ortalaması"), h["avg_points_last5"], a["avg_points_last5"], num(h["avg_points_last5"]), num(a["avg_points_last5"]), False),
        (T("Son 5 maç yenen sayı"), h["avg_points_allowed"], a["avg_points_allowed"], num(h["avg_points_allowed"]), num(a["avg_points_allowed"]), True),
    ])
    mt = core.model_a()["metrics_test"]
    st.caption(
        T("Turuncu: o istatistikte önde olan takım. Sezon değerleri, ilk maçlarda geçen sezonla harmanlanır. "
          "Modelin 2023-24 ve sonrasındaki doğruluğu: {acc}. Sakatlıkları görmez.", acc=pct(mt["accuracy"]))
    )


# ------------------------------------------------------------------ 2. player
DEFAULT_PLAYER = 1630578  # Alperen Sengun
STATS = {"Sayı": ("points", "pts"), "Ribaund": ("reboundsTotal", "reb"), "Asist": ("assists", "ast")}


@st.fragment
def tab_player():
    st.subheader(T("Oyuncunun sıradaki maçı"))
    ps = core.table("player_state_b").sort_values("pts_season", ascending=False).set_index("personId")
    names = ps["name"] + " · " + ps["playerteamId"].map(core.code)
    c1, c2, c3 = st.columns([2, 2, 1])
    ids = list(ps.index)
    pid = c1.selectbox(T("Oyuncu"), ids, index=ids.index(DEFAULT_PLAYER) if DEFAULT_PLAYER in ids else 0,
                       format_func=names.get, key="b_player")
    me = ps.loc[pid]
    team = int(me["playerteamId"])
    nxt = core.next_game(team)
    opps = [t for t in core.TEAM_IDS if t != team]
    at_home = True if nxt is None else nxt.homeTeamId == team
    opp0 = opps[0] if nxt is None else int(nxt.awayTeamId if at_home else nxt.homeTeamId)
    opp = c2.selectbox(T("Rakip (varsayılan: fikstürdeki sıradaki)"), opps, index=opps.index(opp0),
                       format_func=core.team_name, key=f"b_opp_{team}")
    first = core.table("team_state_a")["last_game"].max() + pd.Timedelta(days=1)
    date = c3.date_input(T("Tarih"), first if nxt is None else nxt.date, min_value=first, format=fmt("date_input"), key=f"b_date_{team}")
    c1, c2, c3 = st.columns([1, 1, 3])
    home = c1.toggle(T("Ev sahibi"), bool(at_home), key=f"b_home_{team}")
    starter = c2.toggle(T("İlk beşte"), bool(me["starter_now"]), key=f"b_start_{pid}")
    mates = ps[(ps["playerteamId"] == team) & (ps.index != pid)]
    out = c3.multiselect(
        T("Oynamayacak takım arkadaşları"), list(mates.index), format_func=ps["name"].get,
        key=f"b_out_{pid}", placeholder=T("Eksik yok"),
        default=list(mates.index[(mates["games_missed"] >= 2) & (mates["rot_pts"] > 0)]),
        help=T("Varsayılan: takımının son 2 maçında oynamayan rotasyon oyuncuları (15+ dakika)."),
    )
    if me["games_missed"] >= 2:
        st.warning(T("{name} takımının son {n} maçında oynamadı. Tahmin, oynayacağı varsayımıyla.", name=me["name"], n=int(me["games_missed"])))
    p = core.predict_player(pid, opp, home, pd.Timestamp(date), out, starter)
    mae, cover = {t: core.mae_for(t, v) for t, v in p.items()}, core.band_b()
    for col, (tr, (c, s)) in zip(st.columns(3), STATS.items()):
        with col.container(border=True):
            st.metric(T("{stat} tahmini", stat=T(tr)), num(p[c]), T("{x} sezon ortalamasına göre", x=num(p[c] - me[f"{s}_season"], 1, True)), delta_color="off")
            st.markdown(f"{T('Aralık')}: **{num(max(p[c] - mae[c], 0))} – {num(p[c] + mae[c])}**")
    st.caption(
        T("Aralık = tahmin ± MAE (modelin benzer düzeydeki tahminlerde yaptığı ortalama hata). Test maçlarında gerçek değer bu aralığa "
          "sayıda {pts}, ribaundda {reb}, asistte {ast} oranında girdi.",
          **{k: pct(cover[c]["within"], 0) for c, k in STATS.values()})
    )

    g = core.table("player_recent")
    g = g[g["personId"] == pid].tail(10)
    st.markdown(f"**{T('Son {n} maç ve tahmin', n=len(g))}**")
    tr = st.segmented_control(T("İstatistik"), list(STATS), format_func=T, default="Sayı", key="b_stat", label_visibility="collapsed") or "Sayı"
    c, s = STATS[tr]
    x = [f"{day(r.gameDateTimeEst)}<br>{'' if r.home else '@'}{core.code(r.opponentteamId)}" for r in g.itertuples()]
    y = g[c].astype(float).tolist()
    nx = f"{day(date)}<br>{'' if home else '@'}{core.code(opp)}"
    if nx in x:
        nx += " "
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="lines+markers", name=T("Gerçekleşen"), line=dict(color=BLUE, width=2), marker=dict(size=8),
                    hovertemplate="%{x}<br>" + T(tr) + ": %{y:.0f}<extra></extra>")
    fig.add_scatter(x=[nx], y=[p[c]], mode="markers+text", name=T("Tahmin (± MAE)"), marker=dict(color=ORANGE, size=12, symbol="diamond"),
                    text=[num(p[c])], textposition="middle right", cliponaxis=False,
                    error_y=dict(type="data", array=[mae[c]], arrayminus=[min(mae[c], p[c])], color=ORANGE, thickness=2, width=8),
                    hovertemplate=T("Tahmin") + ": %{y:.1f}<extra></extra>")
    fig.add_hline(y=float(me[f"{s}_season"]), line=dict(color=MUTED, width=1, dash="dot"),
                  annotation_text=T("Sezon ort. {x}", x=num(me[f"{s}_season"])), annotation_position="top left", annotation_font_color=MUTED)
    plot(style(fig, 360, True, xaxis=dict(type="category"), yaxis=dict(rangemode="tozero")), "b_trend")
    with st.expander(T("Son maçların tablosu")):
        box_table(g.iloc[::-1], by_game=True)


# ------------------------------------------------------------------ 3. teams
FIRST_SEASON = 2000  # 2000-01
ERAS = {"Tüm dönemler": (FIRST_SEASON, 2026), "2000'ler": (FIRST_SEASON, 2013), "Üçlük devrimi (2014+)": (2014, 2026)}
METRICS = {"Sayı ortalaması": ("pts", 1, ""), "Üçlük oranı (3PA / FGA)": ("three_rate", 100, "%"),
           "Tempo (pozisyon)": ("pace", 1, ""), "Ev sahibi galibiyeti": ("home_win", 100, "%")}
STYLE_COLORS = {"Tempo & Üçlük": BLUE, "Pota Altı": ORANGE, "Savunma Odaklı": AQUA}


@st.fragment
def tab_teams():
    st.subheader(T("Takım performansı ve dönemler"))
    e = core.table("eras").set_index("season_start")
    e = e[e.index >= FIRST_SEASON]
    c1, c2 = st.columns([1, 2])
    era = c1.selectbox(T("Dönem"), list(ERAS), format_func=T, key="c_era")
    lo, hi = c2.select_slider(T("Sezon aralığı"), list(e.index), value=(max(ERAS[era][0], e.index.min()), min(ERAS[era][1], e.index.max())),
                              format_func=label, key=f"c_range_{era}")
    d = e.loc[lo:hi]
    for col, (name, (c, k, u)) in zip(st.columns(4), METRICS.items()):
        v = d[c].dropna()
        unit = percent if u else str
        with col.container(border=True):
            if len(v):
                delta = f"{num(k * (v.iloc[-1] - v.iloc[0]), 1, True)}" if len(v) > 1 else None
                st.metric(T(name), unit(num(k * v.iloc[-1])), delta, delta_color="off")
            else:
                st.metric(T(name), "–", help=T("Bu dönem için veri yok."))
    m = st.segmented_control(T("Grafik"), list(METRICS), format_func=T, default="Sayı ortalaması", key="c_metric", label_visibility="collapsed") or "Sayı ortalaması"
    c, k, u = METRICS[m]
    unit = percent if u else str
    v = (k * d[c]).dropna()
    if v.empty:
        st.info(T("Bu istatistik seçilen dönemde tutulmuyordu."))
    else:
        fig = go.Figure(go.Scatter(
                    x=v.index,
                    y=v,
                    mode="lines" if len(v) > 1 else "markers",
                    line=dict(color=BLUE, width=2.5),
                    fill="tozeroy" if len(v) > 1 else None,
                    fillcolor="rgba(59, 130, 246, 0.12)",
                    customdata=[label(i) for i in v.index],
                    hovertemplate="%{customdata}: " + unit("%{y:.1f}") + "<extra></extra>",
                ))
        y_cfg = dict(range=[92, 117]) if c == "pts" else pct_axis() if u else {}
        plot(style(fig, 300, hovermode="x", yaxis=y_cfg), "c_trend")
        hi_s, lo_s = v.idxmax(), v.idxmin()
        text = {"pts": ("Skor tempo ve şut seçimiyle dalgalanıyor; tek yönlü bir artış yok.", "Farklı dönemleri ham sayıyla değil, sezon ortalamasına göre kıyasla."),
                "three_rate": ("Üçlük, yan silahtan hücumun ana parçasına dönüştü.", "Eski sezonlarla eğitilen modellerde üçlük oranını sezona göre ölçekle."),
                "pace": ("Oyunun hızı dönemlere göre belirgin değişiyor.", "Takımları kıyaslarken 100 pozisyon başına değerleri kullan."),
                "home_win": ("Saha avantajının büyüklüğü zamanla değişiyor.", "Tahmin modelinde saha avantajını güncel sezonlara göre ayarla.")}[c]
        html(
            f'<div class="note-box" style="display:inline-flex;flex-direction:column;gap:4px;width:fit-content;max-width:100%;">'
            f'<div><strong style="color:#F8FAFC;">{T("En yüksek")}:</strong> '
            f'<span style="color:#CBD5E1;">{unit(num(v.max()))} ({label(hi_s)})</span></div>'
            f'<div><strong style="color:#F8FAFC;">{T("En düşük")}:</strong> '
            f'<span style="color:#CBD5E1;">{unit(num(v.min()))} ({label(lo_s)})</span></div>'
            f'</div>'
        )
    st.divider()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(f"**{T('Art arda maç (back-to-back) etkisi')}**")
        r = core.table("rest")
        r = r[r["season_start"].between(lo, hi)]
        if r.empty:
            st.info(T("Dinlenme verisi 1999-00 sezonundan başlıyor."))
        else:
            t = r.groupby(["home", "rest"])[["games", "wins", "margin"]].sum()
            t["wr"], t["m"] = 100 * t["wins"] / t["games"], t["margin"] / t["games"]
            xs = [T(x) for x in ["Art arda", "1 gün", "2 gün", "3+ gün"]]
            fig = go.Figure()
            for h, n, col in [(1, T("Ev sahibi"), BLUE), (0, T("Deplasman"), ORANGE)]:
                q = t.loc[h].reindex([1, 2, 3, 4])
                fig.add_bar(x=xs, y=q["wr"], name=n, marker=dict(color=col, cornerradius=4), text=[pct(z / 100, 0) for z in q["wr"]],
                            textposition="outside", customdata=q["games"], hovertemplate=n + ", %{x}: " + percent("%{y:.1f}") + " (" + T("{x} maç", x="%{customdata:,}") + ")<extra></extra>")
            plot(style(fig, 300, True, bargap=.3, bargroupgap=.06, yaxis=dict(range=[0, 75], **pct_axis()), xaxis=dict(title=T("Maçlar arası dinlenme"))), "c_rest")
            b, o = {}, {}
            for h in (1, 0):
                b[h] = t.loc[(h, 1), "wr"]
                q = t.loc[h].drop(index=1).sum()
                o[h] = 100 * q["wins"] / q["games"]
            insight(T("Deplasmanda art arda maçta galibiyet {a}, dinlenince {b}. Ev sahibinde {c} ve {d}.",
                      a=pct(b[0] / 100), b=pct(o[0] / 100), c=pct(b[1] / 100), d=pct(o[1] / 100)),
                    "Dinlenmeden oynayan takımlar daha az kazanıyor." if b[0] < o[0] and b[1] < o[1] else "Bu dönemde etki net değil.",
                    "Art arda maçlarda as oyuncuların süresini planla; tahminde dinlenme farkını kullan.")
    with c2:
        st.markdown(f"**{T('2020 Bubble: seyircisiz maçlar')}**")
        b = core.table("bubble").set_index("period")
        x, y = b.loc["before"], b.loc["bubble"]
        fig = go.Figure(go.Bar(x=[T("Sezonun normal bölümü"), "Bubble"], y=[100 * x.home_win, 100 * y.home_win], width=.45, marker=dict(color=BLUE, cornerradius=4),
                               text=[pct(x.home_win), pct(y.home_win)], textposition="outside", customdata=[x.games, y.games],
                               hovertemplate="%{x}: " + percent("%{y:.1f}") + " (" + T("{x} maç", x="%{customdata:.0f}") + ")<extra></extra>"))
        plot(style(fig, 300, yaxis=dict(range=[0, 75], **pct_axis(), title=T("'Ev sahibi' galibiyeti"))), "c_bubble")
        insight(T("Ev sahibi galibiyeti {a} → {b}; maç başına takım sayısı {c} → {d}.", a=pct(x.home_win), b=pct(y.home_win), c=num(x.pts), d=num(y.pts)),
                f"Fark {num(100 * abs(x.home_win - y.home_win))} puan. Bubble'da yalnızca {int(y.games)} maç oynandığı için tek başına kanıt sayılmaz.",
                "Bubble maçlarında ev sahibi bilgisini modele normal saha avantajı gibi verme.")

    st.divider()
    st.markdown(f"**{T('Takım oyun tarzı haritası')}**")
    cl = core.table("clusters")
    cl = cl[cl["season"] != "1999-00"]  # map starts at 2000-01
    seasons = sorted(cl["season"].unique(), reverse=True)
    c1, c2, c3 = st.columns([1, 2, 2])
    ss = c1.selectbox(T("Sezon"), ["Tümü"] + seasons, format_func=T, key="c_season")
    view = c2.segmented_control(T("Eksenler"), ["PCA", "Tempo ve üçlük", "Lig ortalamasına göre"], format_func=T, default="PCA", key="c_view") or "PCA"
    hl = c3.selectbox(T("Takım Seç"), [None] + core.TEAM_IDS, format_func=lambda t: "–" if t is None else core.team_name(t), key="c_team")
    q = cl if ss == "Tümü" else cl[cl["season"] == ss]
    cx, cy, tx, ty = {
            "PCA": ("x", "y", f"← {T('Pota Altı')}   |   {T('Tempo & Üçlük')} →", f"↑ {T('Savunma Odaklı')}"),
            "Tempo ve üçlük": ("pace_proxy", "3PAr", T("Tempo (pozisyon)"), T("Üçlük oranı")),
            "Lig ortalamasına göre": ("pace_proxy_rel", "3PAr_rel", T("Tempo (sezon ortalamasından fark)"), T("Üçlük oranı (sezon ortalamasından fark)")),
        }[view]
    fig = go.Figure()
    one = ss != "Tümü"
    for n, col in STYLE_COLORS.items():
        z = q[q["play_style"] == n]
        if len(z):
            fig.add_scatter(x=z[cx], y=z[cy], mode="markers+text" if one else "markers", name=T(n), text=z["teamId"].map(core.code), textposition="top center",
                            textfont=dict(size=11, color="#c9d5da"), marker=dict(size=9, color=col, opacity=.85 if hl is None else .3, line=dict(width=1, color="#0B1120")),
                            customdata=np.stack([z["season"], z["teamCity"] + " " + z["teamName"], (100 * z["win_rate"]).round(1)], axis=1),
                            hovertemplate="%{customdata[1]} %{customdata[0]}<br>" + T("Galibiyet") + " " + percent("%{customdata[2]}") + "<extra>" + T(n) + "</extra>")
    if hl is not None:
        z = q[q["teamId"] == hl]
        fig.add_scatter(x=z[cx], y=z[cy], mode="markers", name=core.team_name(hl), marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(width=2, color=WHITE)),
                        customdata=np.stack([z["season"], z["play_style"].map(T)], axis=1), hovertemplate="%{customdata[0]}: %{customdata[1]}<extra></extra>")
    plot(style(fig, 460, True, xaxis=dict(title=tx), yaxis=dict(title=ty)), "c_map")
    w = cl.groupby("play_style")["win_rate"].agg(["mean", "size"])
    cards = "".join(
        f'<div style="background:rgba(15,23,42,0.55);border:1px solid rgba(255,255,255,0.08);'
        f'border-top:2px solid {STYLE_COLORS[n]};border-radius:10px;padding:8px 12px;">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:3px;">'
        f'<span style="display:inline-flex;align-items:center;gap:6px;font-size:0.78rem;font-weight:600;color:#E2E8F0;white-space:nowrap;">'
        f'<span style="width:7px;height:7px;border-radius:50%;background:{STYLE_COLORS[n]};flex-shrink:0;"></span>'
        f'{escape(T(n))}</span>'
        f'<span style="font-size:0.68rem;color:#94A3B8;white-space:nowrap;">{T("{n} takım-sezon", n=int(w.loc[n, "size"]))}</span>'
        f'</div>'
        f'<div style="display:flex;align-items:baseline;gap:5px;">'
        f'<span style="font-size:1.05rem;font-weight:700;color:#F8FAFC;font-variant-numeric:tabular-nums;">{pct(w.loc[n, "mean"])}</span>'
        f'<span style="font-size:0.72rem;color:#94A3B8;">{T("galibiyet")}</span>'
        f'</div>'
        f'</div>'
        for n in STYLE_COLORS
    )
    html(
        f'<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));'
        f'gap:8px;max-width:680px;margin:6px 0 10px 0;">{cards}</div>'
    )
    st.caption(T("2021-22 sezonu bazı istatistikleri hatalı olduğu için kümelemede yok."))


# ------------------------------------------------------------------ 4. archetypes
RADAR = {"PTS_36": "Sayı", "REB_36": "Ribaund", "AST_36": "Asist", "STL_36": "Top çalma", "BLK_36": "Blok", "3PAr": "Üçlük oranı", "TS_pct": "Şut verimi (TS%)"}


@st.fragment
def tab_archetypes():
    st.subheader(T("Benzer oyuncu bulucu"))
    d = core.player_space()
    latest = d.sort_values(["season", "PTS_36"], ascending=False).drop_duplicates("personId").set_index("personId")
    c1, c2, c3, c4 = st.columns([2, 1, 1.4, 1.4])
    ids = list(latest.index)
    pid = c1.selectbox(T("Oyuncu"), ids, index=ids.index(DEFAULT_PLAYER) if DEFAULT_PLAYER in ids else 0,
                       format_func=latest["name"].get, key="d_player")
    mine = d[d["personId"] == pid].sort_values("season", ascending=False)
    season = c2.selectbox(T("Sezon"), list(mine["season"]), key=f"d_season_{pid}")
    space = c3.segmented_control(T("Benzerlik uzayı"), list(core.SPACES), default="PCA", key="d_space") or "PCA"
    same = c4.toggle(T("Yalnızca aynı sezon"), key="d_same")
    me, near = core.similar(pid, season, space, same)
    st.markdown(f"**{me['name']}** · {season} · {me['position_detail']} · {T('Arketip')}: **{T(me['arketip'])}**")
    left, right = st.columns([1.45, 1.0], gap="medium")
    with left:
        st.markdown(f"**{T('En yakın 5 oyuncu')}**")
        t = near[["name", "season", "arketip", "position_detail", "mesafe", "PTS_36", "REB_36", "AST_36"]].copy()
        t["name"] = t["name"] + " (" + t.pop("season").str.slice(2) + ")"
        t["arketip"] = t["arketip"].map(T)
        t.columns = ["Oyuncu", "Arketip", "Pozisyon", "Mesafe", "SAY", "RİB", "AST"]

        styled = (
            t.style.format("{:.1f}", subset=["SAY", "RİB", "AST"], decimal=fmt("decimal"))
            .format("{:.2f}", subset=["Mesafe"], decimal=fmt("decimal"))
        )

        st.dataframe(
            styled,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Oyuncu": st.column_config.TextColumn(T("Oyuncu"), width=160),
                "Arketip": st.column_config.TextColumn(T("Arketip"), width=125),
                "Pozisyon": st.column_config.TextColumn(T("Pozisyon"), width=115),
                "Mesafe": st.column_config.NumberColumn(T("Mesafe"), width=65),
                "SAY": st.column_config.NumberColumn(T("SAY"), width=55),
                "RİB": st.column_config.NumberColumn(T("RİB"), width=55),
                "AST": st.column_config.NumberColumn(T("AST"), width=55),
            },
        )
        st.caption(T("Mesafe küçüldükçe benzerlik artar; oyun tarzının yanında maç başına süre (rol) de hesaba katılır. "
                     "Her oyuncu en benzer sezonuyla bir kez listelenir. "
                     "Sayı, ribaund ve asist 36 dakikaya göre; en az 500 dakika oynanan sezonlar."))
        other = st.selectbox(
            T("Radarda karşılaştır"),
            list(near.index),
            format_func=lambda i: f"{near.loc[i, 'name']} ({near.loc[i, 'season']})",
            key=f"d_cmp_{pid}_{season}"
        )
        o = near.loc[other]
        
    with right:
        fig = go.Figure()
        th = [T(x) for x in RADAR.values()]
        for z, col, rgba in [(me, BLUE, "rgba(59,130,246,.22)"), (o, ORANGE, "rgba(234,88,12,.18)")]:
            r = [z[f"{k}_pct"] for k in RADAR]
            raw = [pct(z[k]) if k in ("3PAr", "TS_pct") else num(z[k]) for k in RADAR]
            fig.add_scatterpolar(r=r + r[:1], theta=th + th[:1], customdata=raw + raw[:1], name=f"{z['name']} ({z['season']})", fill="toself", fillcolor=rgba,
                                 line=dict(color=col, width=2), hovertemplate="%{theta}: %{customdata} (" + T("yüzdelik") + " %{r:.0f})<extra></extra>")
        fig.update_polars(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 100], gridcolor=GRID, tickfont=dict(color=MUTED, size=10), tickvals=[25, 50, 75, 100]),
                          angularaxis=dict(gridcolor=GRID))
        style(fig, 430, True)
        fig.update_layout(margin=dict(l=70, r=70, t=30, b=20), legend=dict(y=-.08, x=.5, xanchor="center"))
        plot(fig, "d_radar")
        st.caption(T("Eksen: 2000'den bu yana tüm oyuncu-sezonlar içindeki yüzdelik sıra (50 = ortanca)."))


# ------------------------------------------------------------------ 5. match centre
def short(name):
    p = name.split()
    return name if len(p) < 2 else f"{' '.join(p[1:])} {p[0][0]}."


def clock(m):
    if pd.isna(m):
        return "–"
    s = int(round(60 * m))
    return f"{s // 60:02d}:{s % 60:02d}"


HEADSHOT_URL = "https://cdn.nba.com/headshots/nba/latest/260x190/{}.png"


def box_table(p, by_game=False, height=None, photos=False):
    """Player box score, sortable by clicking a column header. photos=True adds an NBA.com headshot column."""
    first = ("MAÇ", [f"{day(r.gameDateTimeEst)} {'' if r.home else '@'}{core.code(r.opponentteamId)}" for r in p.itertuples()]) if by_game \
        else ("OYUNCU", [short(n) for n in p["name"]])
    f = lambda c: p[c].astype(float).to_numpy()
    t = pd.DataFrame({first[0]: first[1], "TAKIM": [core.code(x) for x in p["playerteamId"]], "SAY": f("points"), "RİB": f("reboundsTotal"),
                      "AST": f("assists"), "DAK": f("numMinutes"), "BŞ": f("fieldGoalsMade"), "ŞG": f("fieldGoalsAttempted"),
                      "B2S": f("fieldGoalsMade") - f("threePointersMade"), "2SG": f("fieldGoalsAttempted") - f("threePointersAttempted"),
                      "B3S": f("threePointersMade"), "3SG": f("threePointersAttempted"), "BSA": f("freeThrowsMade"), "SA": f("freeThrowsAttempted"),
                      "TÇ": f("steals"), "BLK": f("blocks"), "TK": f("turnovers"), "+/-": f("plusMinusPoints")})
    helps = {"BŞ": "Basket (isabetli şut)", "ŞG": "Şut denemesi", "B2S": "İsabetli 2 sayılık", "2SG": "2 sayılık denemesi", "B3S": "İsabetli 3 sayılık",
             "3SG": "3 sayılık denemesi", "BSA": "İsabetli serbest atış", "SA": "Serbest atış denemesi", "TÇ": "Top çalma", "BLK": "Blok", "TK": "Top kaybı",
             "DAK": "Oynanan süre", "+/-": "Oyuncu sahadayken skor farkı"}
    dash = lambda v: "-" if pd.isna(v) or v == 0 else f"{v:.0f}"
    s = t.style.format(dash, subset=list(t.columns[2:])).format(clock, subset=["DAK"]) \
        .set_properties(subset=["SAY"], **{"background-color": "#172554", "font-weight": "700"})
    config = {first[0]: st.column_config.TextColumn(T(first[0]), pinned=True), "TAKIM": st.column_config.TextColumn(T("TAKIM")),
              **{k: st.column_config.NumberColumn(T(k), help=T(helps[k]) if k in helps else None) for k in t.columns[2:]}}
    if photos:
        t.insert(0, "FOTO", [HEADSHOT_URL.format(int(x)) if pd.notna(x) else None for x in p["personId"]])
        s = t.style.format(dash, subset=list(t.columns[3:])).format(clock, subset=["DAK"]) \
            .set_properties(subset=["SAY"], **{"background-color": "#172554", "font-weight": "700"})
        config["FOTO"] = st.column_config.ImageColumn("", width=48, pinned=True)
    st.dataframe(s, hide_index=True, use_container_width=True, height=height or 35 * (len(t) + 1) + 3, column_config=config)


DNP_STATUS = {  # the part of the NBA comment before " - "
    "DNP": "Oynatılmadı", "DND": "Forma giymedi", "DID NOT DRESS": "Forma giymedi", "NWT": "Takımla değil",
    "NOT WITH TEAM": "Takımla değil", "INACTIVE": "Kadro dışı", "DNT": "Deplasmana gitmedi", "DID NOT TRAVEL": "Deplasmana gitmedi",
}
DNP_REASON = {
    "coach's decision": "Koç kararı", "injury/illness": "Sakatlık / hastalık", "illness": "Hastalık", "flu": "Grip",
    "rest": "Dinlenme", "personal": "Kişisel nedenler", "personal reasons": "Kişisel nedenler", "not with team": "Takımla değil",
    "suspension": "Ceza", "suspended": "Ceza", "nba suspension": "Ceza", "league suspension": "Ceza",
    "concussion": "Beyin sarsıntısı", "g league - two-way": "G League (two-way)", "g league": "G League",
    "team suspension": "Takım cezası", "health and safety protocols": "Sağlık protokolleri (COVID-19)",
    "return to competition reconditioning": "Maça dönüş hazırlığı",
}
DNP_RE = re.compile(r"^\s*(" + "|".join(sorted(DNP_STATUS, key=len, reverse=True)) + r")(?=$|[\s_\-])[\s_\-]*(.*)$", re.IGNORECASE)


def dnp_text(comment):
    """'DND - Sprained Left Ankle' → ('Forma giymedi', 'Sprained Left Ankle'). Injury details stay in English.
    Also reads the other spellings in the data: 'NWT_LEAGUE_SUSPENSION', 'DND-microdiscectomy', 'NWT -'."""
    text = str(comment).strip()
    m = DNP_RE.match(text)
    status, reason = (DNP_STATUS[m.group(1).upper()], m.group(2)) if m else ("Oynamadı", text)
    reason = reason.replace("_", " ").strip(" -")
    if reason.isupper():
        reason = reason.capitalize()
    return status, DNP_REASON.get(reason.lower(), reason) or "–"


def dnp_table(d):
    """Did-not-play list in NBA.com style: photo, name, team, status and reason."""
    status, reason = zip(*[dnp_text(c) for c in d["comment"]])
    t = pd.DataFrame({"FOTO": [HEADSHOT_URL.format(int(x)) if pd.notna(x) else None for x in d["personId"]],
                      "OYUNCU": [short(n) for n in d["name"]], "TAKIM": [core.code(x) for x in d["playerteamId"]],
                      "DURUM": [T(x) for x in status], "NEDEN": [T(x) for x in reason]})
    st.dataframe(t, hide_index=True, use_container_width=True, height=35 * (len(t) + 1) + 3,
                 column_config={"FOTO": st.column_config.ImageColumn("", width=48, pinned=True),
                                "OYUNCU": st.column_config.TextColumn(T("OYUNCU"), pinned=True),
                                "TAKIM": st.column_config.TextColumn(T("TAKIM")), "NEDEN": st.column_config.TextColumn(T("NEDEN")),
                                "DURUM": st.column_config.TextColumn(T("DURUM"), help=T("Oynatılmadı: kadroda ama süre almadı. Forma giymedi: maç kadrosuna yazılmadı. "
                                                                         "Takımla değil: takımla birlikte değildi. Kadro dışı: inaktif listede."))})


@st.fragment
def tab_games():
    st.subheader(T("Maç merkezi"))
    tb = core.table("team_box")
    c1, c2, c3 = st.columns([1, 1.6, 3])
    season = c1.selectbox(T("Sezon"), sorted(set(tb["season"]) - {"1999-00"}, reverse=True), key="e_season")
    team = c2.selectbox(T("Takım"), [None] + core.TEAM_IDS, format_func=lambda t: T("Tüm takımlar") if t is None else core.team_name(t), key="e_team")
    s = tb[(tb["season"] == season) & (tb["home"] == 1)]
    if team is not None:
        s = s[(s["teamId"] == team) | (s["opponentTeamId"] == team)]
    s = s.set_index("gameId")
    gid = c3.selectbox(T("Maç"), list(s.index), key=f"e_game_{season}_{team}", format_func=lambda g:
                       f"{day(s.gameDate[g], True)} · {core.code(s.teamId[g])} {s.teamScore[g]}–{s.opponentScore[g]} {core.code(s.opponentTeamId[g])}")
    if gid is None:
        st.info(T("Bu seçimde maç yok."))
        return
    g = tb[tb["gameId"] == gid]
    h, a = g[g["home"] == 1].iloc[0], g[g["home"] == 0].iloc[0]
    kind = T({"Regular Season": "Normal sezon", "Playoffs": "Play-off", "Play-in Tournament": "Play-in"}.get(h["gameType"], ""))
    full = lambda t: escape(f"{t['teamCity']} {t['teamName']}")
    q = [f"q{i}Points" for i in range(1, 5)] + (["otAllPoints"] if max(h["otAllPoints"], a["otAllPoints"]) > 0 else [])
    lg = lambda t: core.logo(t["teamId"], 64) if int(t["teamId"]) in core.TEAMS else ""
    html(f'<div class="panel-hero"><div class="score"><div class="t">{lg(h)}{full(h)}<div class="muted">{T("Ev sahibi")}</div></div>'
         f'<div><div class="s">{h.teamScore} – {a.teamScore}</div><div class="muted">{day(h.gameDate, True)} · {kind}</div></div>'
         f'<div class="t">{lg(a)}{full(a)}<div class="muted">{T("Deplasman")}</div></div></div></div>')
    quarters_ok = all(abs(t[q].sum() - t["teamScore"]) < 1 for t in (h, a))
    if quarters_ok:
        head = "".join(f"<th>{T(x)}</th>" for x in ["1Ç", "2Ç", "3Ç", "4Ç", "UZ"][:len(q)])
        html('<div class="panel"><table class="q"><tr><th></th>' + head + "<th>T</th></tr>" + "".join(
            f"<tr><td>{core.code(t.teamId)}</td>" + "".join(f"<td>{int(t[c])}</td>" for c in q) + f"<td><b>{t.teamScore}</b></td></tr>" for t in (h, a)) + "</table></div>")

    view = st.segmented_control(T("Görünüm"), ["Takım istatistikleri", "Oyuncular"], format_func=T, default="Takım istatistikleri", key="e_view", label_visibility="collapsed")
    if view != "Oyuncular":
        def n(name, c, low=False):
            return T(name), h[c], a[c], num(h[c], 0), num(a[c], 0), low

        def two(t):
            return t["fieldGoalsMade"] - t["threePointersMade"], t["fieldGoalsAttempted"] - t["threePointersAttempted"]

        def rate(name, hm, ha, am, aa):
            l, r = (hm / ha if ha else 0), (am / aa if aa else 0)
            return T(name), l, r, pct(l), pct(r), False
        (h2, h2a), (a2, a2a) = two(h), two(a)
        r = lambda name, m, t: rate(name, h[m], h[t], a[m], a[t])
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(f"**{T('Şutlar')}**")
            stat_bars([n("Şut Denemeleri", "fieldGoalsAttempted"), n("İsabetli Şut", "fieldGoalsMade"), r("Şut Yüzdesi", "fieldGoalsMade", "fieldGoalsAttempted"),
                       (T("2 Sayılık Şut Denemesi"), h2a, a2a, num(h2a, 0), num(a2a, 0), False), (T("2 Sayılık İsabetli Şut"), h2, a2, num(h2, 0), num(a2, 0), False),
                       rate("2 Sayılık Şut Yüzdesi", h2, h2a, a2, a2a), n("3 Sayılık Şut Denemesi", "threePointersAttempted"), n("3 Sayılık İsabetli Şut", "threePointersMade"),
                       r("3 Sayılık Şut Yüzdesi", "threePointersMade", "threePointersAttempted"), n("Serbest Atış Denemesi", "freeThrowsAttempted"),
                       n("İsabetli Serbest Atış", "freeThrowsMade"), r("Serbest Atış Yüzdesi", "freeThrowsMade", "freeThrowsAttempted")])
        with c2:
            st.markdown(f"**{T('Oyun')}**")
            rows = [n("Ribaund", "reboundsTotal"), n("Hücum Ribaundu", "reboundsOffensive"), n("Savunma Ribaundu", "reboundsDefensive"), n("Asist", "assists"),
                    n("Top Çalma", "steals"), n("Blok", "blocks"), n("Top Kaybı", "turnovers", True), n("Faul", "foulsPersonal", True)]
            if season != "2021-22":
                rows += [n("Boyalı Alan Sayısı", "pointsInThePaint"), n("Hızlı Hücum Sayısı", "pointsFastBreak"),
                         n("İkinci Şans Sayısı", "pointsSecondChance"), n("Yedeklerin Sayısı", "benchPoints")]
            stat_bars([x for x in rows if x[1] + x[2] > 0])
        st.caption(T("Sol {h}, sağ {a}. Turuncu: önde olan takım (top kaybı ve faulde az olan).", h=core.code(h.teamId), a=core.code(a.teamId)))
    else:
        p = core.player_box(gid)
        if p.empty:
            st.info(T("Bu maçın oyuncu istatistikleri veride yok."))
            return
        who = st.segmented_control(T("Takım filtresi"), ["Tümü", core.code(h.teamId), core.code(a.teamId)], format_func=T, default="Tümü", key=f"e_who_{gid}", label_visibility="collapsed")
        dnp = core.player_dnp(gid)
        if who and who != "Tümü":
            p = p[p["playerteamId"].map(core.code) == who]
            dnp = dnp[dnp["playerteamId"].map(core.code) == who]
        box_table(p.sort_values(["points", "numMinutes"], ascending=False), photos=True)
        st.caption(T("Sıralamak için sütun başlığına tıkla. Kısaltmanın açıklaması için başlığın üzerine gel."))
        if not dnp.empty:
            st.markdown(f"**{T('Oynamayan oyuncular')}** · {len(dnp)}")
            dnp_table(dnp)


# ------------------------------------------------------------------ 6. season forecast
ZONES = {"Playoff": "#00A888", "Play-in": "#D28E05", "Playoff dışı": "#475569"}


def zone(seed):
    return "Playoff" if seed <= 6 else "Play-in" if seed <= 10 else "Playoff dışı"


def chance(p):
    return "&lt;" + pct(.01, 0) if 0 < p < .01 else "&gt;" + pct(.99, 0) if .99 < p < 1 else pct(p, 0)


def standings(t, forecast):
    names = ["Takım", "Şu an", "Sezon sonu"] + (["Aralık", "Playoff"] if forecast else [])
    head = "<th>#</th>" + "".join(f"<th>{T(x)}</th>" for x in names)
    body = ""
    for r in t.itertuples():
        w = int(round(r.wins))
        extra = f"<td>{r.wins_lo:.0f}–{r.wins_hi:.0f}</td><td>{chance(r.playoff)}</td>" if forecast else ""
        body += (f'<tr class="{"cut" if r.seed in (6, 10) else ""}"><td><span class="zone" style="background:{ZONES[zone(r.seed)]}"></span>{r.seed}</td>'
                 f'<td><span class="team-name">{core.logo(r.teamId, 22)}{core.team_name(r.teamId)}</span></td><td>{r.wins_now}-{r.losses_now}</td><td><b>{w}-{82 - w}</b></td>{extra}</tr>')
    return f'<div class="panel"><table class="st"><tr>{head}</tr>{body}</table></div>'


def matchup(m, forecast):
    def line(team, seed, won, score):
        s = "" if pd.isna(score) else int(score)
        return f'<div class="r {"w" if won else ""}"><span class="sd">{seed}</span><span>{core.code(team)}</span><span class="sc">{s}</span></div>'
    p = f'<div class="p">{core.code(m.high if m.high_won else m.low)} {pct(m.prob, 0)}</div>' if forecast else ""
    return (f'<div class="m{" final" if m.round == "Final" else ""}">' + line(m.high, m.high_seed, m.high_won, m.high_wins)
            + line(m.low, m.low_seed, not m.high_won, m.low_wins) + p + "</div>")


def bracket(b, forecast):
    def column(conf, rnd, title):
        x = b[(b["conf"] == conf) & (b["round"] == rnd)]
        return f'<div class="col"><div class="h">{T(title)}</div><div class="games">' + "".join(matchup(m, forecast) for m in x.itertuples()) + "</div></div>"
    for conf, col in zip(["Batı", "Doğu"], st.columns(2, gap="large")):
        x = list(b[(b["conf"] == conf) & (b["round"] == "Play-in")].itertuples())
        with col:
            st.markdown(f"**{T(conf + ' play-in')}**")
            html('<div class="bracket">' + "".join(f'<div class="col" style="justify-content:flex-start"><div class="h">{T(t)}</div>{matchup(m, forecast)}</div>'
                                                   for t, m in zip(["7–8 maçı", "9–10 maçı", "Son bilet"], x)) + "</div>")
    st.markdown(f"**{T('Playofflar')}** · {T('solda Batı, sağda Doğu')}")
    order = ["1. tur", "Yarı final", "Konferans finali"]
    html('<div class="bracket">' + "".join(column("Batı", r, r) for r in order) + column("Final", "Final", "NBA finali")
         + "".join(column("Doğu", r, r) for r in order[::-1]) + "</div>")


@st.fragment
def tab_season():
    st.subheader(T("2026-27 sezon tahmini"))
    mode = st.segmented_control(T("Mod"), ["Tahmin (10.000 sezon)", "Tek sezon oynat"], format_func=T, default="Tahmin (10.000 sezon)", key="f_mode", label_visibility="collapsed")
    forecast = mode != "Tek sezon oynat"
    if forecast:
        t, b = core.table("season_table"), core.table("season_bracket")
    else:
        if "f_seed" not in st.session_state:
            st.session_state.f_seed = 1
        if st.button("🎲 " + T("Yeni sezon oynat"), type="primary", key="f_play"):
            st.session_state.f_seed = int(np.random.default_rng().integers(2, 2**31))
        with st.spinner(T("Kalan maçlar oynanıyor…")):
            t, b = core.play_one_season(st.session_state.f_seed)
    f = b[b["round"] == "Final"].iloc[0]
    champ, loser = (f.high, f.low) if f.high_won else (f.low, f.high)
    score = f"{max(f.high_wins, f.low_wins):.0f}–{min(f.high_wins, f.low_wins):.0f}"
    final = T("Finalde {team} karşısında {score}", team=core.team_name(loser), score=score)
    if forecast:
        odds = t.sort_values("champion", ascending=False)
        c = odds.set_index("teamId").loc[champ]
        c1, c2 = st.columns([1, 1.3], gap="large")
        with c1:
            html(f'<div class="panel-hero" style="text-align:center"><div class="muted">{T("Tahmini şampiyon")}</div><div style="margin:10px 0 4px">{core.logo(champ, 88)}</div><div style="font-size:1.8rem;font-weight:800">🏆 {core.team_name(champ)}</div>'
                 f'<div class="muted">{final}</div><div style="font-size:1.3rem;font-weight:700;margin-top:10px">{pct(c["champion"], 0)}</div>'
                 f'<div class="muted">{T("10.000 simülasyondaki şampiyonluk oranı")}</div></div>')
            top = odds.iloc[0]
            if top["teamId"] != champ:
                st.info(T("En çok şampiyon olan takım {team} ({p}). Aşağıdaki eşleşme ağacında ise tur tur favoriler ilerliyor.",
                          team=core.team_name(top["teamId"]), p=pct(top["champion"], 0)))
            st.caption(T("Şampiyon başka bir takım olur mu? Modele göre {p} ihtimalle evet.", p=pct(1 - c["champion"], 0)))
        with c2:
            st.markdown(f"**{T('Şampiyonluk olasılığı (ilk 8)')}**")
            q = odds.head(8).iloc[::-1]
            fig = go.Figure(go.Bar(x=100 * q["champion"], y=[core.team_name(x) for x in q["teamId"]], orientation="h", width=.6, marker=dict(color=BLUE, cornerradius=4),
                                   text=[pct(x) for x in q["champion"]], textposition="outside", cliponaxis=False, customdata=100 * q["final"],
                                   hovertemplate="%{y}<br>" + T("Şampiyonluk") + " " + percent("%{x:.1f}") + "<br>" + T("Finale çıkma") + " " + percent("%{customdata:.1f}") + "<extra></extra>"))
            plot(style(fig, 290, xaxis=dict(visible=False, range=[0, 115 * q["champion"].max()])), "f_odds")
    else:
        html(f'<div class="panel-hero" style="text-align:center"><div class="muted">{T("Bu sezonun şampiyonu")}</div><div style="margin:10px 0 4px">{core.logo(champ, 88)}</div><div style="font-size:1.8rem;font-weight:800">🏆 {core.team_name(champ)}</div>'
             f'<div class="muted">{final}</div></div>')
        st.caption(T("Bu, olabilecek sezonlardan yalnızca biri. Her basışta maçlar Mod A olasılıklarıyla yeniden oynanır."))

    st.markdown("### " + T("Normal sezon sonu puan durumu"))
    for conf, col in zip(["Batı", "Doğu"], st.columns(2, gap="large")):
        with col:
            st.markdown(f"**{T(conf + ' Konferansı')}**")
            html(standings(t[t["conf"] == conf].sort_values("seed"), forecast))
    html('<div class="muted">' + " &nbsp; ".join(f'<span class="zone" style="background:{c}"></span>{T(n)}' for n, c in ZONES.items()) + "</div>")
    if forecast:
        st.caption(T("Sezon sonu: 10.000 sezonun ortalaması. Aralık: galibiyet sayısı sezonların {p}'inde bu iki değer arasında. "
                     "Playoff: play-in'den geçenler dahil.", p=pct(.8, 0)))
    st.markdown("### " + T("Play-in ve playofflar"))
    bracket(b, forecast)
    if forecast:
        st.caption(T("Sıralama ortalama galibiyete göre. Her eşleşmede olasılığı yüksek takım ilerler; yüzde, o eşleşmeyi kazanma olasılığı. "
                     "Skor, kazandığı serilerin ortalama sonucu."))
        bt = core.season_backtest()
        st.markdown(f"**{T('Ne kadar güvenilir?')}** " + T(
            "Aynı yöntemi 2023-24, 2024-25 ve 2025-26 sezonlarının 24 Aralık gününde çalıştırdık. Takım başına ortalama hata {mae} galibiyet; "
            "48 playoff takımının {n}'i doğru. Gerçek şampiyon, modelin sıralamasında sırasıyla {ranks} çıktı.",
            mae=num(np.mean([x["wins_mae"] for x in bt])), n=sum(x["playoff_teams_correct"] for x in bt),
            ranks=", ".join(T("{n}.", n=x["champion_rank"]) for x in bt)))
        st.caption(T("Sakatlıklar ve takaslar hesaba katılmaz. Eşitlikte ikili averaj ve konferans derecesi kullanılır."))
    else:
        st.caption(T("Skor sütunu serideki galibiyet sayısıdır; play-in tek maçtır."))


# ------------------------------------------------------------------ page layout & sidebar nav
if not (core.READY / "schedule.parquet").exists():
    st.error(T("Uygulama verisi yok. Önce şunu çalıştır: python src/build_app_data.py"))
    st.stop()
NAV_ITEMS = [
    ("winner", "◎\u00A0\u00A0\u00A0" + T("Maç Tahmini"), tab_winner),
    ("player", "◈\u00A0\u00A0\u00A0" + T("Oyuncu Tahmini"), tab_player),
    ("teams", "▤\u00A0\u00A0\u00A0" + T("Takım Analizi"), tab_teams),
    ("archetypes", "⊞\u00A0\u00A0\u00A0" + T("Benzer Oyuncular"), tab_archetypes),
    ("games", "▣\u00A0\u00A0\u00A0" + T("Maç Merkezi"), tab_games),
    ("season", "◫\u00A0\u00A0\u00A0" + T("Sezon Tahmini"), tab_season),
]

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "winner"

NBA_LOGO_URL = "https://cdn.nba.com/logos/leagues/logo-nba.svg"
LOCAL_LOGO = Path(__file__).parent / "assets" / "nba_logo.png"

logo_src = NBA_LOGO_URL
if LOCAL_LOGO.exists():
    b64 = base64.b64encode(LOCAL_LOGO.read_bytes()).decode("ascii")
    logo_src = f"data:image/png;base64,{b64}"

html(f"""<style>
div[data-testid="stSidebarHeader"] {{
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    padding: 0.9rem 1rem 0.4rem 1rem !important;
    gap: 10px !important;
}}
div[data-testid="stSidebarHeader"]::before {{
    content: "";
    display: inline-block;
    width: 244px;
    height: 94px;
    flex-shrink: 0;
    background-image: url("{escape(logo_src)}");
    background-size: contain;
    background-repeat: no-repeat;
    background-position: left center;
}}

</style>""")

with st.sidebar:
    language_picker()  # before the buttons: st.rerun() below would drop its choice
    with st.container(border=True):
        for key, label_txt, _ in NAV_ITEMS:
            is_active = st.session_state.nav_page == key
            if st.button(
                label_txt,
                key=f"nav_{key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.nav_page = key
                st.rerun()

    html(
        '<div style="'
        'margin-top:16px;'
        'padding:16px 16px 14px 16px;'
        'border-radius:22px;'
        'background:radial-gradient(circle at 92% 10%, rgba(201,8,42,0.22) 0%, rgba(16,26,48,0.78) 52%, rgba(10,16,30,0.92) 100%);'
        'border:1px solid rgba(148,163,184,0.16);'
        'box-shadow:inset 0 1px 0 rgba(255,255,255,0.06);'
        '">'
        '  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;">'
        '    <span style="font-size:0.78rem;font-weight:700;letter-spacing:0.14em;color:#94A3B8;">NBA ENGINE</span>'
      
        '  </div>'
        '  <svg viewBox="0 0 260 112" width="100%" style="display:block;border-radius:14px;background:rgba(10,16,29,0.72);border:1px solid rgba(148,163,184,0.14);">'
        '    <defs>'
        '      <filter id="glow-red" x="-50%" y="-50%" width="200%" height="200%">'
        '        <feGaussianBlur stdDeviation="3.5" result="blur"/>'
        '        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>'
        '      </filter>'
        '    </defs>'
        '    <path d="M22 112 L22 80 A108 82 0 0 1 238 80 L238 112" fill="none" stroke="rgba(148,163,184,0.28)" stroke-width="1.6"/>'
        '    <rect x="92" y="42" width="76" height="70" fill="rgba(59,130,246,0.10)" stroke="rgba(59,130,246,0.45)" stroke-width="1.4"/>'
        '    <circle cx="130" cy="42" r="22" fill="none" stroke="rgba(148,163,184,0.28)" stroke-width="1.4"/>'
        '    <line x1="106" y1="95" x2="154" y2="95" stroke="rgba(226,232,240,0.55)" stroke-width="2.6" stroke-linecap="round"/>'
        '    <circle cx="130" cy="88" r="8" fill="none" stroke="#EF4444" stroke-width="2.6" filter="url(#glow-red)"/>'
        '    <circle cx="58" cy="60" r="4.2" fill="#3B82F6"/>'
        '    <circle cx="196" cy="54" r="4.2" fill="#EA580C"/>'
        '    <line x1="130" y1="22" x2="130" y2="79" stroke="rgba(239,68,68,0.72)" stroke-width="1.8" stroke-dasharray="4 4"/>'
        '    <circle cx="130" cy="21" r="5" fill="#EF4444" filter="url(#glow-red)"/>'
        '  </svg>'
        '  <div style="display:flex;align-items:center;justify-content:space-between;margin-top:12px;font-size:0.78rem;">'
        f'    <span style="color:#F8FAFC;font-weight:700;">2000 – {T("Günümüz")}</span>'
        '    <span style="color:#94A3B8;letter-spacing:0.04em;">Elo · SHAP · 10K</span>'
        '  </div>'
        '</div>'
    )

NAV_MAP = {key: draw for key, _, draw in NAV_ITEMS}

NAV_MAP = {key: draw for key, _, draw in NAV_ITEMS}
NAV_MAP[st.session_state.nav_page]()