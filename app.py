import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import jellyfish
import zipfile
import os
from sklearn.metrics.pairwise import cosine_similarity

# ── Namebook persistence ──────────────────────────────────────────────────────
def load_namebook():
    return []  # Session-based; persists for the duration of the user's visit

def save_namebook(namebook):
    pass  # Stored in st.session_state only

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Namery",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS (Glossier-inspired) ────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
  }

  h1, h2, h3 {
    font-family: 'DM Serif Display', serif;
    color: #2C2C2C;
  }

  /* Hero */
  .namery-hero {
    text-align: center;
    padding: 3rem 1rem 1.5rem;
  }
  .namery-hero h1 {
    font-size: 3.5rem;
    letter-spacing: -1px;
    margin-bottom: 0.25rem;
    color: #2C2C2C;
  }
  .namery-tagline {
    font-size: 1.1rem;
    color: #888;
    font-weight: 300;
    margin-bottom: 2rem;
  }

  /* Stat cards */
  .stat-card {
    background: #fff;
    border: 1px solid #F0E8E4;
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
  }
  .stat-number {
    font-size: 2rem;
    font-weight: 600;
    color: #D4849A;
    font-family: 'DM Serif Display', serif;
  }
  .stat-label {
    font-size: 0.8rem;
    color: #999;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.2rem;
  }

  /* Name pill badge */
  .name-badge {
    display: inline-block;
    background: #F9EDE9;
    color: #C0607A;
    border-radius: 999px;
    padding: 0.3rem 1rem;
    font-size: 0.85rem;
    font-weight: 500;
    margin: 0.2rem;
  }

  /* Section headers */
  .section-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #D4849A;
    margin-bottom: 0.5rem;
  }

  /* Trend tag */
  .trend-up   { color: #6BBF8E; font-weight: 600; }
  .trend-down { color: #E07070; font-weight: 600; }
  .trend-flat { color: #AAAAAA; font-weight: 600; }

  /* Suggestion cards */
  .sug-card {
    background: #fff;
    border: 1px solid #F0E8E4;
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.5rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
  }
  .sug-name {
    font-size: 1.15rem;
    font-weight: 600;
    color: #2C2C2C;
  }
  .sug-reason {
    font-size: 0.8rem;
    color: #999;
    margin-top: 0.1rem;
  }

  /* Heart button */
  div[data-testid="stButton"] button.heart-btn {
    background: none;
    border: 2px solid #D4849A;
    border-radius: 999px;
    color: #D4849A;
    font-size: 1rem;
    padding: 0.4rem 1.2rem;
    cursor: pointer;
    transition: all 0.15s;
  }
  div[data-testid="stButton"] button.heart-btn:hover {
    background: #D4849A;
    color: white;
  }

  /* Namebook sidebar cards */
  .nb-card {
    background: #fff;
    border: 1px solid #F0E8E4;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
  }
  .nb-name {
    font-size: 1.05rem;
    font-weight: 600;
    color: #2C2C2C;
  }
  .nb-meta {
    font-size: 0.78rem;
    color: #999;
    margin-top: 0.1rem;
  }

  /* Small heart button inside suggestion cards */
  [data-testid="stHorizontalBlock"] [data-testid="stButton"] button {
    background: none !important;
    border: none !important;
    color: #D4849A !important;
    font-size: 1.2rem !important;
    padding: 0.15rem 0.3rem !important;
    min-height: unset !important;
    box-shadow: none !important;
    margin-top: 0.55rem;
  }
  [data-testid="stHorizontalBlock"] [data-testid="stButton"] button:hover {
    color: #C0607A !important;
    transform: scale(1.15);
  }

  /* Hide Streamlit chrome */
  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
  .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading name data…")
def load_data():
    zip_path = os.path.join(os.path.dirname(__file__), "data", "names.zip")
    records = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.startswith("yob") and name.endswith(".txt"):
                year = int(name[3:7])
                with z.open(name) as f:
                    for line in f:
                        parts = line.decode().strip().split(",")
                        if len(parts) == 3:
                            records.append((parts[0], parts[1], int(parts[2]), year))

    df = pd.DataFrame(records, columns=["name", "sex", "count", "year"])

    # Total births per year per sex for rank/percentage
    totals = df.groupby(["year", "sex"])["count"].sum().reset_index(name="total")
    df = df.merge(totals, on=["year", "sex"])
    df["pct"] = df["count"] / df["total"] * 100

    # Rank within year+sex
    df["rank"] = df.groupby(["year", "sex"])["count"].rank(ascending=False, method="min").astype(int)

    return df


def get_peak(sub):
    idx = sub["count"].idxmax()
    return sub.loc[idx, "year"], int(sub.loc[idx, "count"])


def trend_direction(sub):
    """Compare last 5 years vs prior 5 years."""
    if sub.empty or sub["year"].max() - sub["year"].min() < 10:
        return "flat"
    recent_cutoff = sub["year"].max() - 4
    old_cutoff    = sub["year"].max() - 9
    recent = sub[sub["year"] >= recent_cutoff]["count"].mean()
    old    = sub[(sub["year"] >= old_cutoff) & (sub["year"] < recent_cutoff)]["count"].mean()
    if old == 0:
        return "flat"
    change = (recent - old) / old
    if change > 0.10:
        return "rising"
    elif change < -0.10:
        return "falling"
    return "flat"


def peak_decade(year):
    return (year // 10) * 10


# ── Similarity helpers ────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def build_trend_matrix(df):
    """Build a year-pivot matrix for cosine similarity (trend shape)."""
    years = list(range(df["year"].min(), df["year"].max() + 1))
    pivot = df.pivot_table(index=["name", "sex"], columns="year", values="pct", fill_value=0)
    # Reindex to ensure all years present
    pivot = pivot.reindex(columns=years, fill_value=0)
    return pivot


def sound_similar(name, df, sex, n=5):
    """Names with same Soundex or Metaphone code."""
    target_sdx = jellyfish.soundex(name)
    target_mtp = jellyfish.metaphone(name)
    candidates = df[df["sex"] == sex]["name"].unique()
    results = []
    for c in candidates:
        if c.lower() == name.lower():
            continue
        if jellyfish.soundex(c) == target_sdx or jellyfish.metaphone(c) == target_mtp:
            results.append(c)
    # Sort by popularity (total count desc)
    totals = df[df["sex"] == sex].groupby("name")["count"].sum().to_dict()
    results.sort(key=lambda x: totals.get(x, 0), reverse=True)
    return results[:n]


def era_similar(name, sex, df, n=5):
    """Names that peaked in the same decade."""
    sub = df[(df["name"] == name) & (df["sex"] == sex)]
    if sub.empty:
        return []
    peak_yr, _ = get_peak(sub)
    decade = peak_decade(peak_yr)
    # Find other names peaking in same decade
    peak_years = df.groupby(["name", "sex"])["count"].idxmax()
    peak_df = df.loc[peak_years].copy()
    peak_df["decade"] = peak_df["year"].apply(peak_decade)
    same_era = peak_df[(peak_df["decade"] == decade) & (peak_df["sex"] == sex) & (peak_df["name"] != name)]
    same_era = same_era.sort_values("count", ascending=False)
    return same_era["name"].head(n).tolist()


def trajectory_similar(name, sex, pivot, n=5):
    """Names with the most similar trend curve (cosine similarity)."""
    key = (name, sex)
    if key not in pivot.index:
        return []
    target_vec = pivot.loc[[key]].values
    same_sex = pivot[pivot.index.get_level_values("sex") == sex]
    sims = cosine_similarity(target_vec, same_sex.values)[0]
    sim_series = pd.Series(sims, index=same_sex.index.get_level_values("name"))
    sim_series = sim_series.drop(name, errors="ignore")
    return sim_series.nlargest(n).index.tolist()


# ── Chart builder ─────────────────────────────────────────────────────────────
def make_trend_chart(sub, name):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=sub["year"],
        y=sub["count"],
        mode="lines",
        fill="tozeroy",
        line=dict(color="#D4849A", width=2.5),
        fillcolor="rgba(212,132,154,0.12)",
        hovertemplate="<b>%{x}</b><br>%{y:,} babies<extra></extra>",
        name=name,
    ))

    fig.update_layout(
        margin=dict(l=0, r=0, t=20, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, tickfont=dict(size=11, color="#999"), title=""),
        yaxis=dict(showgrid=True, gridcolor="#F0E8E4", tickfont=dict(size=11, color="#999"), title="Babies named"),
        showlegend=False,
        height=320,
    )
    return fig


# ── Suggestion card with heart ───────────────────────────────────────────────
def render_sug_card(n2, sx, reason_html, section_key, df):
    is_saved = any(n["name"] == n2 and n["sex"] == sx for n in st.session_state.namebook)
    sub2 = df[(df["name"] == n2) & (df["sex"] == sx)]

    c_info, c_heart = st.columns([6, 1])
    with c_info:
        st.markdown(
            f'<div class="sug-card">'
            f'<div class="sug-name">{n2}</div>'
            f'<div class="sug-reason">{reason_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with c_heart:
        if st.button("♥" if is_saved else "♡", key=f"sug_{section_key}_{n2}_{sx}"):
            if is_saved:
                st.session_state.namebook = [
                    n for n in st.session_state.namebook
                    if not (n["name"] == n2 and n["sex"] == sx)
                ]
            else:
                latest_yr = sub2["year"].max() if not sub2.empty else None
                rank2 = int(sub2[sub2["year"] == latest_yr]["rank"].values[0]) if latest_yr is not None and not sub2.empty else "?"
                direction2 = trend_direction(sub2)
                st.session_state.namebook.append({"name": n2, "sex": sx, "rank": rank2, "trend": direction2})
            save_namebook(st.session_state.namebook)
            st.rerun()


# ── App ───────────────────────────────────────────────────────────────────────
def main():
    # ── Session state ─────────────────────────────────────────────────────────
    if "namebook" not in st.session_state:
        st.session_state.namebook = load_namebook()

    # ── Namebook sidebar ──────────────────────────────────────────────────────
    nb = st.session_state.namebook
    nb_count = len(nb)
    with st.sidebar:
        st.markdown(f"## My Namebook {'♥' if nb_count else '♡'}")
        if not nb_count:
            st.markdown("<p style='color:#bbb;font-size:0.9rem;'>Heart a name to save it here!</p>", unsafe_allow_html=True)
        else:
            for entry in list(nb):
                sex_label = "Girl" if entry["sex"] == "F" else "Boy"
                trend_icon = {"rising": "↑", "falling": "↓", "flat": "→"}.get(entry.get("trend", "flat"), "→")
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.markdown(
                        f'<div class="nb-card">'
                        f'<div class="nb-name">{entry["name"]}</div>'
                        f'<div class="nb-meta">{sex_label} · #{entry.get("rank","?")} · {trend_icon} {entry.get("trend","").capitalize()}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                with col2:
                    st.markdown("<div style='padding-top:0.6rem'>", unsafe_allow_html=True)
                    if st.button("✕", key=f"remove_{entry['name']}_{entry['sex']}"):
                        st.session_state.namebook = [
                            n for n in st.session_state.namebook
                            if not (n["name"] == entry["name"] and n["sex"] == entry["sex"])
                        ]
                        save_namebook(st.session_state.namebook)
                        st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)

    # ── Hero ──────────────────────────────────────────────────────────────────
    nb_label = f"My Namebook · {nb_count}" if nb_count else "My Namebook"
    st.markdown(f"""
    <div class="namery-hero">
      <h1>Namery</h1>
      <p class="namery-tagline">Discover the history & future of any baby name</p>
    </div>
    """, unsafe_allow_html=True)
    if nb_count:
        st.info(f"♥ {nb_count} name{'s' if nb_count != 1 else ''} saved in your Namebook — open the sidebar (top left) to view.")

    # Load data
    try:
        df = load_data()
    except FileNotFoundError:
        st.error("Data file not found. Please place `names.zip` inside the `data/` folder and restart.")
        st.stop()

    pivot = build_trend_matrix(df)

    # ── Search bar ────────────────────────────────────────────────────────────
    col_search, col_sex = st.columns([3, 1])
    with col_search:
        query = st.text_input("", placeholder="Search a name… e.g. Olivia, James, Aurora", label_visibility="collapsed")
    with col_sex:
        sex_choice = st.selectbox("", ["Girls (F)", "Boys (M)", "Both"], label_visibility="collapsed")

    sex_map = {"Girls (F)": ["F"], "Boys (M)": ["M"], "Both": ["F", "M"]}
    sexes = sex_map[sex_choice]

    if not query:
        # ── Landing: trending names ───────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Trending right now</p>', unsafe_allow_html=True)

        latest_year = df["year"].max()
        top = df[(df["year"] == latest_year) & (df["sex"].isin(sexes))].sort_values("count", ascending=False).head(20)
        badges = "".join(f'<span class="name-badge">{n}</span>' for n in top["name"])
        st.markdown(f'<div>{badges}</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Rising names (last 10 years)</p>', unsafe_allow_html=True)

        recent = df[(df["year"] >= latest_year - 9) & (df["sex"].isin(sexes))]
        growth = recent.groupby("name").apply(
            lambda g: (g[g["year"] == g["year"].max()]["count"].sum() /
                       max(g[g["year"] == g["year"].min()]["count"].sum(), 1)) - 1
        ).sort_values(ascending=False)
        # Filter to names with at least 500 babies in latest year
        popular_now = df[(df["year"] == latest_year) & (df["sex"].isin(sexes))]
        popular_now = set(popular_now[popular_now["count"] >= 500]["name"])
        rising = [n for n in growth.index if n in popular_now][:15]
        badges2 = "".join(f'<span class="name-badge">{n}</span>' for n in rising)
        st.markdown(f'<div>{badges2}</div>', unsafe_allow_html=True)
        return

    # ── Results page ──────────────────────────────────────────────────────────
    name = query.strip().title()
    matches = df[df["name"].str.lower() == name.lower()]

    if matches.empty:
        st.warning(f"No data found for **{name}**. Check the spelling or try another name.")
        return

    # Filter by sex
    matches = matches[matches["sex"].isin(sexes)]
    if matches.empty:
        st.info(f"**{name}** exists in the data but not for the selected gender. Try 'Both'.")
        return

    # If both sexes, show combined + split
    show_sexes = matches["sex"].unique().tolist()

    st.markdown(f"<br>", unsafe_allow_html=True)

    for sx in show_sexes:
        sub = matches[matches["sex"] == sx].sort_values("year")
        sex_label = "Girl" if sx == "F" else "Boy"

        # Stats
        peak_yr, peak_cnt = get_peak(sub)
        latest_yr   = sub["year"].max()
        latest_cnt  = int(sub[sub["year"] == latest_yr]["count"].values[0])
        latest_rank = int(sub[sub["year"] == latest_yr]["rank"].values[0])
        total_ever  = int(sub["count"].sum())
        direction   = trend_direction(sub)
        trend_label = {"rising": "↑ Rising", "falling": "↓ Fading", "flat": "→ Steady"}[direction]
        trend_class = {"rising": "trend-up", "falling": "trend-down", "flat": "trend-flat"}[direction]

        # Name heading + heart button
        is_saved = any(n["name"] == name and n["sex"] == sx for n in st.session_state.namebook)
        h_col, btn_col = st.columns([5, 1])
        with h_col:
            st.markdown(f"### {name} &nbsp;<small style='font-size:1rem;color:#aaa;font-family:sans-serif'>as a {sex_label}'s name</small>", unsafe_allow_html=True)
        with btn_col:
            heart_label = "♥ Saved" if is_saved else "♡ Save"
            if st.button(heart_label, key=f"heart_{name}_{sx}"):
                if is_saved:
                    st.session_state.namebook = [
                        n for n in st.session_state.namebook
                        if not (n["name"] == name and n["sex"] == sx)
                    ]
                else:
                    st.session_state.namebook.append({
                        "name": name,
                        "sex": sx,
                        "rank": latest_rank,
                        "trend": direction,
                    })
                save_namebook(st.session_state.namebook)
                st.rerun()

        # Stat row
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.markdown(f'<div class="stat-card"><div class="stat-number">{latest_cnt:,}</div><div class="stat-label">Babies in {latest_yr}</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="stat-card"><div class="stat-number">#{latest_rank:,}</div><div class="stat-label">Rank in {latest_yr}</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="stat-card"><div class="stat-number">{peak_yr}</div><div class="stat-label">Peak Year</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="stat-card"><div class="stat-number">{peak_cnt:,}</div><div class="stat-label">Peak Count</div></div>', unsafe_allow_html=True)
        c5.markdown(f'<div class="stat-card"><div class="stat-number"><span class="{trend_class}">{trend_label}</span></div><div class="stat-label">10-yr Trend</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Trend chart
        st.markdown('<p class="section-label">Popularity over time (1880 – present)</p>', unsafe_allow_html=True)
        st.plotly_chart(make_trend_chart(sub, name), use_container_width=True)

        # Fun fact
        decade = peak_decade(peak_yr)
        st.markdown(f"> **Name nerd note:** *{name}* was most popular in the **{decade}s**, peaking at **{peak_cnt:,}** babies in **{peak_yr}**. "
                    f"That represented **{sub[sub['year']==peak_yr]['pct'].values[0]:.2f}%** of all {sex_label.lower()}s born that year.")

        st.markdown("---")

        # ── Similar names ─────────────────────────────────────────────────────
        st.markdown("### You might also love…")

        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown('<p class="section-label">Sounds similar</p>', unsafe_allow_html=True)
            sound_names = sound_similar(name, df, sx)
            if sound_names:
                for n2 in sound_names:
                    sub2 = df[(df["name"] == n2) & (df["sex"] == sx)]
                    d2   = trend_direction(sub2)
                    tl   = {"rising": "↑ Rising", "falling": "↓ Fading", "flat": "→ Steady"}[d2]
                    tc   = {"rising": "trend-up",  "falling": "trend-down",  "flat": "trend-flat"}[d2]
                    render_sug_card(n2, sx, f'<span class="{tc}">{tl}</span>', "sound", df)
            else:
                st.write("No phonetic matches found.")

        with col_b:
            st.markdown('<p class="section-label">Same era</p>', unsafe_allow_html=True)
            era_names = era_similar(name, sx, df)
            if era_names:
                for n2 in era_names:
                    sub2 = df[(df["name"] == n2) & (df["sex"] == sx)]
                    d2   = trend_direction(sub2)
                    tl   = {"rising": "↑ Rising", "falling": "↓ Fading", "flat": "→ Steady"}[d2]
                    tc   = {"rising": "trend-up",  "falling": "trend-down",  "flat": "trend-flat"}[d2]
                    render_sug_card(n2, sx, f'Peaked in the {peak_decade(peak_yr)}s &nbsp;·&nbsp; <span class="{tc}">{tl}</span>', "era", df)
            else:
                st.write("No era matches found.")

        with col_c:
            st.markdown('<p class="section-label">Similar trend shape</p>', unsafe_allow_html=True)
            traj_names = trajectory_similar(name, sx, pivot)
            if traj_names:
                for n2 in traj_names:
                    sub2 = df[(df["name"] == n2) & (df["sex"] == sx)]
                    d2   = trend_direction(sub2)
                    tl   = {"rising": "↑ Rising", "falling": "↓ Fading", "flat": "→ Steady"}[d2]
                    tc   = {"rising": "trend-up",  "falling": "trend-down",  "flat": "trend-flat"}[d2]
                    render_sug_card(n2, sx, f'Rides the same wave &nbsp;·&nbsp; <span class="{tc}">{tl}</span>', "traj", df)
            else:
                st.write("No trajectory matches found.")

        st.markdown("<br><br>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
