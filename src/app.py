from datetime import date, timedelta
from pathlib import Path
import sys

import folium
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

# Allow importing directly from src/clearsky.py regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clearsky as cs  # noqa: E402

st.set_page_config(
    page_title="ClearSky Texas",
    page_icon="✨",
    layout="wide",
)


@st.cache_data(ttl=1800, show_spinner=False)
def load_live_night(target_date_str: str):
    """Fetch live GFS + ECMWF + ICON forecasts for an upcoming night."""
    sites = cs.load_sites()
    night_df = cs.fetch_live_night(target_date_str, sites)
    return sites, night_df


def marker_color(rank_idx: int, cloud_pct: float) -> str:
    if rank_idx == 1:
        return "green"
    if cloud_pct <= 25:
        return "lightblue"
    if cloud_pct <= 55:
        return "orange"
    return "red"


def build_satellite_map(ranked_parks, sites_lookup, cloud_limit, moon_limit):
    # Centered on Texas so all 5 parks fit in one frame
    m = folium.Map(location=[30.6, -100.2], zoom_start=6, tiles=None)

    # Layer 1: NASA GIBS VIIRS Black Marble (nighttime city lights from space)
    folium.TileLayer(
        tiles="https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_Black_Marble/default/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.png",
        attr="Imagery &copy; NASA EOSDIS GIBS (VIIRS Black Marble)",
        name="Nighttime Lights (NASA VIIRS Black Marble)",
        max_native_zoom=8,
        max_zoom=18,
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)

    # Layer 2 (Default): Esri World Imagery (true satellite view, no API key required)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri — Source: Esri, Maxar, Earthstar Geographics",
        name="Satellite (Esri World Imagery)",
        overlay=False,
        control=True,
        show=True,
    ).add_to(m)

    # Plot each park with clickable forecast popup
    for i, row in enumerate(ranked_parks, start=1):
        site_meta = sites_lookup.loc[row["site_id"]]
        lat, lon = float(site_meta["lat"]), float(site_meta["lon"])
        win_str = cs.fmt_window(row["timestamp_utc"], row["end_utc"], row["timezone"])
        note = cs.park_note(row, cloud_limit, moon_limit, is_winner=(i == 1))
        is_top = i == 1

        popup_html = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, sans-serif; width: 235px; line-height: 1.4;">
            <div style="font-size: 14px; font-weight: 700; margin-bottom: 4px;">
                #{i} {row['name']}
            </div>
            <div style="font-size: 12px; color: #555; margin-bottom: 6px;">
                <b>Status:</b> {note}
            </div>
            <div style="font-size: 12px;">
                <b>Best Window:</b> {win_str}<br>
                <b>Clouds:</b> ~{row['cloud_mean']:.0f}% (worst hr {row['cloud_worst']:.0f}%)<br>
                <b>Moonlight:</b> {cs.short_moon(row)}<br>
                <b>Darkness:</b> #{int(row['darkness_rank'])} of 5 (SQM {row['sqm_2025']:.2f})
            </div>
        </div>
        """

        if is_top:
            folium.CircleMarker(
                location=[lat, lon],
                radius=22,
                color="#2ecc71",
                weight=2,
                fill=True,
                fill_color="#2ecc71",
                fill_opacity=0.22,
            ).add_to(m)

        folium.Marker(
            location=[lat, lon],
            tooltip=f"#{i} {row['name']} — ~{row['cloud_mean']:.0f}% clouds ({win_str})",
            popup=folium.Popup(popup_html, max_width=260),
            icon=folium.Icon(
                color=marker_color(i, row["cloud_mean"]),
                icon="star" if is_top else "info-sign",
                prefix="glyphicon",
            ),
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def plot_winner_timeline(night_df, winner):
    """Plot hourly predicted cloud cover (10 PM - 4 AM) with the best 2-hour window shaded."""
    sub = night_df.loc[night_df["site_id"] == winner["site_id"]].sort_values("timestamp_utc").copy()
    tz = winner["timezone"]
    sub["local_ts"] = sub["timestamp_utc"].dt.tz_convert(tz)
    labels = [t.strftime("%I %p").lstrip("0") for t in sub["local_ts"]]

    x = list(range(len(sub)))
    start_idx = x[sub["timestamp_utc"].tolist().index(winner["timestamp_utc"])]
    end_idx = x[sub["timestamp_utc"].tolist().index(winner["end_utc"])]

    fig, ax = plt.subplots(figsize=(7.5, 2.7), dpi=150)
    ax.axvspan(start_idx, end_idx, color="#2ecc71", alpha=0.20, label="Recommended 2-Hr Window")
    ax.plot(x, sub["pred_cloud"], marker="o", linewidth=2.2, color="#1b4f72", label="Ensemble Cloud Forecast")
    ax.fill_between(x, sub["pred_cloud"], 0, color="#5dade2", alpha=0.15)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Cloud Cover (%)", fontsize=9)
    ax.set_title(
        f"Overnight Forecast at {winner['name']} ({sub['local_ts'].iloc[0].strftime('%Z')})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    return fig



# MAIN UI


st.title("ClearSky Texas — Stargazing Map")
st.caption("Pick an upcoming night to find the clearest, darkest Texas park and 2-hour stargazing window.")

today = date.today()
max_live = today + timedelta(days=cs.MAX_LIVE_DAYS_AHEAD)

col_date, col_info = st.columns([1.2, 2.8])
with col_date:
    selected_date = st.date_input(
        "Observing Night",
        value=today,
        min_value=today,
        max_value=max_live,
    )

target_str = selected_date.isoformat()

with st.spinner(f"Fetching live forecasts for {selected_date:%b %d, %Y}..."):
    sites, night_df = load_live_night(target_str)

with col_info:
    st.markdown("**Forecast Engine:** `Open-Meteo Live Ensemble (GFS + ECMWF + ICON)`")
    st.caption(
        f"Live 7-night forecast window: {today:%b %d} – {max_live:%b %d, %Y}. "
    )

if night_df.empty:
    st.warning(f"No live forecast data was returned for {target_str}. Please try again shortly.")
    st.stop()

sessions = cs.build_candidate_sessions(night_df)
if sessions.empty:
    st.warning(f"No complete astronomically dark 2-hour sessions were found for {target_str}.")
    st.stop()

ranked_parks, n_cloud_parks, n_final_parks, cloud_limit, moon_limit = cs.rank_all_parks(sessions)
winner = ranked_parks[0]
sites_lookup = sites.set_index("site_id")
w_window = cs.fmt_window(winner["timestamp_utc"], winner["end_utc"], winner["timezone"])

if winner["cloud_mean"] > 50:
    st.warning("Heads up: Texas looks mostly cloudy on this night. Showing the clearest available option.")

# Top summary banner
m1, m2, m3, m4 = st.columns([1.4, 1.3, 1.1, 1.2])
m1.metric("Top Pick", winner["name"])
m2.metric("Best 2-Hr Window", w_window)
m3.metric("Forecast Clouds", f"~{winner['cloud_mean']:.0f}%")
m4.metric("Moonlight", cs.short_moon(winner))

st.info(f"**Why {winner['name']} won:** {cs.build_reason(n_cloud_parks, n_final_parks)}")

# Interactive Satellite Map + Nighttime Lights Toggle
st.subheader("Interactive Texas Satellite Map")
st.caption("Use the top-right layer button on the map to switch between Esri Satellite Imagery and NASA VIIRS Nighttime Lights.")
sat_map = build_satellite_map(ranked_parks, sites_lookup, cloud_limit, moon_limit)
st_folium(sat_map, use_container_width=True, height=520, returned_objects=[])

# Bottom section: 5-park comparison table + overnight timeline for the #1 pick
col_table, col_chart = st.columns([1.35, 1.0])

with col_table:
    st.subheader("All 5 Texas Parks Tonight")
    table_rows = []
    for i, row in enumerate(ranked_parks, start=1):
        table_rows.append({
            "Rank": f"#{i}",
            "Park": row["name"],
            "Best Window": cs.fmt_window(row["timestamp_utc"], row["end_utc"], row["timezone"]),
            "Clouds": f"~{row['cloud_mean']:.0f}%",
            "Moon Glare": cs.short_moon(row),
            "Darkness": f"#{int(row['darkness_rank'])} ({row['sqm_2025']:.2f})",
            "Note": cs.park_note(row, cloud_limit, moon_limit, is_winner=(i == 1)),
        })
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, use_container_width=True)

with col_chart:
    st.subheader("Hourly Cloud Window")
    fig = plot_winner_timeline(night_df, winner)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)