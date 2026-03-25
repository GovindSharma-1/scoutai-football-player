import json
import os
import pickle
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor


# ----------------------------- OOP Core ----------------------------- #
class PlayerScout:
    """
    PlayerScout loads the dataset, preprocesses features, trains GradientBoostingRegressor models,
    and persists models + preprocessing metadata to SQLite (scout.db).

    The class follows the required method contract:
      - __init__
      - load_data()
      - preprocess_data()
      - train_model()
      - predict_rating_and_value(features)
      - save_to_sqlite() and load_from_sqlite()
    """

    def __init__(self, csv_path: str = "players_19.csv", db_path: str = "scout.db"):
        self.csv_path = csv_path
        self.db_path = db_path

        self.df: Optional[pd.DataFrame] = None
        self.selected_features: Optional[List[str]] = None

        # Scaling metadata (computed in preprocess_data; loaded from SQLite in load_from_sqlite)
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_scale: Optional[np.ndarray] = None

        # Two models: one for Overall, one for Value in Euros
        self.overall_model: Optional[GradientBoostingRegressor] = None
        self.value_model: Optional[GradientBoostingRegressor] = None

        # Distribution thresholds for verdicts
        self.overall_p75: Optional[float] = None
        self.value_p75: Optional[float] = None

        # Prepared training arrays
        self._X_scaled: Optional[np.ndarray] = None
        self._y_overall: Optional[np.ndarray] = None
        self._y_value: Optional[np.ndarray] = None

    def load_data(self) -> None:
        """Load players_19.csv using Pandas."""
        self.df = pd.read_csv(self.csv_path)

    def _coerce_euros_to_number(self, series: pd.Series) -> pd.Series:
        """
        Convert dataset "Value" column to numeric Euros.
        Supports values like "€12M", "12000000", or floats.
        """
        if series.dtype.kind in {"i", "u", "f"}:
            return pd.to_numeric(series, errors="coerce")

        s = series.astype(str).str.strip()
        s = s.str.replace("€", "", regex=False).str.replace("EUR", "", regex=False).str.strip()

        def parse_money(x: str) -> float:
            if x.lower() in {"nan", "none", ""}:
                return np.nan
            mult = 1.0
            if x.endswith("M"):
                mult = 1_000_000.0
                x = x[:-1]
            elif x.endswith("K"):
                mult = 1_000.0
                x = x[:-1]
            # Some datasets store commas
            x = x.replace(",", "")
            try:
                return float(x) * mult
            except ValueError:
                return np.nan

        return s.map(parse_money)

    def preprocess_data(self) -> None:
        """
        Heavy preprocessing with Pandas + NumPy:
          - Clean/validate target columns
          - Select key attributes (Pace, Shooting, Passing, Dribbling, Defending, Physical, etc.)
          - Fill missing values
          - Scaling using NumPy (mean/std)
          - Feature selection (choose top correlated features for Overall)
        """
        if self.df is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")

        df = self.df.copy()

        # Normalize all columns to lowercase snake_case for FIFA 19 compatibility.
        # Example: "Weak Foot" -> "weak_foot", "StandingTackle" -> "standingtackle".
        normalized_cols = []
        for c in df.columns:
            c_norm = str(c).strip().lower().replace(" ", "_")
            normalized_cols.append(c_norm)
        df.columns = normalized_cols

        # --- Identify targets ---
        overall_col_candidates = [c for c in df.columns if c == "overall"]
        if not overall_col_candidates:
            raise ValueError("Could not find target column 'Overall' in players_19.csv.")
        overall_col = overall_col_candidates[0]

        value_col_candidates = [c for c in df.columns if c == "value"]
        if not value_col_candidates:
            raise ValueError("Could not find target column 'Value' in players_19.csv.")
        value_col = value_col_candidates[0]

        df[overall_col] = pd.to_numeric(df[overall_col], errors="coerce")
        df[value_col] = self._coerce_euros_to_number(df[value_col])

        # Drop rows that can't contribute to training
        df = df.dropna(subset=[overall_col, value_col]).reset_index(drop=True)

        # --- Candidate features ---
        # Fixed column names for FIFA 19 dataset
        selected_features = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]

        # Build missing aggregate attributes using FIFA 19 component stats.
        # This keeps the requested selected_features exact, even when source file
        # stores only underlying technical attributes.
        if "pace" not in df.columns:
            pace_parts = [c for c in ["acceleration", "sprintspeed"] if c in df.columns]
            if pace_parts:
                df["pace"] = df[pace_parts].mean(axis=1)

        if "shooting" not in df.columns:
            shooting_parts = [c for c in ["finishing", "shotpower", "longshots", "volleys", "positioning", "penalties"] if c in df.columns]
            if shooting_parts:
                df["shooting"] = df[shooting_parts].mean(axis=1)

        if "passing" not in df.columns:
            passing_parts = [c for c in ["shortpassing", "longpassing", "crossing", "vision", "curve", "fkaccuracy"] if c in df.columns]
            if passing_parts:
                df["passing"] = df[passing_parts].mean(axis=1)

        if "defending" not in df.columns:
            defending_parts = [c for c in ["marking", "standingtackle", "slidingtackle", "interceptions", "headingaccuracy"] if c in df.columns]
            if defending_parts:
                df["defending"] = df[defending_parts].mean(axis=1)

        if "physic" not in df.columns:
            physic_parts = [c for c in ["strength", "stamina", "jumping", "aggression"] if c in df.columns]
            if physic_parts:
                df["physic"] = df[physic_parts].mean(axis=1)

        # Add "etc." features commonly available in FIFA-like datasets
        extra_candidates = [
            "acceleration",
            "sprintspeed",
            "finishing",
            "longshots",
            "volleys",
            "vision",
            "crossing",
            "fkaccuracy",
            "curve",
            "longpassing",
            "ballcontrol",
            "agility",
            "balance",
            "reactions",
            "shotpower",
            "jumping",
            "stamina",
            "strength",
            "aggression",
            "interceptions",
            "headingaccuracy",
            "marking",
            "standingtackle",
            "slidingtackle",
            "skill_moves",
            "weak_foot",
            "age",
            "height",
            "weight",
        ]

        candidate_features = [c for c in selected_features + extra_candidates if c in df.columns]
        if len(candidate_features) < 6:
            raise ValueError(
                "Not enough required attribute columns found. "
                "Expected at least the key set: pace, shooting, passing, dribbling, defending, physic."
            )

        # Fill missing feature values using robust statistics (median)
        for c in candidate_features:
            if not pd.api.types.is_numeric_dtype(df[c]):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c] = df[c].fillna(df[c].median())

        # --- Feature selection ---
        # Always enforce FIFA 19 lowercase feature schema for consistency.
        self.selected_features = selected_features

        # --- Create training arrays ---
        X = df[self.selected_features].to_numpy(dtype=np.float64)
        y_overall = df[overall_col].to_numpy(dtype=np.float64)
        y_value = df[value_col].to_numpy(dtype=np.float64)

        # --- Scaling (NumPy mean/std) ---
        # Even though GradientBoosting doesn't require scaling, requirement asks for scaling.
        # We'll scale so predictions are consistent and easier to compare for the UI.
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        # Avoid division by zero for constant columns
        scale = np.where(scale < 1e-12, 1.0, scale)
        self.scaler_mean = mean
        self.scaler_scale = scale

        X_scaled = (X - self.scaler_mean) / self.scaler_scale

        self._X_scaled = X_scaled
        self._y_overall = y_overall
        self._y_value = y_value
        self.df = df

        # --- Verdict thresholds (for "Transfer Ready?") ---
        self.overall_p75 = float(np.nanpercentile(y_overall, 75))
        self.value_p75 = float(np.nanpercentile(y_value, 75))

    def train_model(self) -> None:
        """Train two GradientBoostingRegressor models: Overall and Market Value (Euros)."""
        if self._X_scaled is None or self._y_overall is None or self._y_value is None:
            raise RuntimeError("Preprocess first. Call preprocess_data() before train_model().")

        # GradientBoostingRegressor generally benefits from enough estimators for tabular signals.
        base_kwargs = dict(
            random_state=42,
            n_estimators=350,
            learning_rate=0.05,
            max_depth=3,
            subsample=1.0,
        )

        overall_model = GradientBoostingRegressor(**base_kwargs)
        value_model = GradientBoostingRegressor(**base_kwargs)

        overall_model.fit(self._X_scaled, self._y_overall)
        value_model.fit(self._X_scaled, self._y_value)

        self.overall_model = overall_model
        self.value_model = value_model

    def predict_rating_and_value(self, features: Dict[str, Any]) -> Tuple[float, float]:
        """
        Predict Overall rating and Market Value in Euros.

        features: dict mapping from attribute name -> numeric value.
        Returns: (predicted_overall, predicted_value_eur)
        """
        if self.overall_model is None or self.value_model is None:
            raise RuntimeError("Models not trained/loaded. Call train_model() or load_from_sqlite().")
        if self.selected_features is None or self.scaler_mean is None or self.scaler_scale is None:
            raise RuntimeError("Preprocessing metadata missing. Call preprocess_data() first.")

        # Build input vector in the exact selected feature order
        x_raw = []
        for col in self.selected_features:
            v = features.get(col, None)
            if v is None:
                raise ValueError(f"Missing feature '{col}' for prediction.")
            x_raw.append(float(v))

        x_raw = np.array(x_raw, dtype=np.float64)
        x_scaled = (x_raw - self.scaler_mean) / self.scaler_scale
        x_scaled = x_scaled.reshape(1, -1)

        overall_pred = float(self.overall_model.predict(x_scaled)[0])
        value_pred = float(self.value_model.predict(x_scaled)[0])

        # Clean predictions for display
        overall_pred = float(np.clip(overall_pred, 0, 99))
        value_pred = float(max(0.0, value_pred))

        return overall_pred, value_pred

    def save_to_sqlite(self) -> None:
        """
        Persist models + preprocessing metadata into `scout.db`.

        SQLite stores Python objects via pickling into BLOB columns.
        """
        if self.overall_model is None or self.value_model is None:
            raise RuntimeError("Train models before calling save_to_sqlite().")
        if self.selected_features is None or self.scaler_mean is None or self.scaler_scale is None:
            raise RuntimeError("Preprocess metadata missing.")

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS models (
                model_name TEXT PRIMARY KEY,
                model_blob BLOB NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value_text TEXT NOT NULL
            )
            """
        )

        def upsert_model(name: str, model_obj: Any) -> None:
            blob = pickle.dumps(model_obj)
            cur.execute(
                "INSERT OR REPLACE INTO models(model_name, model_blob) VALUES(?, ?)",
                (name, blob),
            )

        upsert_model("overall_model", self.overall_model)
        upsert_model("value_model", self.value_model)

        meta = {
            "selected_features": self.selected_features,
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_scale": self.scaler_scale.tolist(),
            "overall_p75": self.overall_p75,
            "value_p75": self.value_p75,
        }
        for k, v in meta.items():
            cur.execute(
                "INSERT OR REPLACE INTO meta(key, value_text) VALUES(?, ?)",
                (k, json.dumps(v)),
            )

        conn.commit()
        conn.close()

    def load_from_sqlite(self) -> None:
        """Load models + preprocessing metadata from `scout.db`."""
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"SQLite DB not found at: {self.db_path}")

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute("SELECT model_blob FROM models WHERE model_name = ?", ("overall_model",))
        row = cur.fetchone()
        if row is None:
            conn.close()
            raise FileNotFoundError("Models not found in scout.db.")
        self.overall_model = pickle.loads(row[0])

        cur.execute("SELECT model_blob FROM models WHERE model_name = ?", ("value_model",))
        row = cur.fetchone()
        if row is None:
            conn.close()
            raise FileNotFoundError("Value model not found in scout.db.")
        self.value_model = pickle.loads(row[0])

        cur.execute("SELECT key, value_text FROM meta")
        meta_rows = cur.fetchall()
        meta = {k: json.loads(v) for (k, v) in meta_rows}

        self.selected_features = meta.get("selected_features", None)
        self.scaler_mean = np.array(meta.get("scaler_mean", []), dtype=np.float64)
        self.scaler_scale = np.array(meta.get("scaler_scale", []), dtype=np.float64)
        self.overall_p75 = meta.get("overall_p75", None)
        self.value_p75 = meta.get("value_p75", None)

        conn.close()

    # ----------------- SQLite scouting history (UI) ----------------- #
    def _ensure_history_table(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS scouting_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                features_json TEXT NOT NULL,
                predicted_overall REAL NOT NULL,
                predicted_value_eur REAL NOT NULL,
                verdict TEXT NOT NULL
            )
            """
        )
        conn.commit()
        conn.close()

    def save_scouting_event(
        self, features: Dict[str, Any], predicted_overall: float, predicted_value_eur: float, verdict: str
    ) -> None:
        """Persist simulator results into SQLite table for 'Scouting History'."""
        self._ensure_history_table()
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO scouting_history(timestamp_utc, features_json, predicted_overall, predicted_value_eur, verdict)
            VALUES(?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                json.dumps(features),
                float(predicted_overall),
                float(predicted_value_eur),
                verdict,
            ),
        )
        conn.commit()
        conn.close()

    def load_scouting_history(self, limit: int = 50) -> pd.DataFrame:
        """Read scouting_history rows for display."""
        self._ensure_history_table()
        conn = sqlite3.connect(self.db_path)
        df_hist = pd.read_sql_query(
            "SELECT * FROM scouting_history ORDER BY id DESC LIMIT ?",
            conn,
            params=(int(limit),),
        )
        conn.close()
        return df_hist


# ----------------------------- UI Helpers ----------------------------- #
def _neon_css() -> str:
    return """
    <style>
      :root{
        --bg: #070a0d;
        --panel: rgba(10, 15, 22, 0.88);
        --panel-2: rgba(13, 20, 29, 0.70);
        --text: rgba(255,255,255,0.92);
        --muted: rgba(255,255,255,0.62);
        --neon: #39ff14;
        --neon-2: #00ffa8;
        --warn: #ffcc00;
        --danger: #ff375f;
        --shadow: 0 20px 60px rgba(0,0,0,0.55);
      }
      html, body, [class*="stApp"]{
        background: radial-gradient(1000px 600px at 15% 10%, rgba(57,255,20,0.12), transparent 60%),
                    radial-gradient(900px 500px at 85% 20%, rgba(0,255,168,0.10), transparent 55%),
                    linear-gradient(180deg, #05070a 0%, #070a0d 100%);
        color: var(--text);
      }
      .scout-panel{
        background: var(--panel);
        border: 1px solid rgba(57,255,20,0.20);
        border-radius: 18px;
        padding: 16px;
        box-shadow: var(--shadow);
      }
      .scout-title{
        font-size: 34px;
        font-weight: 850;
        letter-spacing: 0.2px;
      }
      .neon-border{
        border: 1px solid rgba(57,255,20,0.28);
        box-shadow: 0 0 0 1px rgba(57,255,20,0.05), 0 0 40px rgba(57,255,20,0.12);
      }
      .neon-badge{
        display: inline-block;
        padding: 8px 12px;
        border-radius: 999px;
        background: rgba(57,255,20,0.12);
        border: 1px solid rgba(57,255,20,0.36);
        color: rgba(255,255,255,0.92);
        font-weight: 800;
      }
      .muted{
        color: var(--muted);
      }
      .big-number{
        font-size: 42px;
        font-weight: 950;
        color: var(--neon);
      }
      .stSlider label, .stNumberInput label{
        color: rgba(255,255,255,0.86);
        font-weight: 700;
      }
      /* Improve sidebar contrast */
      section[data-testid="stSidebar"]{
        background: rgba(0,0,0,0.35) !important;
        border-left: 1px solid rgba(57,255,20,0.12);
      }
    </style>
    """


def _radar_figure(values: Dict[str, float], reference: Optional[Dict[str, float]] = None, title: str = "Radar") -> go.Figure:
    categories = list(values.keys())
    r_values = [values[c] for c in categories]
    ref_values = None
    if reference is not None:
        ref_values = [reference.get(c, np.nan) for c in categories]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=r_values,
            theta=categories,
            fill="toself",
            name="Scout Input",
            line=dict(color="#39ff14", width=3),
            fillcolor="rgba(57,255,20,0.18)",
        )
    )
    if ref_values is not None:
        fig.add_trace(
            go.Scatterpolar(
                r=ref_values,
                theta=categories,
                name="Club Baseline",
                line=dict(color="#00ffa8", width=2, dash="dash"),
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(color="white", size=16)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color="white")),
            angularaxis=dict(tickfont=dict(color="white")),
        ),
    )
    return fig


def _transfer_verdict(pred_overall: float, pred_value_eur: float, scout: PlayerScout) -> str:
    """
    Create a simple, explainable verdict using dataset percentiles.
    """
    overall_thr = scout.overall_p75 if scout.overall_p75 is not None else 78
    value_thr = scout.value_p75 if scout.value_p75 is not None else 15_000_000
    if pred_overall >= overall_thr and pred_value_eur >= value_thr:
        return "Transfer Ready"
    if pred_overall >= overall_thr or pred_value_eur >= value_thr:
        return "Worth Scouting"
    return "Watchlist"


@st.cache_resource(show_spinner=False)
def get_scout_resource(csv_path: str = "players_19.csv", db_path: str = "scout.db") -> PlayerScout:
    scout = PlayerScout(csv_path=csv_path, db_path=db_path)

    # Load data (Pandas requirement)
    try:
        scout.load_data()
    except FileNotFoundError:
        # UI fallback so the app still runs; in real usage, place players_19.csv beside app.py.
        st.warning(
            "Could not find `players_19.csv` in the project folder. "
            "The app will run with a small synthetic dataset so you can explore the UI."
        )
        rng = np.random.default_rng(42)
        n = 350
        df = pd.DataFrame(
            {
                "Overall": rng.integers(55, 92, size=n),
                "Value": rng.integers(1_000_000, 60_000_000, size=n),
                "pace": rng.integers(50, 95, size=n),
                "shooting": rng.integers(45, 92, size=n),
                "passing": rng.integers(50, 93, size=n),
                "dribbling": rng.integers(45, 92, size=n),
                "defending": rng.integers(40, 90, size=n),
                "physic": rng.integers(45, 95, size=n),
                "age": rng.integers(17, 36, size=n),
                "Skill Moves": rng.integers(1, 5, size=n),
                "weak_foot": rng.integers(1, 5, size=n),
                "height": rng.integers(160, 198, size=n),
                "weight": rng.integers(60, 105, size=n),
            }
        )
        scout.df = df

    # Load pretrained models if available; otherwise train.
    trained_ok = False
    try:
        scout.load_from_sqlite()
        trained_ok = True
    except Exception:
        trained_ok = False

    # Preprocess always (for EDA + ensure scaling/features exist in-memory)
    scout.preprocess_data()

    model_dim_mismatch = (
        scout.overall_model is not None
        and hasattr(scout.overall_model, "n_features_in_")
        and scout.selected_features is not None
        and int(scout.overall_model.n_features_in_) != len(scout.selected_features)
    )

    if not trained_ok or scout.overall_model is None or scout.value_model is None or model_dim_mismatch:
        scout.train_model()
        scout.save_to_sqlite()

    return scout


def _format_eur(value: float) -> str:
    # Friendly formatting for large numbers.
    v = float(value)
    if v >= 1_000_000_000:
        return f"€{v/1_000_000_000:.2f}B"
    if v >= 1_000_000:
        return f"€{v/1_000_000:.2f}M"
    if v >= 1_000:
        return f"€{v/1_000:.0f}K"
    return f"€{v:.0f}"


# ----------------------------- App ----------------------------- #
st.set_page_config(page_title="ScoutAI ⚽", page_icon="⚽", layout="wide")
st.markdown(_neon_css(), unsafe_allow_html=True)


GITHUB_LINK = "https://github.com/your-username/scoutai"  # <-- replace with your real repo

with st.sidebar:
    st.markdown('<div class="scout-title">ScoutAI ⚽</div>', unsafe_allow_html=True)
    st.caption("AI Football Player Scout & Market Value Predictor")
    st.markdown("### Technologies")
    st.markdown("- Python")
    st.markdown("- Streamlit")
    st.markdown("- Pandas, NumPy")
    st.markdown("- Plotly")
    st.markdown("- scikit-learn (GradientBoostingRegressor)")
    st.markdown("- SQLite (model + history persistence)")
    st.markdown("")
    st.markdown(f"[GitHub Repository]({GITHUB_LINK})")


st.markdown(
    """
    <div class="scout-panel neon-border">
      <div style="display:flex; align-items:baseline; justify-content:space-between; gap:20px;">
        <div>
          <div class="scout-title">AI Scouting, Club-Level Precision</div>
          <div class="muted" style="margin-top:6px;">
            Neon-dark scouting room for campus placements: explore, simulate, predict, and log history.
          </div>
        </div>
        <div style="text-align:right; font-size:42px; line-height:1;">
          ⚽️ 🔥 🧠 📈
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1) Explore Players",
        "2) Scout Simulator",
        "3) Live Prediction",
        "4) Scouting History",
    ]
)

scout = get_scout_resource()


def _prepare_player_baseline(scout_obj: PlayerScout) -> Dict[str, float]:
    """
    Build a "club baseline" for the radar chart:
    - Use selected_features that look like core attributes if available
    - Otherwise fall back to the selected feature list
    """
    if scout_obj.selected_features is None or scout_obj.df is None:
        return {}

    preferred = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]
    # Keep radar focused on the most meaningful scouting attributes
    radar_feats = [f for f in preferred if f in scout_obj.selected_features] or scout_obj.selected_features[:6]
    baseline = {}
    for f in radar_feats:
        if f in scout_obj.df.columns and pd.api.types.is_numeric_dtype(scout_obj.df[f]):
            baseline[f] = float(scout_obj.df[f].median())
        else:
            baseline[f] = 60.0
    return baseline


baseline_attrs = _prepare_player_baseline(scout)


# ----------------------------- Tab 1: EDA ----------------------------- #
with tab1:
    st.markdown('<div class="scout-panel">', unsafe_allow_html=True)
    st.subheader("Explore Players (EDA)")
    st.caption("Interactive Plotly charts tuned for scouting signals.")

    df = scout.df if scout.df is not None else pd.DataFrame()
    if df.empty:
        st.info("No data loaded.")
    else:
        # Identify likely columns
        value_col = "Value" if "Value" in df.columns else next((c for c in df.columns if str(c).lower() == "value"), None)
        overall_col = "Overall" if "Overall" in df.columns else next((c for c in df.columns if str(c).lower() == "overall"), None)
        position_col = next((c for c in df.columns if str(c).lower() in {"position", "pos", "position_name"}), None)

        # Core attributes for EDA charts
        radar_set = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]
        radar_present = [c for c in radar_set if c in df.columns]

        st.markdown("### 1) Overall Rating Distribution")
        fig_overall = px.histogram(
            df,
            x=overall_col,
            nbins=26,
            color_discrete_sequence=["#39ff14"],
            template="plotly_dark",
        )
        fig_overall.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
        )
        st.plotly_chart(fig_overall, use_container_width=True)

        st.markdown("### 2) Market Value vs Overall (Scouting Trade-off)")
        if value_col is not None:
            if position_col is not None:
                fig_scatter = px.scatter(
                    df,
                    x=overall_col,
                    y=value_col,
                    color=position_col,
                    size=None,
                    opacity=0.75,
                    template="plotly_dark",
                    title="Overall vs Market Value",
                )
            else:
                fig_scatter = px.scatter(
                    df,
                    x=overall_col,
                    y=value_col,
                    opacity=0.75,
                    template="plotly_dark",
                    title="Overall vs Market Value",
                )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Value column not found; skipping this chart.")

        st.markdown("### 3) Correlation Heatmap (Top Signals)")
        # Correlation heatmap across selected features or core radar features.
        heat_cols = scout.selected_features[:10] if scout.selected_features is not None else radar_present[:10]
        heat_cols = [c for c in heat_cols if c in df.columns]
        if len(heat_cols) >= 3:
            corr = df[heat_cols].corr(numeric_only=True)
            fig_heat = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale=["#0b1220", "#39ff14"],
                template="plotly_dark",
            )
            fig_heat.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
            )
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("Not enough numeric columns for a correlation heatmap.")

        st.markdown("### 4) Top 10 Players by Value")
        if value_col is not None and overall_col is not None:
            top = df.sort_values(by=value_col, ascending=False).head(10)
            fig_top = px.bar(
                top,
                x=top.index.astype(str),
                y=value_col,
                color=overall_col,
                color_continuous_scale=["#00ffa8", "#39ff14"],
                template="plotly_dark",
            )
            fig_top.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                xaxis_title="Player (rank)",
                yaxis_title="Value (Euros)",
                showlegend=False,
            )
            st.plotly_chart(fig_top, use_container_width=True)

        st.markdown("### 5) Attribute Box Plots (Scouting Consistency)")
        if len(radar_present) >= 3:
            fig_box = make_subplots(rows=1, cols=1)
            # Plotly Express box chart is simpler; use it for a gorgeous interactive view.
            fig_box = px.box(
                df,
                y=radar_present,
                points=False,
                template="plotly_dark",
                color_discrete_sequence=["#39ff14"] * len(radar_present),
            )
            fig_box.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                showlegend=False,
            )
            st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.info("Core attribute columns not found; skipping box plots.")

        st.markdown("### 6) Club Baseline Radar (Median Attribute Profile)")
        if len(baseline_attrs) >= 3:
            radar_vals = {k: float(v) for k, v in baseline_attrs.items()}
            fig_radar = _radar_figure(radar_vals, reference=None, title="Club Baseline (Median)")
            st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------- Tab 2: Simulator ----------------------------- #
with tab2:
    st.markdown('<div class="scout-panel">', unsafe_allow_html=True)
    st.subheader("Scout Simulator")
    st.caption("Move the sliders like a club analyst. The model responds instantly.")

    # Slider defaults from baseline (median). If feature missing, fallback to 60.
    preferred = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]
    radar_keys = [k for k in preferred if k in scout.selected_features] or preferred

    # Make sure the sliders include all core attributes for premium UX.
    slider_keys = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]
    slider_keys = [k for k in slider_keys if (scout.df is not None and k in scout.df.columns) or k in (scout.selected_features or [])]  # keep consistent
    if len(slider_keys) < 6:
        slider_keys = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]

    st.markdown("### Key Attributes")
    # Two-row layout for a modern feel.
    cols = st.columns(3)
    sim_values: Dict[str, float] = {}
    for i, key in enumerate(slider_keys[:6]):
        with cols[i % 3]:
            default_val = baseline_attrs.get(key, 65.0)
            sim_values[key] = float(
                st.slider(
                    label=key,
                    min_value=0,
                    max_value=99,
                    value=int(default_val),
                    step=1,
                )
            )

    # Additional attributes (optional) if those are in selected_features
    extra_keys = []
    if scout.selected_features is not None:
        for k in scout.selected_features:
            if k not in sim_values and k in (scout.df.columns if scout.df is not None else []):
                # Keep it limited; too many sliders hurts UX.
                extra_keys.append(k)
        extra_keys = extra_keys[:4]  # max 4 extra sliders

    if extra_keys:
        st.markdown("### Fine-Tune (Optional)")
        extra_cols = st.columns(len(extra_keys))
        for idx, key in enumerate(extra_keys):
            with extra_cols[idx]:
                median_val = float(scout.df[key].median()) if scout.df is not None else 60.0
                # Use a broad range; we rely on scaling during prediction.
                min_v = int(max(0, np.floor(median_val - 25)))
                max_v = int(min(99, np.ceil(median_val + 25)))
                # For Age/height/weight, 0-99 might be wrong; keep the raw observed range if available.
                if scout.df is not None:
                    min_v = int(np.nanpercentile(scout.df[key], 5))
                    max_v = int(np.nanpercentile(scout.df[key], 95))
                min_v = min_v if min_v < max_v else 0
                max_v = max_v if max_v > min_v else 99
                sim_values[key] = float(st.slider(label=key, min_value=min_v, max_value=max_v, value=int(median_val)))

    # Build a feature vector for prediction using the selected feature list.
    # For missing slider keys (features selected but not present in the simulator), use dataset median.
    if scout.selected_features is not None and scout.df is not None:
        for feat in scout.selected_features:
            if feat not in sim_values:
                sim_values[feat] = float(scout.df[feat].median())

    st.markdown(
        """
        <div class="muted">
          Tip: Go to <b>Live Prediction</b> to see the radar chart, verdict, and save it to Scouting History.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state["scout_sim_values"] = sim_values
    st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------- Tab 3: Live Prediction ----------------------------- #
with tab3:
    st.markdown('<div class="scout-panel">', unsafe_allow_html=True)
    st.subheader("Live Prediction")
    st.caption("Your club-style scouting report updates from the simulator inputs.")

    sim_values = st.session_state.get("scout_sim_values", None)
    if sim_values is None:
        st.info("Open 'Scout Simulator' to generate inputs, then come back here for predictions.")
    else:
        # Predict
        pred_overall, pred_value_eur = scout.predict_rating_and_value(sim_values)

        verdict = _transfer_verdict(pred_overall, pred_value_eur, scout)

        st.markdown(
            f"""
            <div class="neon-border" style="padding:16px; border-radius:18px; background: rgba(10, 15, 22, 0.75);">
              <div style="display:flex; justify-content:space-between; gap:20px; align-items:flex-start;">
                <div>
                  <div class="neon-badge">{verdict}</div>
                  <div class="muted" style="margin-top:8px;">Predicted profile based on selected attributes.</div>
                </div>
                <div style="text-align:right;">
                  <div class="muted">Market Value</div>
                  <div class="big-number">{_format_eur(pred_value_eur)}</div>
                </div>
              </div>
              <div style="margin-top:12px; display:flex; gap:16px;">
                <div style="flex:1;">
                  <div class="muted">Overall Rating</div>
                  <div class="big-number">{pred_overall:.1f} / 99</div>
                </div>
                <div style="flex:1;">
                  <div class="muted">Input Confidence Lens</div>
                  <div class="muted" style="font-weight:700;">
                    Uses scaling + GradientBoostingRegressor trained on your dataset.
                  </div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Radar chart: input vs baseline (club median)
        radar_keys = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]
        radar_keys = [k for k in radar_keys if k in sim_values]
        radar_input = {k: float(sim_values.get(k, 0.0)) for k in radar_keys}
        radar_ref = {k: float(baseline_attrs.get(k, 60.0)) for k in radar_keys}
        fig_radar = _radar_figure(radar_input, reference=radar_ref, title="Attribute Radar (Input vs Baseline)")

        left, right = st.columns([1, 1.2])
        with left:
            st.plotly_chart(fig_radar, use_container_width=True)

        with right:
            st.markdown("### Scout Card")
            # Build a compact "card" of the selected core attributes
            core = ["pace", "shooting", "passing", "dribbling", "defending", "physic"]
            core = [c for c in core if c in sim_values]
            card_rows = []
            for c in core:
                card_rows.append(f"<tr><td style='padding:6px 10px; color:rgba(255,255,255,0.72);'>{c}</td>"
                                 f"<td style='padding:6px 10px; text-align:right; font-weight:900; color:#39ff14;'>{sim_values[c]:.0f}</td></tr>")
            html = (
                "<table style='width:100%; border-collapse:separate; border-spacing:0 6px;'>"
                + "".join(card_rows)
                + "</table>"
            )
            st.markdown(html, unsafe_allow_html=True)

            st.markdown("### Transfer Rationale")
            overall_thr = scout.overall_p75 if scout.overall_p75 is not None else 78
            value_thr = scout.value_p75 if scout.value_p75 is not None else 15_000_000
            st.markdown(
                f"""
                <div class="muted">
                  Dataset thresholds (75th percentile): Overall >= <b>{overall_thr:.1f}</b>,
                  Value >= <b>{_format_eur(value_thr)}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("### Save Result")
            if st.button("Save to Scouting History", type="primary"):
                # Save full feature vector (includes median-filled extras)
                scout.save_scouting_event(
                    features=sim_values,
                    predicted_overall=pred_overall,
                    predicted_value_eur=pred_value_eur,
                    verdict=verdict,
                )
                st.success("Saved to SQLite scouting history.")

    st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------- Tab 4: Scouting History ----------------------------- #
with tab4:
    st.markdown('<div class="scout-panel">', unsafe_allow_html=True)
    st.subheader("Scouting History (SQLite)")
    st.caption("Every saved scout report is stored in `scout.db` and shown here.")

    hist_df = scout.load_scouting_history(limit=50)
    if hist_df.empty:
        st.info("No scouting events yet. Run a prediction and click 'Save to Scouting History'.")
    else:
        # Light post-processing for display
        hist_df["timestamp_utc"] = hist_df["timestamp_utc"].astype(str)
        hist_df["predicted_overall"] = hist_df["predicted_overall"].astype(float)
        hist_df["predicted_value_eur"] = hist_df["predicted_value_eur"].astype(float)
        hist_df["value_pretty"] = hist_df["predicted_value_eur"].map(_format_eur)

        display_cols = ["id", "timestamp_utc", "verdict", "predicted_overall", "value_pretty", "features_json"]
        # To keep it readable, shorten features_json
        hist_df["features_json"] = hist_df["features_json"].apply(lambda s: (s[:180] + "...") if isinstance(s, str) and len(s) > 180 else s)
        st.dataframe(hist_df[display_cols], use_container_width=True, hide_index=True)

        # Quick insight chart
        st.markdown("### Value & Verdict Trends")
        chart = px.scatter(
            hist_df,
            x="predicted_overall",
            y="predicted_value_eur",
            color="verdict",
            template="plotly_dark",
            opacity=0.9,
        )
        chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
        )
        st.plotly_chart(chart, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------- requirements.txt ----------------------------- #
# requirements.txt
# 
