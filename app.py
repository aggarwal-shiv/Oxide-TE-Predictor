import streamlit as st
import numpy as np
import pandas as pd
import pickle
import json
import re
import os
from pathlib import Path
import plotly.graph_objects as go

# =============================================================================
# 1. PAGE AND VISUAL CONFIGURATION
# =============================================================================
st.set_page_config(page_title="Perovskite TE-Predictor", layout="wide")

st.markdown("""
<style>
    .stApp {
        background-color: #F4F7F9;
        font-family: Arial, sans-serif;
        color: #000000 !important;
    }
    .block-container {
        padding-top: 0rem !important;
        padding-bottom: 2rem !important;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1200px;
        margin: 0 auto;
    }
    div[data-testid="stVerticalBlock"] > div { gap: 0.5rem !important; }
    .custom-header {
        text-align: center;
        font-size: 36px;
        font-weight: 600;
        color: #0F172A;
        margin-top: 5px;
        margin-bottom: 5px;
        letter-spacing: 0px;
        font-family: Arial, sans-serif;
    }
    div[data-testid="stTextInput"] input {
        border: 5px solid #334155;
        border-right: none;
        border-radius: 10px 0 0 10px;
        text-align: center;
        font-weight: 700;
        color: #0F172A;
        font-size: 22px;
        height: 46px;
        background: #FFFFFF;
    }
    div.stButton > button {
        background-color: #0052CC;
        color: white;
        border: 5px solid #0052CC;
        border-radius: 0 10px 10px 0;
        font-weight: 500;
        height: 46px;
        width: 100%;
        font-size: 22px;
        letter-spacing: 0px;
    }
    div.stButton > button:hover {
        background-color: #003E99;
        border-color: #003E99;
    }
    .status-bar {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #F1F5F9;
        border-top: 2px solid #334155;
        color: #334155;
        text-align: left;
        padding: 8px 30px;
        font-size: 16px;
        font-weight: 700;
        z-index: 9999;
        font-family: Arial, sans-serif;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =============================================================================
# 2. MODEL AND DATA CONFIGURATION
# =============================================================================
# Resolve paths relative to this app.py file, not the terminal's current folder.
APP_DIR = Path(__file__).resolve().parent
BASE_MODEL_DIR = APP_DIR / "final_models"
PROPERTIES_DB_PATH = APP_DIR / "data" / "elemental_properties.xlsx"

PROP_MAP = {
    "Z": "Atomic_Number",
    "IE": "Ionization_Energy_kJ_per_mol",
    "EN": "Electronegativity_Pauling",
    "EA": "Electron_Affinity_kJ_per_mol",
    "IR": "Ionic_Radius_pm",
    "MP": "Melting_Point_C",
    "BP": "Boiling_Point_C",
    "AD": "Atomic_Density_g_per_cm3",
    "HE": "Heat_of_Evaporation_kJ_per_mol",
    "HF": "Heat_of_Fusion_kJ_per_mol",
}

# Site elements observed in the supplied original featurized_data.xlsx workbook.
A_SITE = {"Ba", "Bi", "Ca", "Ce", "Dy", "Er", "Eu", "Gd", "Ho", "K", "La", "Lu", "Na", "Nd", "Pb", "Pr", "Si", "Sm", "Sr", "Tb", "Tm", "Y", "Yb"}
B_SITE = {"Co", "Cr", "Cu", "Fe", "Mn", "Mo", "Nb", "Ni", "Rh", "Ru", "Sn", "Ta", "Ti", "V", "W", "Zn"}
X_SITE = {"O"}

MODELS_CONFIG = {
    "S": {"file": "Seebeck_Coefficient_S_μV_K.pkl", "name": "Seebeck Coefficient", "symbol": "S", "unit": "µV·K⁻¹", "color": "#1f77b4"},
    "Sigma": {"file": "Electrical_Conductivity_σ_S_cm.pkl", "name": "Electrical Conductivity", "symbol": "σ", "unit": "S·cm⁻¹", "color": "#ff7f0e"},
    "Kappa": {"file": "Thermal_Conductivity_κ_W_m-K.pkl", "name": "Thermal Conductivity", "symbol": "κ", "unit": "W·m⁻¹·K⁻¹", "color": "#2ca02c"},
    "zT": {"file": "Figure_of_Merit_zT.pkl", "name": "Figure of Merit", "symbol": "zT", "unit": "", "color": "#d62728"},
}

TARGET_TO_SHEET = {"S": "seebeck", "Sigma": "sigma", "Kappa": "kappa", "zT": "zT"}

def render_training_domain_report():
    """Show hardcoded bullet points describing the training data domain."""
    st.markdown("### Model Training Domain")
    st.markdown(
        "- **A-site elements:** Ba, Bi, Ca, Ce, Dy, Er, Eu, Gd, Ho, La, Lu, Na, Nd, Pb, Pr, Si, Sm, Sr, Tb, Tm, Y, Yb\n"
        "- **B-site elements:** Co, Cu, Fe, Mn, Mo, Nb, Ni, Rh, Ru, Sn, Ta, Ti, V, W, Zn\n"
        "- **Temperature range:** approximately 300–1273 K"
    )

def elements_absent_from_source_sheet(site_elements, site, sheet_name):
    """Elements not recorded in a target's original source sheet."""
    # Since we removed the hardcoded json block, we will just return an empty list 
    # to avoid errors unless domain metadata is provided dynamically elsewhere.
    return []


class FeatureAwareModel:
    """Prediction adapter that reproduces the preprocessing saved with each model."""
    def __init__(
        self,
        model,
        feature_names,
        target_name=None,
        imputer=None,
        prediction_inverse_scale=1.0,
    ):
        self.model = model
        self.feature_names = [str(x) for x in list(feature_names)]
        self.target_name = target_name
        self.imputer = imputer
        self.prediction_inverse_scale = prediction_inverse_scale

        if not self.feature_names:
            raise ValueError("The saved feature-name list is empty.")
        if not hasattr(self.model, "predict"):
            raise TypeError("The stored estimator does not provide predict().")
        if self.imputer is not None and not hasattr(self.imputer, "transform"):
            raise TypeError("The saved preprocessing object does not provide transform().")

    def get_feature_names(self):
        return list(self.feature_names)

    def predict(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names)

        missing = [name for name in self.feature_names if name not in X.columns]
        if missing:
            raise ValueError(
                f"Input features missing for {self.target_name or 'model'}: {missing}. "
                "The app's feature-generation logic must match the training pipeline."
            )

        # Preserve the exact feature order saved during model training.
        X_input = X.loc[:, self.feature_names].copy()
        X_input = X_input.apply(pd.to_numeric, errors="coerce")

        # The saved bundle contains the preprocessing fitted on training data.
        # Apply it before calling the estimator; do not send raw features directly.
        if self.imputer is not None:
            X_model = self.imputer.transform(X_input)
        else:
            X_model = X_input

        predictions = np.asarray(self.model.predict(X_model), dtype=float).reshape(-1)

        # Undo target scaling only when a valid scalar inverse factor is stored.
        inverse_scale = self.prediction_inverse_scale
        if isinstance(inverse_scale, (int, float, np.integer, np.floating)):
            predictions = predictions * float(inverse_scale)

        return predictions

# Compatibility for older pickle files that reference this class through __main__.
import __main__
setattr(__main__, "FeatureAwareModel", FeatureAwareModel)

MODEL_KEYS = (
    "model", "best_model", "estimator", "regressor", "pipeline",
    "best_estimator", "best_estimator_", "trained_model", "final_model",
)
FEATURE_KEYS = (
    "feature_names", "features", "selected_features", "feature_columns",
    "input_features", "feature_names_in", "selected_feature_names",
    "columns", "X_columns", "feature_list",
)


def _feature_list(value):
    """Return a plausible list of column names, or None."""
    if value is None or isinstance(value, (str, bytes, dict)):
        return None
    if isinstance(value, (list, tuple, np.ndarray, pd.Index)):
        values = list(value)
        if values and all(isinstance(x, (str, np.str_)) for x in values):
            return [str(x) for x in values]
    return None


def _find_model_and_features(obj, depth=0):
    """Find estimator and feature names in common dictionary/nested pickle layouts."""
    if depth > 5:
        return None, None

    # An already-wrapped model
    if isinstance(obj, FeatureAwareModel):
        return obj.model, obj.feature_names

    # A normal estimator or pipeline
    if not isinstance(obj, dict):
        if hasattr(obj, "predict"):
            features = getattr(obj, "feature_names_in_", None)
            if features is None:
                features = getattr(obj, "feature_names_", None)
            return obj, _feature_list(features)
        return None, None

    # Search feature metadata at this level first.
    features = None
    for key in FEATURE_KEYS:
        if key in obj:
            features = _feature_list(obj[key])
            if features:
                break

    # Look for estimator under commonly used keys, then inspect nested values.
    for key in MODEL_KEYS:
        candidate = obj.get(key)
        if candidate is None:
            continue
        if isinstance(candidate, dict):
            nested_model, nested_features = _find_model_and_features(candidate, depth + 1)
            if nested_model is not None:
                return nested_model, features or nested_features
        elif hasattr(candidate, "predict"):
            inferred = getattr(candidate, "feature_names_in_", None)
            if inferred is None:
                inferred = getattr(candidate, "feature_names_", None)
            return candidate, features or _feature_list(inferred)

    # Some saved objects use arbitrary keys or store metadata one level deeper.
    for value in obj.values():
        if isinstance(value, dict):
            nested_model, nested_features = _find_model_and_features(value, depth + 1)
            if nested_model is not None:
                return nested_model, features or nested_features
        elif hasattr(value, "predict"):
            inferred = getattr(value, "feature_names_in_", None)
            if inferred is None:
                inferred = getattr(value, "feature_names_", None)
            return value, features or _feature_list(inferred)

    return None, features


@st.cache_data(show_spinner=False)
def load_resources():
    if not PROPERTIES_DB_PATH.exists():
        raise FileNotFoundError(
            f"Elemental properties file not found: {PROPERTIES_DB_PATH}"
        )
    df = pd.read_excel(PROPERTIES_DB_PATH)
    if "Element" not in df.columns:
        raise ValueError("The elemental properties Excel file must contain an 'Element' column.")
    df.iloc[:, 1:] = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    return df.set_index("Element").T.to_dict()


@st.cache_resource(show_spinner=False)
def load_models():
    """Load estimator bundles and retain their fitted preprocessing objects."""
    models = {}
    errors = {}

    for key, cfg in MODELS_CONFIG.items():
        path = BASE_MODEL_DIR / cfg["file"]
        if not path.exists():
            errors[key] = f"Model file not found: {path}"
            continue

        try:
            with path.open("rb") as f:
                obj = pickle.load(f)

            # Current format: dictionary containing estimator, imputer, features, etc.
            if isinstance(obj, dict) and "model" in obj and "features" in obj:
                estimator = obj["model"]
                feature_names = _feature_list(obj.get("features"))
                imputer = obj.get("imputer")
                inverse_scale = obj.get("prediction_inverse_scale", 1.0)

                if not feature_names:
                    raise ValueError("The bundle's 'features' entry is empty or invalid.")
                if not hasattr(estimator, "predict"):
                    raise ValueError("The bundle's 'model' entry has no predict() method.")
                if imputer is not None and not hasattr(imputer, "transform"):
                    raise ValueError("The bundle's 'imputer' entry has no transform() method.")

                models[key] = FeatureAwareModel(
                    model=estimator,
                    feature_names=feature_names,
                    target_name=cfg["name"],
                    imputer=imputer,
                    prediction_inverse_scale=inverse_scale,
                )
                continue

            # Compatibility path for older pickles storing an estimator directly
            # or using a nested dictionary layout.
            if isinstance(obj, FeatureAwareModel):
                models[key] = obj
                continue

            model_obj, feature_names = _find_model_and_features(obj)
            if model_obj is None:
                if isinstance(obj, dict):
                    raise ValueError(
                        "The pickle contains a dictionary, but no estimator with a predict() "
                        f"method was found. Dictionary keys: {list(obj.keys())}"
                    )
                raise ValueError(
                    f"Loaded object type {type(obj).__name__} has no usable predict() method."
                )

            if not feature_names:
                raise ValueError(
                    "Could not recover the training feature names from this pickle. "
                    "Expected a 'features' list or estimator feature_names_in_."
                )

            models[key] = FeatureAwareModel(
                model=model_obj,
                feature_names=feature_names,
                target_name=cfg["name"],
            )

        except Exception as exc:
            errors[key] = f"{cfg['name']}: {type(exc).__name__}: {exc}"

    return models, errors


def parse_formula(formula):
    formula = formula.strip().replace(" ", "")
    if not formula:
        raise ValueError("Please enter a chemical formula.")

    pattern = re.compile(r"([A-Z][a-z]*)(\d*\.?\d*)")
    parts = pattern.findall(formula)
    if not parts or "".join(el + amt for el, amt in parts) != formula:
        raise ValueError("Invalid formula. Use a formula such as La0.2Ca0.8TiO3.")

    elements = {}
    for element, amount in parts:
        amount = float(amount) if amount else 1.0
        elements[element] = elements.get(element, 0.0) + amount

    A, B = {}, {}
    for element, amount in elements.items():
        if element in X_SITE:
            continue
        if element in A_SITE:
            A[element] = amount
        elif element in B_SITE:
            B[element] = amount
        else:
            raise ValueError(f"Unknown or unsupported element: {element}")

    a_sum, b_sum = sum(A.values()), sum(B.values())
    if not A:
        raise ValueError("No supported A-site elements were found.")
    if not B:
        raise ValueError("No supported B-site elements were found.")
    if abs(a_sum - 1.0) > 0.05:
        raise ValueError(f"A-site sum is {a_sum:.2f}; it must be approximately 1.0.")
    if abs(b_sum - 1.0) > 0.05:
        raise ValueError(f"B-site sum is {b_sum:.2f}; it must be approximately 1.0.")

    return A, B


def prepare_input(model, A, B, temperatures, elem_props):
    required_features = model.get_feature_names()
    n_rows = len(temperatures)
    values = {}

    # Validate elemental property availability instead of silently crashing on a missing element.
    for element in set(A) | set(B):
        if element not in elem_props:
            raise ValueError(f"Element {element} is missing from elemental_properties.xlsx.")

    for short_name, column_name in PROP_MAP.items():
        for site_name, site in (("A", A), ("B", B)):
            missing_columns = [el for el in site if column_name not in elem_props[el]]
            if missing_columns:
                raise ValueError(
                    f"Property '{column_name}' is missing for: {', '.join(missing_columns)}."
                )
            values[f"{short_name}_{site_name}"] = sum(
                elem_props[element][column_name] * fraction
                for element, fraction in site.items()
            )

    # Keep the same tolerance-factor expression as the original app.
    values["Tf"] = (values["IR_A"] + 140.0) / (1.414 * (values["IR_B"] + 140.0))
    values["τ"] = values["Tf"]

    # Assign raw temperature to recognized temperature-column names.
    # Do NOT guess engineered transforms such as log_T or T_squared: those must
    # match the transformations used when the model was trained.
    temperature_aliases = {
        "t", "temp", "tempk", "temperature", "temperaturek",
        "temperaturekelvin", "temperature_k", "temperature (k)",
        "temp_k", "t_k"
    }

    def normalize_feature_name(name):
        return re.sub(r"[\s_\-()]+", "", str(name).strip().lower())

    normalized_aliases = {normalize_feature_name(x) for x in temperature_aliases}
    data = {}
    temperature_columns = []
    defaulted_features = []

    for column in required_features:
        normalized_name = normalize_feature_name(column)
        if normalized_name in normalized_aliases:
            data[column] = np.asarray(temperatures, dtype=float)
            temperature_columns.append(column)
        elif column in values:
            data[column] = np.full(n_rows, values[column], dtype=float)
        else:
            # Keep compatibility with the existing model feature list, but flag
            # these columns in the diagnostics because zero may not be valid.
            data[column] = np.zeros(n_rows, dtype=float)
            defaulted_features.append(column)

    X = pd.DataFrame(data, columns=required_features)
    X.attrs["temperature_columns"] = temperature_columns
    X.attrs["defaulted_features"] = defaulted_features
    return X, values["Tf"], values

# =============================================================================
# 3. UI LAYOUT
# =============================================================================
st.markdown('<div class="custom-header">Perovskite TE-Predictor</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns([2.5, 3, 1, 2.5], gap="small")
with c2:
    formula = st.text_input(
        "Formula", value="La0.2Ca0.8TiO3", label_visibility="collapsed"
    )
with c3:
    predict_clicked = st.button("Predict")

# Load data and models with visible diagnostic messages.
try:
    elem_props = load_resources()
    resource_error = None
except Exception as exc:
    elem_props = {}
    resource_error = str(exc)

models, model_errors = load_models()
status_msg = "System Ready"

if resource_error:
    st.error(f"Could not load elemental properties: {resource_error}")

if model_errors:
    with st.expander("Model loading diagnostics", expanded=True):
        for model_key, message in model_errors.items():
            st.error(f"{model_key}: {message}")

if predict_clicked:
    if not elem_props:
        st.error("Elemental properties could not be loaded. Check the data folder and Excel file.")
    elif not models:
        st.error("No prediction models were loaded. Check the model loading diagnostics above.")
    else:
        try:
            A, B = parse_formula(formula)
            temperatures = np.linspace(300, 1273, 20)

            row1 = st.columns(2, gap="medium")
            row2 = st.columns(2, gap="medium")
            grid_locations = row1 + row2

            tf_value = None
            plot_index = 0
            debug_data = {}
            prediction_errors = {}

            for key in ("S", "Sigma", "Kappa", "zT"):
                if key not in models:
                    continue

                cfg = MODELS_CONFIG[key]
                try:
                    source_sheet = TARGET_TO_SHEET.get(key)
                    if source_sheet:
                        missing_A = elements_absent_from_source_sheet(A.keys(), "A", source_sheet)
                        missing_B = elements_absent_from_source_sheet(B.keys(), "B", source_sheet)
                        if missing_A or missing_B:
                            missing_parts = []
                            if missing_A:
                                missing_parts.append("A-site: " + ", ".join(missing_A))
                            if missing_B:
                                missing_parts.append("B-site: " + ", ".join(missing_B))
                            st.warning(
                                f"{cfg['name']}: {'; '.join(missing_parts)} were not observed "
                                f"in the original '{source_sheet}' sheet. Treat this target's prediction "
                                "as outside the observed composition coverage for this target."
                            )
                    X, tf_value, calculated_values = prepare_input(
                        models[key], A, B, temperatures, elem_props
                    )
                    # Save input-feature diagnostics before predicting.
                    temperature_columns = X.attrs.get("temperature_columns", [])
                    defaulted_features = X.attrs.get("defaulted_features", [])
                    feature_diagnostic = pd.DataFrame({
                        "Feature": X.columns,
                        "Minimum": [pd.to_numeric(X[c], errors="coerce").min() for c in X.columns],
                        "Maximum": [pd.to_numeric(X[c], errors="coerce").max() for c in X.columns],
                        "Unique values": [X[c].nunique(dropna=False) for c in X.columns],
                        "Varies with temperature": [X[c].nunique(dropna=False) > 1 for c in X.columns],
                    })

                    predictions = np.asarray(models[key].predict(X)).reshape(-1)
                    
                    # Apply specific scaling based on prediction key
                    if key == "S":
                        predictions = predictions * 1e6
                    elif key == "Sigma":
                        predictions = predictions * 0.01
                        
                    if len(predictions) != len(temperatures):
                        raise ValueError(
                            f"Model returned {len(predictions)} predictions for "
                            f"{len(temperatures)} temperatures."
                        )
                    if not np.all(np.isfinite(predictions)):
                        raise ValueError("Model returned NaN or infinite predictions.")

                    prediction_range = float(np.max(predictions) - np.min(predictions))
                    prediction_scale = max(1.0, float(np.max(np.abs(predictions))))
                    effectively_constant = prediction_range <= 1e-10 * prediction_scale

                    debug_data[cfg["name"]] = {
                        "values": calculated_values,
                        "features": X.iloc[0].to_dict(),
                        "feature_diagnostic": feature_diagnostic,
                        "temperature_columns": temperature_columns,
                        "defaulted_features": defaulted_features,
                        "prediction_min": float(np.min(predictions)),
                        "prediction_max": float(np.max(predictions)),
                        "prediction_range": prediction_range,
                        "effectively_constant": effectively_constant,
                    }

                    if not temperature_columns:
                        st.warning(
                            f"{cfg['name']}: no recognized raw temperature feature was found in the model's input columns. "
                            "This model may be composition-only, or it may require a differently named/engineered temperature feature."
                        )
                    if defaulted_features:
                        st.warning(
                            f"{cfg['name']}: these model features are currently being filled with zero because the app does not calculate them: "
                            + ", ".join(map(str, defaulted_features))
                            + ". Predictions may be unreliable until the training-time feature engineering is reproduced."
                        )
                    if effectively_constant:
                        st.warning(
                            f"{cfg['name']}: predictions are effectively constant across the requested temperature range. "
                            "Check the diagnostic feature table and confirm the model was trained with temperature-dependent features."
                        )

                    y_label = f"<b>{cfg['symbol']}"
                    if cfg["unit"]:
                        y_label += f" ({cfg['unit']})"
                    y_label += "</b>"

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=temperatures,
                        y=predictions,
                        mode="lines+markers",
                        line=dict(width=3, color=cfg["color"]),
                        marker=dict(
                            size=15,
                            color=cfg["color"],
                            symbol="circle",
                            line=dict(width=1, color="white"),
                        ),
                    ))
                    fig.update_layout(
                        title=dict(
                            text=f"<b>{cfg['name']}</b>",
                            x=0.5, y=0.99, xanchor="center",
                            font=dict(size=24, color="black", family="Arial"),
                        ),
                        xaxis=dict(
                            title=dict(text="<b>Temperature (K)</b>", font=dict(size=20, color="black", family="Arial")),
                            tickfont=dict(size=18, color="black", family="Arial"),
                            showgrid=True, gridcolor="#E2E8F0", gridwidth=1,
                            griddash="dot", showline=True, linewidth=3,
                            linecolor="black", mirror=True, ticks="outside",
                            tickwidth=3, tickcolor="black",
                        ),
                        yaxis=dict(
                            title=dict(text=y_label, font=dict(size=20, color="black", family="Arial")),
                            tickfont=dict(size=18, color="black", family="Arial"),
                            showgrid=True, gridcolor="#E2E8F0", gridwidth=1,
                            griddash="dot", showline=True, linewidth=3,
                            linecolor="black", mirror=True, ticks="outside",
                            tickwidth=3, tickcolor="black",
                        ),
                        paper_bgcolor="white", plot_bgcolor="white",
                        margin=dict(l=40, r=20, t=50, b=10), height=360,
                    )
                    with grid_locations[plot_index]:
                        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                    plot_index += 1

                except Exception as exc:
                    prediction_errors[cfg["name"]] = str(exc)

            if prediction_errors:
                with st.expander("Prediction diagnostics", expanded=True):
                    for model_name, message in prediction_errors.items():
                        st.error(f"{model_name}: {message}")

            if tf_value is not None:
                a_string = ", ".join(f"{el}: {frac:g}" for el, frac in A.items())
                b_string = ", ".join(f"{el}: {frac:g}" for el, frac in B.items())
                status_msg = (
                    f"Tolerance Factor: {tf_value:.3f} | "
                    f"A-site: {{{a_string}}} | B-site: {{{b_string}}}"
                )

            if debug_data:
                with st.expander("Show Debug Logs", expanded=False):
                    tabs = st.tabs(list(debug_data.keys()))
                    for tab, model_name in zip(tabs, debug_data.keys()):
                        with tab:
                            item = debug_data[model_name]
                            left, right = st.columns(2)
                            with left:
                                st.write("Calculated Properties")
                                st.dataframe(pd.DataFrame.from_dict(
                                    item["values"], orient="index", columns=["Value"]
                                ))
                            with right:
                                st.write("Feature Vector (first temperature)")
                                st.dataframe(pd.DataFrame([item["features"]]), use_container_width=True)

                            st.write("Input feature variation across temperature")
                            st.dataframe(item["feature_diagnostic"], use_container_width=True)
                            st.write(
                                "Recognized temperature columns:",
                                item["temperature_columns"] if item["temperature_columns"] else "None detected"
                            )
                            st.write(
                                "Features defaulted to zero:",
                                item["defaulted_features"] if item["defaulted_features"] else "None"
                            )
                            st.write(
                                f"Prediction minimum: {item['prediction_min']:.8g} | "
                                f"maximum: {item['prediction_max']:.8g} | "
                                f"range: {item['prediction_range']:.8g}"
                            )

        except Exception as exc:
            status_msg = f"Error: {exc}"
            st.error(status_msg)

    st.markdown("---")
    render_training_domain_report()

else:
    st.markdown("<br><br>", unsafe_allow_html=True)
    render_training_domain_report()

st.markdown(f'<div class="status-bar">{status_msg}</div>', unsafe_allow_html=True)