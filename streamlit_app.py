import importlib.util

import matplotlib.pyplot as plt
import streamlit as st

from app import analysis, report

st.set_page_config(page_title="Microscopy Image Analysis Platform", layout="wide")
st.title("Microscopy Image Analysis Platform")

st.markdown(
    """
    <style>
    .stApp h1 { font-family: monospace !important; font-weight: 600 !important;
                letter-spacing: 0.02em; color: #3ddc84 !important; }
    .stApp h2, .stApp h3 { color: #7bd88f !important; font-weight: 500 !important; }
    [data-testid="stMetric"] {
        background: #16301f; border: 1px solid #2e8b57; border-radius: 4px; padding: 12px 16px;
    }
    [data-testid="stMetricValue"] { color: #3ddc84; font-family: monospace; }
    [data-testid="stFileUploaderDropzone"] {
        background: #0f1c13; border: 1px dashed #2e8b57; border-radius: 4px;
    }
    [data-testid="stAlert"], [data-testid="stAlert"] > div, [data-testid="stAlertContainer"] {
        background: #12281a !important; color: #d7e8da !important; border-radius: 4px;
    }
    [data-testid="stAlert"] { border: 1px solid #1e5631; }
    [data-testid="stAlert"] * { color: #d7e8da !important; }
    .stButton > button, .stDownloadButton > button {
        background: #1e5631; color: #e8f5ec; border: 1px solid #2e8b57; border-radius: 4px;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #2e8b57; border-color: #3ddc84; color: #ffffff;
    }
    [data-testid="stSidebar"] { background: #0e1a12; border-right: 1px solid #1e5631; }
    [data-testid="stDataFrame"] { border: 1px solid #1e5631; border-radius: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.caption("Upload a microscopy image, segment the cells and get a morphological report. "
           "Research prototype: not a diagnostic tool.")

CLASSIC = "Classic (fast)"
CELLPOSE = "Cellpose (accurate, slow on CPU)"
HAS_CELLPOSE = importlib.util.find_spec("cellpose") is not None
OPTIONS = [CELLPOSE, CLASSIC] if HAS_CELLPOSE else [CLASSIC, CELLPOSE]

with st.sidebar:
    st.header("Parameters")
    engine = st.radio("Segmentation engine", OPTIONS)
    pixel_size = st.number_input("Pixel size (µm/px)", 0.001, 100.0, 1.0, 0.01)
    if engine == CLASSIC:
        clahe = st.checkbox("Contrast equalization (CLAHE)")
        sigma = st.slider("Gaussian sigma", 0.0, 5.0, 1.0, 0.5)
        bg_radius = st.number_input("Background subtraction radius (0 = off)", 0, 500, 50)
        manual = st.checkbox("Manual threshold")
        threshold = st.slider("Threshold", 0.0, 1.0, 0.2, 0.01) if manual else None
        min_size = st.number_input("Minimum object size (px)", 0, 10000, 30)
        split = st.checkbox("Split touching nuclei", True)
        min_distance = st.number_input("Minimum distance between peaks (px)", 1, 100, 7)
    else:
        diameter = st.number_input("Cell diameter in px (0 = automatic)", 0, 500, 0)
        model_path = st.text_input("Fine-tuned model path (empty = default model)", "").strip()
    show_ids = st.checkbox("Show object IDs", True)

up = st.file_uploader("Image (TIFF, PNG, JPG)", type=["tif", "tiff", "png", "jpg", "jpeg"])
if not up:
    st.info("Upload an image to get started.")
    st.stop()


@st.cache_data(show_spinner="Segmenting…")
def run(data: bytes, name: str, params: dict):
    img = analysis.load_image(data, name)
    if params["engine"] == "cellpose":
        labels = analysis.segment_cellpose(img, params["diameter"] or None, params["model_path"] or None)
    else:
        labels = analysis.segment_classic(img, **params["classic"])
    return img, labels


params = {"engine": "classic" if engine == CLASSIC else "cellpose"}
if params["engine"] == "classic":
    params["classic"] = dict(sigma=sigma, bg_radius=int(bg_radius), min_size=int(min_size), split=split,
                             min_distance=int(min_distance), threshold=threshold, clahe=clahe)
else:
    params["diameter"] = diameter
    params["model_path"] = model_path

if params["engine"] == "cellpose":
    if not HAS_CELLPOSE:
        st.error("Cellpose is not installed in this environment: `python -m pip install cellpose`. "
                 "In the meantime you can use the classic engine.")
        st.stop()
    done = st.session_state.setdefault("cellpose_done", set())
    key = (up.name, up.size, diameter, model_path)
    if key not in done:
        st.info("Cellpose on CPU takes about 3 minutes for a 520×696 px image (a few seconds with a GPU).")
        if not st.button("Start segmentation with Cellpose"):
            st.stop()
        done.add(key)

try:
    img, labels = run(up.getvalue(), up.name, params)
except RuntimeError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Could not analyze the image: {e}")
    st.stop()

df = analysis.measure_objects(labels, img, pixel_size)
c1, c2 = st.columns(2)
c1.image(img, caption="Original", width="stretch", clamp=True)
c2.image(analysis.overlay_rgb(img, labels, show_ids), caption=f"Segmentation: {len(df)} objects",
         width="stretch")

if df.empty:
    if params["engine"] == "cellpose":
        st.warning("Cellpose found no objects: the image may not contain any nuclei.")
    else:
        st.warning("No objects found: try lowering the threshold or the minimum object size.")
    st.stop()

st.subheader("Summary")
st.metric("Objects detected", len(df))
st.dataframe(report.summary_table(df), width="stretch")
fig = report.histograms(df)
st.pyplot(fig)
plt.close(fig)
st.subheader("Per-object measurements")
st.dataframe(df, width="stretch")
st.download_button("Download CSV", report.to_csv_bytes(df), "measurements.csv", "text/csv")
