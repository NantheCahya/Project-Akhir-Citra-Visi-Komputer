
from pathlib import Path
import streamlit as st

from modules.dataset import (
    dataset_summary,
    list_images,
    load_image_with_labels
)
from modules.augmentation import make_augmentation_preview
from modules.training import run_training
from modules.detection import predict_image
from modules.evaluation import run_validation, read_experiment_results


# =========================================================
# KONFIGURASI DIREKTORI PROYEK
# =========================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data" / "yolo_dataset"
CONFIG_DIR = ROOT / "configs"
YAML_PATH = CONFIG_DIR / "data.yaml"

RESULT_ROOT = ROOT / "runs" / "detect" / "results"

EXPERIMENTS = {
    "E1 - Baseline": "E1_Baseline",
    "E2 - Horizontal Flip": "E2_HorizontalFlip",
    "E3 - Brightness & Contrast": "E3_BrightnessContrast",
    "E4 - Combined": "E4_Combined",
}


def get_model_path(experiment_name):
    return (
        RESULT_ROOT
        / experiment_name
        / "weights"
        / "best.pt"
    )


def get_available_models():
    models = {}

    for label, folder in EXPERIMENTS.items():
        path = get_model_path(folder)

        if path.exists():
            models[label] = path

    return models


# =========================================================
# STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RoadDamageDetection | Research Studio",
    page_icon="🛣️",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

def inject_css():
    css_file = ROOT / "assets" / "style.css"

    if css_file.exists():
        st.markdown(
            f"<style>{css_file.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


inject_css()


# =========================================================
# DATASET SUMMARY
# =========================================================

summary = dataset_summary(DATA)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown(
        '''
        <div class="brand">
            <div class="brand-icon">🛣️</div>
            <div>
                <div class="brand-title">ROADVISION</div>
                <div class="brand-sub">RESEARCH STUDIO</div>
            </div>
        </div>
        ''',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="side-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigasi",
        [
            "Dashboard",
            "Dataset Exploration",
            "Data Augmentation",
            "Model Training",
            "Object Detection",
            "Model Evaluation",
            "Experiment Comparison"
        ],
        label_visibility="collapsed"
    )

    st.markdown(
        '''
        <div class="sidebar-note">
            <span class="status-dot"></span>
            LOCAL WORKSPACE
            <p>Dataset dan model diproses di perangkat Anda.</p>
        </div>
        ''',
        unsafe_allow_html=True
    )


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def header(eyebrow, title, subtitle):
    st.markdown(
        f'''
        <div class="page-heading">
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        ''',
        unsafe_allow_html=True
    )


def metric(label, value, note, icon):
    st.markdown(
        f'''
        <div class="metric-card">
            <div class="metric-top">
                <span>{label}</span>
                <span class="metric-icon">{icon}</span>
            </div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        ''',
        unsafe_allow_html=True
    )


def section(title, tag=""):
    st.markdown(
        f'''
        <div class="section-title">
            <h3>{title}</h3>
            <span>{tag}</span>
        </div>
        ''',
        unsafe_allow_html=True
    )


def model_selector(label, key):
    """
    Memilih model yang benar-benar tersedia.
    Mengembalikan path model dalam bentuk string.
    """

    models = get_available_models()

    if not models:
        st.warning(
            "Belum ditemukan model best.pt. "
            "Jalankan training terlebih dahulu."
        )

        return None

    selected = st.selectbox(
        label,
        list(models.keys()),
        key=key
    )

    selected_path = models[selected]

    st.caption(f"Model: {selected_path.relative_to(ROOT)}")

    return str(selected_path)


# =========================================================
# 1. DASHBOARD
# =========================================================

if page == "Dashboard":

    header(
        "RESEARCH OVERVIEW",
        "Road Damage Detection",
        "Eksplorasi dataset dan evaluasi performa YOLOv8n pada empat skenario augmentasi."
    )

    cols = st.columns(4)

    metric_data = [
        (
            "TOTAL IMAGES",
            f"{summary['total']:,}",
            "Seluruh subset dataset",
            "▧"
        ),
        (
            "TRAINING",
            f"{summary['train']:,}",
            "Data untuk pelatihan",
            "⌁"
        ),
        (
            "VALIDATION",
            f"{summary['val']:,}",
            "Data validasi model",
            "◫"
        ),
        (
            "TESTING",
            f"{summary['test']:,}",
            "Data pengujian",
            "◎"
        )
    ]

    for col, args in zip(cols, metric_data):
        with col:
            metric(*args)

    left, right = st.columns([1.35, 1])

    with left:

        section("Research pipeline", "ALUR PENELITIAN")

        st.markdown(
            '''
            <div class="panel pipeline">
                <div class="pipeline-step">
                    <b>01</b>
                    <span>Dataset RDD2022</span>
                    <small>Image & annotation</small>
                </div>
                <div class="pipeline-line"></div>
                <div class="pipeline-step">
                    <b>02</b>
                    <span>Data augmentation</span>
                    <small>Four experiment scenarios</small>
                </div>
                <div class="pipeline-line"></div>
                <div class="pipeline-step">
                    <b>03</b>
                    <span>YOLOv8n training</span>
                    <small>Model development</small>
                </div>
                <div class="pipeline-line"></div>
                <div class="pipeline-step">
                    <b>04</b>
                    <span>Evaluation</span>
                    <small>Precision · Recall · mAP</small>
                </div>
            </div>
            ''',
            unsafe_allow_html=True
        )

    with right:

        section("Dataset classes", "RDD2022")

        st.markdown(
            '''
            <div class="panel class-list">
                <div>
                    <span class="class-chip d00">D00</span>
                    Longitudinal crack
                </div>
                <div>
                    <span class="class-chip d10">D10</span>
                    Transverse crack
                </div>
                <div>
                    <span class="class-chip d20">D20</span>
                    Alligator crack
                </div>
                <div>
                    <span class="class-chip d40">D40</span>
                    Pothole
                </div>
            </div>
            ''',
            unsafe_allow_html=True
        )

    section("Experiment scenarios", "E1 — E4")

    exp_cols = st.columns(4)

    experiment_data = [
        ("E1", "Baseline", "Tanpa augmentasi tambahan"),
        ("E2", "Horizontal Flip", "Pembalikan horizontal"),
        ("E3", "Brightness & Contrast", "Penyesuaian pencahayaan"),
        ("E4", "Combined", "Kombinasi teknik augmentasi")
    ]

    for col, (code, name, desc) in zip(exp_cols, experiment_data):

        with col:

            st.markdown(
                f'''
                <div class="experiment-card">
                    <div class="exp-code">{code}</div>
                    <h4>{name}</h4>
                    <p>{desc}</p>
                </div>
                ''',
                unsafe_allow_html=True
            )

    st.markdown(
        '''
        <div class="info-strip">
            Dataset dibaca dari <b>data/yolo_dataset</b>.
            Pastikan pipeline augmentasi konsisten sebelum
            menjalankan eksperimen final.
        </div>
        ''',
        unsafe_allow_html=True
    )


# =========================================================
# 2. DATASET EXPLORATION
# =========================================================

elif page == "Dataset Exploration":

    header(
        "DATA MANAGEMENT",
        "Dataset Exploration",
        "Telusuri gambar RDD2022 dan periksa anotasi bounding box dalam format YOLO."
    )

    split = st.segmented_control(
        "Dataset split",
        ["train", "val", "test"],
        default="train"
    ) or "train"

    images = list_images(DATA, split)

    a, b = st.columns([1, 3])

    with a:

        metric(
            "IMAGES IN SPLIT",
            f"{len(images):,}",
            f"Subset {split}",
            "▧"
        )

        st.markdown(
            '''
            <div class="panel mini-panel">
                <b>Label classes</b>
                <p>D00 · D10 · D20 · D40</p>
                <small>Class IDs 0 sampai 3</small>
            </div>
            ''',
            unsafe_allow_html=True
        )

    with b:

        section("Image gallery", f"{len(images):,} FILES")

        if images:

            selected = st.selectbox(
                "Pilih gambar",
                [p.name for p in images]
            )

            path = next(
                p for p in images
                if p.name == selected
            )

            st.image(
                load_image_with_labels(path, DATA, split),
                caption=f"{split} / {selected}",
                use_container_width=True
            )

        else:

            st.warning(
                f"Gambar belum ditemukan: {DATA / 'images' / split}"
            )


# =========================================================
# 3. DATA AUGMENTATION
# =========================================================

elif page == "Data Augmentation":

    header(
        "DATA PREPARATION",
        "Data Augmentation",
        "Bandingkan gambar asli dengan transformasi augmentasi untuk skenario penelitian."
    )

    images = list_images(DATA, "train")

    if not images:

        st.warning(
            f"Dataset train belum ditemukan di {DATA / 'images' / 'train'}"
        )

    else:

        selected = st.selectbox(
            "Pilih sampel gambar",
            [p.name for p in images]
        )

        method = st.selectbox(
            "Metode preview",
            [
                "Horizontal Flip",
                "Brightness & Contrast",
                "Combined"
            ]
        )

        path = next(
            p for p in images
            if p.name == selected
        )

        original = load_image_with_labels(
            path,
            DATA,
            "train"
        )

        if st.button(
            "Generate augmentation preview",
            type="primary"
        ):

            st.session_state["aug_preview"] = (
                make_augmentation_preview(original, method)
            )

            st.session_state["aug_method"] = method

        if "aug_preview" in st.session_state:

            section(
                "Visual comparison",
                st.session_state.get("aug_method", "").upper()
            )

            previews = st.session_state["aug_preview"]

            cols = st.columns(len(previews))

            for col, (label, img) in zip(cols, previews):

                with col:

                    st.markdown(
                        f'<div class="preview-label">{label}</div>',
                        unsafe_allow_html=True
                    )

                    st.image(
                        img,
                        use_container_width=True
                    )

        else:

            st.image(
                original,
                caption="Gambar asli dengan anotasi",
                use_container_width=True
            )

    st.markdown(
        '''
        <div class="info-strip">
            Preview ini untuk visualisasi. Pipeline training E1–E4
            perlu diselaraskan dengan metodologi penelitian.
        </div>
        ''',
        unsafe_allow_html=True
    )


# =========================================================
# 4. MODEL TRAINING
# =========================================================

elif page == "Model Training":

    header(
        "MODEL DEVELOPMENT",
        "Model Training",
        "Jalankan pelatihan YOLOv8n untuk satu skenario eksperimen pada satu waktu."
    )

    st.markdown(
        '''
        <div class="warning-strip">
            Untuk laptop dengan RAM 8 GB dan GPU 4 GB,
            mulai dengan batch 1, workers 0, dan image size 320 atau 416.
        </div>
        ''',
        unsafe_allow_html=True
    )

    if not YAML_PATH.exists():

        st.error(
            f"Dataset YAML tidak ditemukan: {YAML_PATH}"
        )

        st.info(
            "Pastikan file configs/data.yaml tersedia."
        )

    with st.container(border=True):

        c1, c2 = st.columns(2)

        with c1:

            experiment = st.selectbox(
                "Experiment scenario",
                list(EXPERIMENTS.values())
            )

            model = st.text_input(
                "Initial model weights",
                "yolov8n.pt"
            )

            yaml_path = st.text_input(
                "Dataset YAML",
                str(YAML_PATH)
            )

            epochs = st.number_input(
                "Epochs",
                min_value=1,
                max_value=300,
                value=2
            )

        with c2:

            imgsz = st.selectbox(
                "Image size",
                [320, 416, 512, 640],
                index=1
            )

            batch = st.selectbox(
                "Batch size",
                [1, 2, 4, 8],
                index=0
            )

            workers = st.selectbox(
                "Workers",
                [0, 1, 2],
                index=0
            )

            device = st.text_input(
                "Device (0 = GPU, cpu = CPU)",
                "0"
            )

            project_dir = st.text_input(
                "Output directory",
                str(RESULT_ROOT)
            )

        if st.button(
            "Start training",
            type="primary"
        ):

            run_training(
                model,
                yaml_path,
                experiment,
                int(epochs),
                int(imgsz),
                int(batch),
                int(workers),
                device,
                project_dir
            )


# =========================================================
# 5. OBJECT DETECTION
# =========================================================

elif page == "Object Detection":

    header(
        "INFERENCE",
        "Object Detection",
        "Unggah foto kondisi jalan untuk menjalankan inferensi menggunakan model YOLOv8n."
    )

    left, right = st.columns([1, 1.3])

    with left:

        weights = model_selector(
            "Pilih model eksperimen",
            "detection_model"
        )

        conf = st.slider(
            "Confidence threshold",
            0.05,
            0.95,
            0.25,
            0.05
        )

        uploaded = st.file_uploader(
            "Upload road image",
            type=["jpg", "jpeg", "png", "bmp"]
        )

        run = st.button(
            "Run detection",
            type="primary",
            disabled=(uploaded is None or weights is None)
        )

    with right:

        if uploaded:

            st.image(
                uploaded,
                caption="Input image",
                use_container_width=True
            )

        else:

            st.markdown(
                '''
                <div class="upload-placeholder">
                    <div>＋</div>
                    <b>Upload road image</b>
                    <p>JPG, JPEG, PNG atau BMP</p>
                </div>
                ''',
                unsafe_allow_html=True
            )

    if run and uploaded and weights:

        try:

            result, counts = predict_image(
                uploaded.getvalue(),
                weights,
                conf
            )

            section(
                "Detection result",
                "MODEL OUTPUT"
            )

            st.image(
                result,
                use_container_width=True
            )

            if counts:

                cols = st.columns(len(counts))

                for col, (name, count) in zip(cols, counts.items()):

                    with col:

                        metric(
                            name,
                            count,
                            "Detected objects",
                            "◎"
                        )

            else:

                st.info(
                    "Tidak ada objek terdeteksi pada confidence threshold tersebut."
                )

        except Exception as exc:

            st.error(str(exc))


# =========================================================
# 6. MODEL EVALUATION
# =========================================================

elif page == "Model Evaluation":

    header(
        "PERFORMANCE ANALYSIS",
        "Model Evaluation",
        "Evaluasi performa model pada subset validation atau testing."
    )

    with st.container(border=True):

        c1, c2 = st.columns(2)

        with c1:

            weights = model_selector(
                "Pilih model untuk evaluasi",
                "evaluation_model"
            )

            yaml_path = st.text_input(
                "Dataset YAML",
                str(YAML_PATH),
                key="evaluation_yaml"
            )

        with c2:

            split = st.selectbox(
                "Evaluation split",
                ["val", "test"]
            )

            imgsz = st.selectbox(
                "Image size",
                [320, 416, 512, 640],
                index=1
            )

        if st.button(
            "Run evaluation",
            type="primary",
            disabled=(weights is None)
        ):

            run_validation(
                weights,
                yaml_path,
                split,
                int(imgsz)
            )


# =========================================================
# 7. EXPERIMENT COMPARISON
# =========================================================

elif page == "Experiment Comparison":

    header(
        "RESULTS & COMPARISON",
        "Experiment Comparison",
        "Bandingkan hasil training antar skenario berdasarkan metrik yang tersimpan."
    )

    result_root = st.text_input(
        "Results directory",
        str(RESULT_ROOT)
    )

    df = read_experiment_results(result_root)

    if df.empty:

        st.markdown(
            '''
            <div class="empty-state">
                <div>▤</div>
                <h3>No experiment results yet</h3>
                <p>
                    File results.csv belum ditemukan.
                    Jalankan training untuk setiap skenario eksperimen.
                </p>
            </div>
            ''',
            unsafe_allow_html=True
        )

    else:

        st.success(
            f"Berhasil membaca hasil {len(df)} eksperimen."
        )

        display_columns = [
            "experiment",
            "epoch",
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)"
        ]

        available_columns = [
            col for col in display_columns
            if col in df.columns
        ]

        st.dataframe(
            df[available_columns],
            use_container_width=True,
            hide_index=True
        )

        numeric = [
            col for col in [
                "metrics/precision(B)",
                "metrics/recall(B)",
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)"
            ]
            if col in df.columns
        ]

        if numeric:

            section(
                "Metric comparison",
                "MODEL PERFORMANCE"
            )

            chart_df = df.set_index("experiment")[numeric]

            st.bar_chart(chart_df)

        st.caption(
            "Perbandingan ini menampilkan metrik pada epoch terakhir "
            "dari setiap results.csv. Untuk hasil final, gunakan "
            "protokol evaluasi yang konsisten."
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    '''
    <div class="footer">
        ROADVISION RESEARCH STUDIO
        <span>•</span>
        YOLOv8n · RDD2022 · LOCALHOST
    </div>
    ''',
    unsafe_allow_html=True
)
