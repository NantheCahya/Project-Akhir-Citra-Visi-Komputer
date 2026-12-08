from pathlib import Path
import pandas as pd, streamlit as st


def run_validation(weights, data_yaml, split="test", imgsz=416):
    if not Path(weights).exists():
        st.error(f"Weights tidak ditemukan: {Path(weights).resolve()}")
        return
    if not Path(data_yaml).exists():
        st.error(f"YAML tidak ditemukan: {Path(data_yaml).resolve()}")
        return
    try:
        from ultralytics import YOLO

        m = YOLO(weights).val(data=data_yaml, split=split, imgsz=imgsz, plots=True)
        st.success("Evaluasi selesai")
        st.json(
            {
                "Precision": float(m.box.mp),
                "Recall": float(m.box.mr),
                "mAP50": float(m.box.map50),
                "mAP50-95": float(m.box.map),
            }
        )
    except Exception as e:
        st.exception(e)


def read_experiment_results(folder):
    root = Path(folder)
    frames = []
    if not root.exists():
        return pd.DataFrame()
    for f in root.glob("**/results.csv"):
        try:
            d = pd.read_csv(f)
            if not d.empty:
                d["experiment"] = f.parent.name
                frames.append(d.tail(1))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
