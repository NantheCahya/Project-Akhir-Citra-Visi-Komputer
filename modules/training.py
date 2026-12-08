from pathlib import Path
import streamlit as st


def run_training(
    model, data_yaml, experiment, epochs, imgsz, batch, workers, device, project_dir
):
    y = Path(data_yaml)
    if not y.exists():
        st.error(
            f"YAML tidak ditemukan: {y.resolve()}. Salin configs/data.example.yaml menjadi configs/data.yaml."
        )
        return
    try:
        from ultralytics import YOLO

        st.info(f"Training {experiment} dimulai. Proses dapat memakan waktu.")
        net = YOLO(model)
        net.train(
            data=str(y.resolve()),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            workers=workers,
            device=device,
            project=project_dir,
            name=experiment,
            exist_ok=True,
            plots=True,
            verbose=True,
        )
        st.success(f"Training selesai. Hasil: {Path(project_dir)/experiment}")
    except Exception as e:
        st.exception(e)
