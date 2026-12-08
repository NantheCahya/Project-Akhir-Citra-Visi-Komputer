# RoadDamageDetection — Streamlit Local App

Aplikasi localhost untuk eksplorasi dataset, preview augmentasi, training YOLOv8n, deteksi gambar, evaluasi, dan perbandingan hasil.

## Dataset
Letakkan dataset YOLO di `data/yolo_dataset/` dengan struktur `images/train`, `images/val`, `images/test` dan pasangan `labels/train`, `labels/val`, `labels/test`. Dataset tidak disertakan dalam ZIP.

## Konfigurasi
Saat pertama dijalankan, `run.bat` membuat `configs/data.yaml` dari template. Edit nilai `path` agar menunjuk ke folder dataset. Contoh: `D:/RoadDamageDetection_Streamlit/data/yolo_dataset`. Template memakai empat kelas D00, D10, D20, D40.

## Menjalankan
Klik dua kali `run.bat`, tunggu instalasi selesai, lalu buka `http://localhost:8501`. Alternatif PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Catatan
Jalankan satu training pada satu waktu. Untuk laptop dengan RAM 8 GB dan GPU 4 GB, mulai dengan image size 416, batch 1, workers 0; bila kehabisan VRAM coba image size 320 atau device `cpu` (lebih lambat). Ultralytics dapat mengunduh `yolov8n.pt` saat pertama kali digunakan jika internet tersedia.

Ini adalah kerangka aplikasi mandiri. Dataset, weights, dan hasil eksperimen tidak disertakan. Halaman preview augmentasi hanya untuk visualisasi; pemilihan eksperimen di halaman training belum otomatis menerapkan pipeline augmentasi E1–E4. Integrasi dan validasi augmentasi penelitian harus dilakukan sebelum training final agar perbandingan ilmiah valid.
