@echo off
cd /d "%~dp0"
if not exist .venv (py -3.11 -m venv .venv)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist configs\data.yaml (
 copy configs\data.example.yaml configs\data.yaml
 echo Edit configs\data.yaml dan sesuaikan path dataset sebelum training.
 pause
)
streamlit run app.py
pause
