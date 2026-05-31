@echo off
echo === OmniVoice Local Setup (Windows) ===

echo.
echo [1/3] Installing PyTorch cu128...
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128

echo.
echo [2/3] Installing server deps...
pip install fastapi>=0.115.0 "uvicorn[standard]>=0.32.0" python-multipart>=0.0.12 soundfile>=0.12.1 numpy>=1.26.0 aiohttp>=3.10.0

echo.
echo [3/3] Installing OmniVoice...
pip install omnivoice

echo.
echo === Done! ===
echo Run server:    python server.py
echo Health check:  curl http://localhost:8000/health
echo Test TTS:      python test_client.py --text "Hello world"
pause
