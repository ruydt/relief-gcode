# Relief G-code tester

Local web UI for turning a depth-map image into verified ball-end CNC G-code
for relief carving (stone / wood). Wraps `relief_gcode.py`.

## Run

    pip install -r requirements.txt
    python3 app.py
    # open http://127.0.0.1:5050

Everything runs on your machine; no images or files leave it.

## Files
- `app.py`          - Flask server (generate / preview / download endpoints)
- `index.html`      - the UI
- `relief_gcode.py` - the generator + simulator (importable on its own)
- `requirements.txt`

## Flow
1. Upload a depth map (white = high). Optionally a photo for fine detail.
2. Pick strategy: **Single pass** (skip roughing - flat stock) or **Rough + finish**.
3. Pick origin: **Center** or **Corner** zero.
4. Set tool / feeds / depth. Press **Generate & check**.
5. The simulator verdict gates the download:
   - **GO** = no gouges, no unsafe rapids, no dive past the max-plunge-drop limit.
   - **DO NOT RUN** = problems listed; download is blocked until fixed.
6. Download the `.nc`, copy to a FAT32 USB, load on the controller.

## Safety note
The verdict is a geometric simulation, not a guarantee. Always do an air pass
(zero Z above the stock) before the first real cut, and keep coolant running
for stone.