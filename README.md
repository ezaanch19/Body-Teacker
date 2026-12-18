# Hand, Finger and Eye Tracker

Opens your webcam and shows, live:

- which **hand** is in view (left / right)
- **how many fingers** are up on each hand, and which ones
- where your **eyes** are looking: LEFT, RIGHT or CENTER

Hands and eyes are only tracked: no dots or lines are drawn on them.
- a **blink** counter

## Setup (one time only)

1. Install **Python 3.12** from https://www.python.org/downloads/
   (on the first install screen, tick **"Add python.exe to PATH"**).
   Use 3.12: MediaPipe does not support the newest Python versions yet.
2. Open PowerShell in this folder and install the libraries:

   ```powershell
   python -m pip install -r requirements.txt
   ```

## Run it

```powershell
python tracker.py
```

Click on the video window and press **Q** to quit, or close the window with its **X**.

In **VS Code**, open this folder and press **F5** ("Run Hand, Finger and Eye Tracker").

## Things to try changing (in `tracker.py`, section 1)

| Setting | What it does |
|---|---|
| `CAMERA_INDEX` | Use `1` if you have a second (USB) camera |
| `BLINK_THRESHOLD` | Raise it if blinks are missed, lower it if it counts blinks you didn't make |
| `LOOK_LEFT_LIMIT` / `LOOK_RIGHT_LIMIT` | Make gaze detection more or less sensitive |

## How the program works

1. **OpenCV** reads one picture (frame) at a time from the camera.
2. **MediaPipe Hands** finds 21 points on each hand. A finger counts as "up"
   when its tip is higher than the joint below it.
3. **MediaPipe Face Mesh** finds 478 points on your face, including the irises.
   - Blink: eye height ÷ eye width gets very small when the eye closes.
   - Gaze: where the iris sits between the two eye corners (0 = left, 1 = right).
4. Everything is drawn on the frame and shown in a window, over and over, very fast.
