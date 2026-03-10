# Face Attendance System - Setup Guide

## Prerequisites
- Python 3.8+
- Webcam/Camera
- MySQL database (running)

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create database and tables:
```bash
mysql -u attendance_app -p < db/schema.sql
```
(Enter password: `VeryStr0ngPassword!`)

## Quick Start

### Step 1: Register a User
1. Start the web app:
```bash
python app.py
```

2. Open browser: `http://localhost:5000`

3. Click **"Register New User"**
4. Enter User ID and Name
5. A camera window will open - **press SPACE** to capture images (80 total)
6. Press ESC when done

### Step 2: Train the Model
After registering at least one user, train the model:
```bash
python scripts/train_lbph.py
```

Output should show:
```
Training for user 101 (label 0)
✓ Model trained successfully
```

### Step 3: Start Recognition
Open a **NEW** command prompt window and run:
```bash
python run_recognition.py
```

A camera window will open showing:
- ✓ Green box: Face recognized (match found)
- ✗ Red box: Face detected but not recognized
- Confidence scores

The window will **auto-close** after first successful match.

### Step 4: Check Attendance
Go to `http://localhost:5000` and click **"View Attendance Logs"** to see recorded entries.

## Troubleshooting

**Camera not opening?**
- Ensure no other app is using the camera
- Try changing camera index: Edit `scripts/realtime_recognize.py` line 84:
  ```python
  cap = cv2.VideoCapture(1)  # Try 0, 1, 2, etc.
  ```

**Model not training?**
- Ensure at least 20 images per user
- Check `data/raw/` folder has user folders
- Run: `python scripts/train_lbph.py` directly

**Face not recognized?**
- Adjust confidence threshold in `scripts/realtime_recognize.py` line 26:
  ```python
  CONFIDENCE_THRESHOLD = 70.0  # Try 50-100
  ```
- Recapture images with better lighting and angles

**Database connection error?**
- Verify MySQL is running
- Check `.env` file has correct credentials
- Ensure database exists: `python scripts/debug_db.py`

## File Structure
```
├── app.py                  # Flask web application
├── run_recognition.py      # Run face recognition
├── scripts/
│   ├── capture.py         # Capture training images
│   ├── train_lbph.py      # Train the model
│   └── realtime_recognize.py  # Real-time recognition
├── data/raw/              # Training images
├── models/                # Trained model files
├── db/                    # Database utilities
└── templates/             # Web interface
```

## Key Commands
| Command | Purpose |
|---------|---------|
| `python app.py` | Start web interface (http://localhost:5000) |
| `python run_recognition.py` | Start real-time face recognition |
| `python scripts/train_lbph.py` | Train/retrain the model |
| `python scripts/test_recognition.py` | Test recognition accuracy |

## Tips
- More images = better accuracy (80-100 per user recommended)
- Vary lighting, angles, and distances when capturing
- Use confidence threshold 50-80 for best results
- Press 'q' in camera window to quit recognition
