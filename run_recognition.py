#!/usr/bin/env python3
import subprocess
import sys
import os

proj_root = os.path.dirname(os.path.abspath(__file__))
script = os.path.join(proj_root, "scripts", "realtime_recognize.py")

print("=" * 60)
print("FACE RECOGNITION SYSTEM")
print("=" * 60)
print(f"Starting: {script}")
print("Press 'q' in the camera window to quit")
print("-" * 60)

result = subprocess.run([sys.executable, script], cwd=proj_root)
sys.exit(result.returncode)
