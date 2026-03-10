import pickle
import os

models_dir = "models"
labels_path = os.path.join(models_dir, "labels.pkl")
model_path = os.path.join(models_dir, "lbph_model.yml")

print("=" * 60)
print("MODEL CHECK")
print("=" * 60)

if os.path.exists(labels_path):
    try:
        labels = pickle.load(open(labels_path, 'rb'))
        print(f"✓ Labels file OK")
        print(f"  Type: {type(labels)}")
        print(f"  Content: {labels}")
        print(f"  Size: {os.path.getsize(labels_path)} bytes")
    except Exception as e:
        print(f"✗ Labels file corrupted: {e}")
else:
    print(f"✗ Labels file missing: {labels_path}")

if os.path.exists(model_path):
    size = os.path.getsize(model_path)
    print(f"✓ Model file OK")
    print(f"  Size: {size} bytes ({size/1024/1024:.1f} MB)")
    if size > 1000:
        print("  ✓ Size looks good")
    else:
        print("  ✗ Size too small - model not trained")
else:
    print(f"✗ Model file missing: {model_path}")

print("=" * 60)
