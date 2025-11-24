# scripts/test_predictions.py
import os, cv2, pickle
from collections import Counter

proj = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL = os.path.join(proj, "models", "lbph_model.yml")
LABELS = os.path.join(proj, "models", "labels.pkl")
DATA = os.path.join(proj, "data", "raw")

if not os.path.exists(MODEL) or not os.path.exists(LABELS):
    print("Missing model or labels.")
    raise SystemExit

# load model
model = cv2.face.LBPHFaceRecognizer_create()
model.read(MODEL)

label_map = pickle.load(open(LABELS,'rb'))
if isinstance(label_map, dict):
    inv = {v:k for k,v in label_map.items()}
else:
    inv = {i:uid for i,uid in enumerate(label_map)}

results = {}
for folder in sorted(os.listdir(DATA)):
    fp = os.path.join(DATA, folder)
    if not os.path.isdir(fp): continue
    uid = folder.split("_",1)[0]
    counts = Counter()
    total = 0
    for fn in sorted(os.listdir(fp)):
        if not fn.lower().endswith(('.jpg','.png','.jpeg')): continue
        img = cv2.imread(os.path.join(fp,fn), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        try:
            img = cv2.resize(img,(200,200))
            lbl, conf = model.predict(img)
            pred_uid = inv.get(lbl, "??")
            counts[pred_uid] += 1
            total += 1
        except Exception as e:
            print("Error on", fn, e)
    results[uid] = (total, dict(counts))
    print(f"{uid}: {total} images -> predictions: {dict(counts)}")

# summary
print("\nSummary:")
for uid,(tot,cnts) in results.items():
    print(uid, "total", tot, "pred top:", sorted(cnts.items(), key=lambda x:-x[1])[:3])
