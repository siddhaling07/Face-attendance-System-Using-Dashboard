import os, pickle

proj = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
data = os.path.join(proj, "data", "raw")
out  = os.path.join(proj, "models", "labels.pkl")

uids = []
for d in sorted(os.listdir(data)):
    p = os.path.join(data, d)
    if os.path.isdir(p):
        uids.append(d.split("_")[0])

os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "wb") as f:
    pickle.dump(uids, f)

print("Wrote labels.pkl:", uids)
