# scripts/print_labels.py
import pickle, os
p = os.path.join(os.path.dirname(__file__), "..", "models", "labels.pkl")
p = os.path.abspath(p)
print("labels.pkl path:", p)
if not os.path.exists(p):
    print("labels.pkl not found")
else:
    d = pickle.load(open(p,'rb'))
    print("type:", type(d))
    print(d)
    # if dict, invert; if list, enumerate
    if isinstance(d, dict):
        inv = {v:k for k,v in d.items()}
    else:
        inv = {i:uid for i,uid in enumerate(d)}
    print("inv (int->user):", inv)
