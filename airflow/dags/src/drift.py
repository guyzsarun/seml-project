import pickle
from alibi_detect.cd import KSDrift

def initialize_detector(X_ref, p_val):
    return KSDrift(X_ref, p_val=p_val)

def save_detector(detector, path):
    with open(path, "wb") as f:
        pickle.dump(detector, f)

def load_detector(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def detect_drift(detector, X_new):
    preds = detector.predict(X_new)
    return preds["data"]["is_drift"]
