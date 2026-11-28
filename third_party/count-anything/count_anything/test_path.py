import sys, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
print(f"Script: {__file__}")
print(f"Resolved: {os.path.abspath(p)}")
sys.path.insert(0, p)
from count_anything.model_builder import build_count_anything_model
print("OK")
