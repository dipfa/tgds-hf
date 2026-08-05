import os
import yaml

def load_params():
    params_path = os.path.join(os.path.dirname(__file__), "params.yaml")
    
    with open(params_path, encoding="utf-8") as f:
        return yaml.safe_load(f)
