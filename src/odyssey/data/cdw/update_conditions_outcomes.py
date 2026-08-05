"""Update the predicted conditions vocabulary w.o. rerunning format_data.py"""
import os
import json

from odyssey.configs import load_params
from odyssey.configs.config import base_parser
from odyssey.configs.config import get_seq_data_path

if __name__ == "__main__":
    # ---------------------
    # 0. Preparation
    # ---------------------
    # Load arguments
    parser = base_parser()
    args = parser.parse_args()
    print(args)

    params = load_params()

    # Create data dir
    SEQ_DATA_DIR = get_seq_data_path(args)
    VOCAB_DIR = os.path.join(SEQ_DATA_DIR, "vocab")

    # ---------------------
    # 1. Update conditions
    # ---------------------
    # Vocab conditions to predict
    common_conditions = params['conditions']['common_conditions']
    rare_conditions = params['conditions']['rare_conditions']
    
    # json files
    with open(os.path.join(os.path.join(VOCAB_DIR), "common_conditions.json"), "w") as file:
        json.dump(common_conditions, file, indent=4)

    with open(os.path.join(os.path.join(VOCAB_DIR), "rare_conditions.json"), "w") as file:
        json.dump(rare_conditions, file, indent=4)
