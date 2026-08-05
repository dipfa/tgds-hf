DPI = 600
FS_TXT = 8
FS_LEG = 8
BG_COLOR = 'lightgrey'
BG_ALPHA = 0.67

LEG_MODELS = {
    'LR': 'LR',
    'XGB': 'XGBoost',
    'cehr_bert': 'BERT', # 'CEHR-BERT'
    'cehr_xlnet': 'XLNet', # 'CEHR-XLNet'
    'cehr_modernbert': 'MBERT', # 'CEHR-ModernBERT'
    'ehr_llama': 'Llama', # 'EHRLlama'
    'ehr_mamba': 'Mamba', # 'EHRMamba'
    'ehr_mamba2': 'Mamba2' # 'EHRMamba2'
}

COLORS_MODELS = {
    'LR': 'tab:brown',
    'XGB': 'gold',
    'cehr_bert': 'lightskyblue',
    'cehr_xlnet': 'tab:pink',
    'cehr_modernbert': 'royalblue',
    'ehr_llama': 'tab:orange',
    'ehr_mamba': 'tab:olive',
    'ehr_mamba2': 'tab:green'
}

MARKER_MODELS = {
    'LR': 'v',
    'XGB': '^',
    'cehr_bert': 'D',
    'cehr_xlnet': 'h',
    'cehr_modernbert': 'o',
    'ehr_llama': 'P',
    'ehr_mamba': 's',
    'ehr_mamba2': 'X'
}

SIZES = {
    'tiny': 6.5, 
    'small': 8, 
    'medium': 10
}

CONTEXT_MARKERS = {
    128: 'X', 
    256: '^', 
    512: 's'
}

TITLES_LONG = {
    0: '$T_1$: One-year clinical instability after initial HF diagnosis', 
    1: '$T_2$: One-year mortality after initial HF diagnosis', 
    2: '$T_3$: One-year mortality after latest hospitalization' 
}

LEG_SIZE = {
    'base': 'Default', 
    'tiny': 'Tiny',
    'small': 'Small',
    'medium': 'Medium'
}
