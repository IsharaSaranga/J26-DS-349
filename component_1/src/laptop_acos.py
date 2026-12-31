"""Import official Laptop-ACOS TSV and evaluate only after taxonomy mapping approval.
Source: https://github.com/NUSTM/ACOS ; Cai, Xia and Yu (ACL 2021).
Official format: sentence TAB aspect_span category polarity opinion_span (repeated).
No fake product identifiers or gold labels. NULL (-1,-1) is annotated implicit aspect.
"""
import argparse,json
from pathlib import Path
import pandas as pd
from train_final import LABELS,GROUPS,ROOT
from external_gold import evaluate
from final_data import text_key
import torch

def parse(path):
    rows=[]
    for i,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        text,*quads=line.split('\t'); rid=f'acos_{path.stem}_{i:05}'
        for q in quads:
            if not q.strip():continue
            asp,category,pol,op=q.split(); rows.append({'review_id':rid,'text':text,'source_category':category,'sentiment':{'0':'negative','1':'neutral','2':'positive'}[pol],'explicit_implicit':'implicit' if asp=='-1,-1' else 'explicit'})
    return pd.DataFrame(rows)

