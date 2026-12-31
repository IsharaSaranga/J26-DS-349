"""Prepare the verified shared review pool for C1. Never generate replacement IDs."""
import argparse
from pathlib import Path
import pandas as pd

def prepare(df, mapping):
    missing=set(mapping.values())-set(df.columns)
    if missing: raise ValueError(f'Missing source columns: {sorted(missing)}')
    result=pd.DataFrame({k:df[v] for k,v in mapping.items()})
    for c in ['review_id','product_id','domain','text','timestamp']:
        if result[c].isna().any() or result[c].astype(str).str.strip().eq('').any(): raise ValueError(f'Missing/blank {c}')
    result['domain']=result.domain.str.strip().str.lower().replace({'smartphone':'phone','smartphones':'phone','mobile phone':'phone','laptops':'laptop'})
    if not result.domain.isin(['phone','laptop']).all(): raise ValueError('Unsupported domain; map categories explicitly')
    if result.review_id.duplicated().any(): raise ValueError('Duplicate review_id: resolve in shared pool first')
    # Keep source timestamps untouched; require parseable dates. Numeric epochs must be normalized upstream.
    if pd.to_datetime(result.timestamp,errors='coerce',utc=True).isna().any(): raise ValueError('Unparseable timestamp')
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    for col in ['review_id','product_id','domain','timestamp','text']: p.add_argument('--'+col.replace('_','-')+'-column',default=col)
    a=p.parse_args(); source=pd.read_csv(a.input,dtype=str,keep_default_na=False); mapping={c:getattr(a,c+'_column') for c in ['review_id','product_id','domain','timestamp','text']}; out=prepare(source,mapping); a.output.parent.mkdir(parents=True,exist_ok=True); out.to_csv(a.output,index=False); print(f'{len(out)} verified rows prepared')
if __name__=='__main__': main()
