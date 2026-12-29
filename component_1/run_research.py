"""VS Code entry point. Each stage writes a new result folder; no prior results overwritten."""
import argparse, subprocess,sys,json,zipfile,datetime,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def run(*args):
    command=[sys.executable,*map(str,args)];print('RUN:',subprocess.list2cmdline(command),flush=True);subprocess.run(command,cwd=ROOT,check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['check','smoke','main','low','external','all','bundle']);p.add_argument('--batch',type=int,default=8);p.add_argument('--epochs',type=int,default=8);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);p.add_argument('--model',default='roberta-base');p.add_argument('--data-dir',type=Path,default=ROOT/'data/research_benchmark');p.add_argument('--run-id',default=datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));p.add_argument('--include-checkpoints',action='store_true');a=p.parse_args()
    if not a.run_id.replace('_','').replace('-','').isalnum():p.error('run ID must be alphanumeric, underscore or hyphen')
    if a.stage=='bundle':
        out=ROOT/f'c1_results_{a.run_id}.zip';base=ROOT/'results';
        if out.exists():p.error('Bundle already exists; use a different run ID')
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
            for f in base.rglob('*'):
                if not f.is_file() or not any(x.startswith(('research_','external_','smoke_')) for x in f.relative_to(base).parts):continue
                if not a.include_checkpoints and ('model' in f.parts or f.suffix in {'.pt','.bin','.safetensors'}):continue
                z.write(f,f.relative_to(ROOT))
            for f in (ROOT/'data/research_benchmark').glob('*'):
                if f.name not in ['reviews.csv','gold_pairs.csv','sentiment.csv']:z.write(f,f.relative_to(ROOT))
        print('Upload this ZIP for evaluation:',out);return
    if a.stage=='check':
        run('-m','pytest','-q');run('src/research_data.py','benchmark','--output',ROOT/'data/research_benchmark');
        if not (ROOT/'taxonomy/validation/ontology_review.csv').exists():run('src/annotation_workflow.py','ontology','--output','taxonomy/validation');
        import torch
        print('Python',sys.version,'Torch',torch.__version__,'CUDA',torch.cuda.is_available());
        if torch.cuda.is_available():print('GPU:',torch.cuda.get_device_name(0))
        for d in ('transformers','pandas','numpy','scipy','scikit-learn','pyyaml'):
            try:print(d,importlib.metadata.version(d))
            except importlib.metadata.PackageNotFoundError:print(d,'MISSING: install requirements-final.txt')
        return
    data=a.data_dir.resolve()
    if not (data/'reviews.csv').exists():
        if a.stage=='external':p.error('External gold dataset must be prepared first')
        run('src/research_data.py','benchmark','--output',data)
    if a.stage=='external':
        manifest=data/'dataset_manifest.json'
        if not manifest.exists() or 'external_reviews' not in json.loads(manifest.read_text()):p.error('Use separately prepared external gold data directory')
    def train(tag,extra,smoke=False):
        out=ROOT/'results'/f'{tag}_{a.run_id}';common=['src/train_ogust.py','--data-dir',data,'--output',out,'--model',a.model,'--batch',a.batch,'--epochs',1 if smoke else a.epochs,'--seeds',*(a.seeds[:1] if smoke else a.seeds)]
        run(*common,*extra); print('Results:',out)
    if a.stage=='smoke':train('smoke',['--max-train',80,'--variants','ogust','b5_aspect_query','ogust_shuffled_ontology','--baselines','b2','--joint-baseline','--save-first-seed'],True)
    if a.stage in ('main','all'):train('research_main',['--joint-baseline','--compare-sent-hint','--save-first-seed'])
    if a.stage in ('low','all'):train('research_low',['--variants','ogust','--baselines','b1','b2','--low-resource','.1','.25','.5','1','--low-resource-sentiment'])
    if a.stage=='external':train('external_confirmatory',['--joint-baseline','--compare-sent-hint','--save-first-seed'])
if __name__=='__main__':main()
