"""Plot recorded M6 learning curves and explain validation-selected checkpoint."""
import argparse
import math
from pathlib import Path
from .tiny_data import read_json,write_json,digest,seal


def selection(run_dir):
    run=Path(run_dir); hashes=read_json(run/'COMPLETE.json')
    if digest(run/'manifest.json')!=hashes.get('manifest.json'): raise ValueError('Training manifest hash mismatch')
    manifest=read_json(run/'manifest.json'); history=manifest.get('history',[])
    if manifest.get('stage')!='M6' or manifest.get('status')!='trained' or not history:
        raise ValueError('Require completed M6 training history')
    epochs=[r['epoch'] for r in history]
    if epochs!=list(range(1,len(history)+1)): raise ValueError('Missing/duplicate/out-of-order epochs')
    if any(not math.isfinite(r[k]) for r in history for k in ('train_loss','validation_loss')): raise ValueError('Nonfinite history')
    best=min(history,key=lambda r:(r['validation_loss'],r['epoch']))
    if manifest.get('best_epoch')!=best['epoch'] or manifest.get('best_validation_loss')!=best['validation_loss']:
        raise ValueError('Manifest selection differs from minimum validation loss')
    return manifest,{'best_epoch':best['epoch'],'best_validation_loss':best['validation_loss'],
        'stopped_epoch':history[-1]['epoch'],'selection_rule':'min_validation_loss_then_earliest_epoch',
        'model_file':'model.pt','model_sha256':hashes['model.pt'],
        'source_complete_sha256':digest(run/'COMPLETE.json'),'quality_review_status':'pending',
        'explanation':'Training exports best_model to model.pt; reload/dev use this artifact, not last epoch. No retraining required.'}


def report(run_dir,output_dir):
    manifest,selected=selection(run_dir)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=False)
    history=manifest['history']; epochs=[r['epoch'] for r in history]
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    ax.plot(epochs,[r['train_loss'] for r in history],label='Train loss',marker='o',markersize=3)
    ax.plot(epochs,[r['validation_loss'] for r in history],label='Validation loss',marker='o',markersize=3)
    best=selected['best_epoch']; value=selected['best_validation_loss']
    ax.axvline(best,color='grey',linestyle='--',alpha=.7)
    ax.scatter([best],[value],s=65,color='darkred',zorder=3)
    ax.annotate(f'Selected epoch {best}\nValidation loss = {value:.4f}',xy=(best,value),xytext=(-140,45),textcoords='offset points',arrowprops={'arrowstyle':'->'})
    ax.set(xlabel='Epoch',ylabel='Target-token cross entropy',title='M6 Tiny: recorded training and validation loss')
    ax.grid(alpha=.2); ax.legend(); fig.savefig(out/'learning_curve.png',dpi=160); plt.close(fig)
    write_json(out/'selected_checkpoint.json',selected)
    write_json(out/'history.json',history)
    (out/'REPORT.md').write_text(f"# M6 checkpoint selection\n\nSelected epoch: {best}. Stopped epoch: {selected['stopped_epoch']}. Validation loss: {value:.6f}.\n\nUse the existing model.pt for reload/dev. No retraining at a fixed epoch count. Quality review remains pending.\n",encoding='utf-8')
    seal(out); return selected


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir',required=True); p.add_argument('--output-dir',required=True)
    result=report(**vars(p.parse_args())); import json; print(json.dumps(result,indent=2))


if __name__=='__main__': main()
