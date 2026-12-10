"""M6 explicit prepare/train/reload CLI; no training or GPU import at module import."""
from __future__ import annotations
import argparse
import importlib.metadata
import math
import platform
import random
import time
from pathlib import Path
from .tiny_data import config, digest, read_json, read_rows, write_json, verify, seal, collate_examples


def source_hashes():
    return {name:digest(Path(__file__).with_name(name)) for name in ('tiny.py','tiny_model.py','tiny_data.py')}


def runtime():
    return {'python':platform.python_version(),'torch':importlib.metadata.version('torch'),'tokenizers':importlib.metadata.version('tokenizers')}


def device_for(cfg,torch):
    requested=cfg.get('device','auto')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if requested=='auto' else requested
    if device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA requested but unavailable')
    return torch.device(device)


def load_prepared(cfg,root):
    directory=Path(root)/cfg['prepared_dir']; verify(directory,['manifest.json','effective_config.json','tokenizer.json','train.jsonl','validation.jsonl'])
    prepared=read_json(directory/'effective_config.json'); meta=read_json(directory/'manifest.json')
    if meta.get('stage')!='M6_corpus' or meta.get('status')!='ready': raise ValueError('Prepared corpus not ready')
    # Only batch/accumulation/device may differ for a documented OOM fallback.
    if any(cfg[k]!=v for k,v in prepared.items() if k not in ('batch_size','accumulation','device','prepared_dir')):
        raise ValueError('Prepared config changed; prepare a new artifact')
    rows={s:read_rows(directory/(s+'.jsonl')) for s in ('train','validation')}
    if any(len(rows[s])!=meta['counts'][s] for s in rows): raise ValueError('Prepared count mismatch')
    from .tiny_data import load_corpus
    _,current=load_corpus(cfg,root)
    if current!=meta['contract']: raise ValueError('Source corpus contract changed')
    return directory,meta,rows


def train(config_path,root,output_dir,mode,resume_from=None):
    if mode!='pilot': raise ValueError('Only real-corpus pilot here; synthetic smoke is the unittest suite')
    cfg=config(config_path); directory,meta,rows=load_prepared(cfg,root)
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from .tiny_model import TinyTransformer,target_loss
    torch.manual_seed(cfg['seed']); random.seed(cfg['seed'])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg['seed'])
    torch.use_deterministic_algorithms(True)
    device=device_for(cfg,torch)
    arch={k:cfg[k] for k in ('context','layers','d_model','heads','ffn','dropout')}; arch['vocab_size']=meta['vocab_size']
    contract={'prepared_complete_sha256':digest(directory/'COMPLETE.json'),'config':cfg,'source_hashes':source_hashes(),'versions':runtime()}
    model=TinyTransformer(arch).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    start_epoch=0; best_loss=float('inf'); stale=0; history=[]; best_state=None
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if resume_from:
        resume=Path(resume_from); verify(resume,['state.pt'])
        state=torch.load(resume/'state.pt',map_location='cpu',weights_only=True)
        if state['contract']!=contract: raise ValueError('Resume contract changed')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng']); random.setstate(state['python_rng'])
        if device.type=='cuda' and state['cuda_rng']: torch.cuda.set_rng_state_all(state['cuda_rng'])
        start_epoch=state['epoch']; best_loss=state['best_loss']; stale=state['stale']; history=state['history']; best_state=state['best_model']
        if start_epoch>=cfg['epochs'] or stale>=cfg['patience']: raise ValueError('Run already finished')
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=False)
    import shutil
    shutil.copyfile(directory/'tokenizer.json',output/'tokenizer.json')
    write_json(output/'effective_config.json',cfg); write_json(output/'architecture.json',arch); write_json(output/'prepared_manifest.json',meta)
    env={'versions':runtime(),'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None}
    write_json(output/'environment.json',env)
    started=time.perf_counter(); grad_seen=False
    updates=sum(h.get('optimizer_updates',0) for h in history)
    manifest={'stage':'M6','status':'running','mode':mode,'contract':contract,'parameters':sum(p.numel() for p in model.parameters()),'quality_review_status':'pending','history':history}
    write_json(output/'manifest.json',manifest)
    pad=1
    def batch(features):
        return {k:torch.tensor(v,dtype=torch.long,device=device) for k,v in collate_examples(features,pad).items()}
    try:
        for epoch in range(start_epoch,cfg['epochs']):
            model.train(); order=list(range(len(rows['train']))); random.shuffle(order)
            batches=[order[i:i+cfg['batch_size']] for i in range(0,len(order),cfg['batch_size'])]
            total_loss=0.; total_tokens=0; epoch_updates=0
            for start in range(0,len(batches),cfg['accumulation']):
                group=[batch([rows['train'][i] for i in ix]) for ix in batches[start:start+cfg['accumulation']]]
                denominator=sum(int((b['labels'][:,1:]!=-100).sum()) for b in group); optimizer.zero_grad(set_to_none=True)
                for b in group:
                    loss,n=target_loss(model(b['input_ids'],b['attention_mask']),b['labels'])
                    if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
                    (loss*n/denominator).backward(); total_loss+=loss.item()*n; total_tokens+=n
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
                grad_seen=grad_seen or norm.item()>0; optimizer.step(); updates+=1; epoch_updates+=1
            model.eval(); val_sum=0.; val_tokens=0
            with torch.no_grad():
                for i in range(0,len(rows['validation']),cfg['batch_size']):
                    b=batch(rows['validation'][i:i+cfg['batch_size']]); loss,n=target_loss(model(b['input_ids'],b['attention_mask']),b['labels'])
                    if not torch.isfinite(loss): raise ValueError('Nonfinite validation loss')
                    val_sum+=loss.item()*n; val_tokens+=n
            val=val_sum/val_tokens; improved=val<best_loss
            if improved:
                best_loss=val; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: stale+=1
            history.append({'epoch':epoch+1,'train_loss':total_loss/total_tokens,'validation_loss':val,'target_tokens':total_tokens,'optimizer_updates':epoch_updates})
            checkpoint=output/f'checkpoint-{epoch+1}'; checkpoint.mkdir()
            torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'best_model':best_state,
                'epoch':epoch+1,'best_loss':best_loss,'stale':stale,'history':history,'contract':contract,
                'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []},checkpoint/'state.pt')
            seal(checkpoint); print(history[-1],flush=True)
            if stale>=cfg['patience']: break
        model.load_state_dict(best_state); model.eval()
        probe=rows['validation'][0]['input_ids'][:min(12,cfg['context'])]
        with torch.no_grad(): reference=model(torch.tensor([probe],device=device)).cpu()
        torch.save({'model':best_state,'probe_ids':probe,'probe_logits':reference,'reload_sample':rows['validation'][0]},output/'model.pt')
        manifest.update(status='trained',history=history,best_epoch=min(history,key=lambda h:(h['validation_loss'],h['epoch']))['epoch'],
            best_validation_loss=best_loss,optimizer_updates=updates,gradient_finite=True,gradient_nonzero=grad_seen,
            weights_changed=any(not torch.equal(initial[k],v) for k,v in best_state.items()),training_seconds=time.perf_counter()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
        if not grad_seen or not manifest['weights_changed']: raise ValueError('No learning evidence')
        write_json(output/'manifest.json',manifest); seal(output); return manifest
    except Exception as error:
        manifest.update(status='failed',error_type=type(error).__name__,error=str(error),history=history)
        if isinstance(error,torch.cuda.OutOfMemoryError): manifest['oom_action']='New run: batch_size=1, accumulation=16; same architecture/corpus'
        write_json(output/'manifest.json',manifest); write_json(output/'FAILED.json',manifest); raise


def load_model(run_dir,device=None):
    import torch
    from .tiny_model import TinyTransformer
    run=Path(run_dir); verify(run,['model.pt','architecture.json','tokenizer.json','manifest.json','effective_config.json'])
    cfg=read_json(run/'effective_config.json'); manifest=read_json(run/'manifest.json')
    if manifest.get('status')!='trained': raise ValueError('Model run not trained')
    if manifest['contract']['versions']!=runtime(): raise ValueError('Runtime differs from training; use recorded versions')
    if manifest['contract']['source_hashes']['tiny_model.py']!=digest(Path(__file__).with_name('tiny_model.py')): raise ValueError('Model implementation changed')
    device=device_for(cfg,torch) if device is None else torch.device(device)
    state=torch.load(run/'model.pt',map_location='cpu',weights_only=True)
    model=TinyTransformer(read_json(run/'architecture.json')); model.load_state_dict(state['model']); model.to(device).eval()
    from tokenizers import Tokenizer
    return model,Tokenizer.from_file(str(run/'tokenizer.json')),state,device


def reload_check(run_dir,output_dir):
    import torch
    from .tiny_model import target_loss
    model,tok,state,device=load_model(run_dir)
    with torch.no_grad(): actual=model(torch.tensor([state['probe_ids']],device=device)).cpu()
    torch.testing.assert_close(actual,state['probe_logits'],rtol=1e-4,atol=1e-5)
    sample=state['reload_sample']
    from .tiny_data import collate_examples
    features={k:torch.tensor(v,device=device) for k,v in collate_examples([sample],tok.token_to_id('<|pad|>')).items()}
    with torch.no_grad(): loss,_=target_loss(model(features['input_ids'],features['attention_mask']),features['labels'])
    if not torch.isfinite(loss): raise ValueError('Reload loss not finite')
    ids=list(sample['input_ids'][:sample['target_start']]); generated=[]
    with torch.no_grad():
        for _ in range(min(32,model.config['context']-len(ids))):
            token=int(model(torch.tensor([ids],device=device))[0,-1].argmax()); generated.append(token); ids.append(token)
            if token==tok.token_to_id('<|eos|>'): break
    if not generated: raise ValueError('Reload generated no tokens')
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=False)
    result={'status':'passed','run_complete_sha256':digest(Path(run_dir)/'COMPLETE.json'),'versions':runtime(),
            'probe_logits_match':True,'reload_loss':loss.item(),'generated_tokens':len(generated),'quality_review_status':'pending'}
    write_json(output/'check.json',result); seal(output); return result


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    for name in ('prepare','train'):
        p=sub.add_parser(name); p.add_argument('--config',required=True); p.add_argument('--root',default='.'); p.add_argument('--output-dir',required=True)
        if name=='train': p.add_argument('--mode',choices=['pilot'],default='pilot'); p.add_argument('--resume-from')
    p=sub.add_parser('reload-check'); p.add_argument('--run-dir',required=True); p.add_argument('--output-dir',required=True)
    p=sub.add_parser('dev')
    for name in ('run-dir','golden-dir','output-dir','reload-dir'): p.add_argument('--'+name,required=True)
    p.add_argument('--root',default='.')
    args=parser.parse_args(); values=vars(args); command=values.pop('command')
    if command=='prepare':
        from .tiny_data import prepare
        values['config_path']=values.pop('config'); result=prepare(**values)
    elif command=='train': values['config_path']=values.pop('config'); result=train(**values)
    elif command=='reload-check': result=reload_check(**values)
    else:
        from .tiny_dev import generate_dev
        result=generate_dev(**values,config=None)
    import json
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=='__main__': main()
