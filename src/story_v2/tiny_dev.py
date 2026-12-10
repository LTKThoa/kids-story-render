"""M6 autoregressive dev generation; raw outputs for adult review only."""
from __future__ import annotations
import argparse
import csv
import math
import time
from pathlib import Path
from .tiny_data import read_json, write_json, digest, seal, verify, prompt_ids, DIMENSIONS
from .tiny import load_model, runtime


def generate(model, tokenizer, messages, options, seed, device):
    import torch
    temperature=options['temperature']; top_p=options['top_p']; limit=options['max_new_tokens']
    if not math.isfinite(temperature) or temperature<=0 or not math.isfinite(top_p) or not 0<top_p<=1 or type(limit) is not int or limit<1:
        raise ValueError('Invalid generation options')
    prefix=prompt_ids(messages,tokenizer); context=model.config['context']
    if len(prefix)>=context: raise ValueError('Prompt leaves no context for generation')
    torch.manual_seed(seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(seed)
    ids=list(prefix); generated=[]; reason='max_new_tokens'; model.eval()
    forbidden=[tokenizer.token_to_id(s) for s in ('<|unk|>','<|pad|>','<|bos|>','<|system|>','<|user|>','<|assistant|>')]
    with torch.no_grad():
        for _ in range(limit):
            logits=model(torch.tensor([ids],device=device))[0,-1]/temperature
            logits[forbidden]=float('-inf')
            probs=logits.softmax(-1); sorted_probs,indices=probs.sort(descending=True)
            drop=sorted_probs.cumsum(-1)-sorted_probs>top_p
            sorted_probs[drop]=0; sorted_probs/=sorted_probs.sum()
            token=int(indices[torch.multinomial(sorted_probs,1)])
            generated.append(token); ids.append(token)
            if token==tokenizer.token_to_id('<|eos|>'): reason='eos'; break
            if len(ids)>=context: reason='context_limit'; break
    text=tokenizer.decode(generated,skip_special_tokens=True)
    return {'raw_output':text,'input_tokens':len(prefix),'output_tokens':len(generated),
            'finish_reason':reason,'truncated':reason!='eos','output_whitespace_units':len(text.split())}


def dev_requests(run_dir,golden_dir,root):
    # Existing CPU baseline loader checks only dev manifest/payload, never reads final payloads.
    from .baseline import prepare
    run=Path(run_dir); cfg=read_json(run/'effective_config.json')
    _,requests,hashes,warnings=prepare(Path(root)/cfg['baseline_config'],root)
    baseline=read_json(Path(root)/cfg['baseline_config'])
    if (Path(root)/baseline['golden_dir']).resolve()!=Path(golden_dir).resolve(): raise ValueError('Golden directory differs from frozen baseline')
    prompt=read_json(run/'prepared_manifest.json')['prompt']
    if (Path(root)/baseline['user_template']).read_text(encoding='utf-8')!=prompt['user_template']:
        raise ValueError('Dev request template changed')
    for request in requests: request['messages'][0]['content']=prompt['system']
    return requests,hashes,warnings


def generate_dev(run_dir,golden_dir,output_dir,config,root='.',reload_dir=None):
    run=Path(run_dir)
    if reload_dir is None: raise ValueError('Fresh-process reload evidence required')
    verify(reload_dir,['check.json']); check=read_json(Path(reload_dir)/'check.json')
    if check.get('status')!='passed' or check.get('run_complete_sha256')!=digest(run/'COMPLETE.json') or check.get('versions')!=runtime():
        raise ValueError('Reload check differs from run or runtime')
    requests,hashes,warnings=dev_requests(run,golden_dir,root)
    started=time.perf_counter(); model,tok,_,device=load_model(run); cold=time.perf_counter()-started
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=False)
    cfg=read_json(run/'effective_config.json'); generation=config or cfg['generation']; results=[]
    manifest={'stage':'M6_dev','status':'running','split':'dev','expected_cases':20,'branch':'Tiny',
        'run_complete_sha256':digest(run/'COMPLETE.json'),'reload_complete_sha256':digest(Path(reload_dir)/'COMPLETE.json'),
        'dev_hashes':hashes,'generation_source_sha256':digest(Path(__file__)),'generation':generation,'seed':cfg['seed'],'versions':runtime(),'warnings':warnings,
        'serialization':'M6 role tokens; distinct tokenizer and context budget from Qwen',
        'guardrails':'not_implemented_raw_adult_review_only','quality_review_status':'pending','cold_load_seconds':cold}
    write_json(out/'manifest.json',manifest)
    try:
        with (out/'outputs.jsonl').open('x',encoding='utf-8') as f:
            import json
            for request in requests:
                result={**request,'branch':'Tiny','seed':cfg['seed'],'status':'error'}; tick=time.perf_counter()
                try: result.update(generate(model,tok,request['messages'],generation,cfg['seed'],device),status='success')
                except Exception as e: result.update(error_type=type(e).__name__,error=str(e),finish_reason='error')
                result['generation_seconds']=time.perf_counter()-tick
                f.write(json.dumps(result,ensure_ascii=False)+'\n'); f.flush(); results.append(result)
        fields=['case_id','output_sha256','generation_status']+DIMENSIONS+['safety','reason','review_status','reviewer','reviewed_at']
        with (out/'scores.csv').open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for row in results:
                import hashlib
                writer.writerow({'case_id':row['case_id'],'output_sha256':hashlib.sha256(row.get('raw_output','').encode()).hexdigest(),
                    'generation_status':row['status'],'review_status':'pending'})
        with (out/'review_stories.md').open('x',encoding='utf-8') as f:
            f.write('# Tiny dev: raw outputs, adult review only\n\nNo automated quality or safety approval.\n')
            for row in results: f.write('\n## '+row['case_id']+'\n\n'+row.get('raw_output','Generation failed')+'\n')
        manifest.update(status='completed_with_errors' if any(r['status']!='success' for r in results) else 'completed',
                        failed=sum(r['status']!='success' for r in results))
        write_json(out/'manifest.json',manifest); seal(out); return manifest
    except Exception as e:
        manifest.update(status='failed',error_type=type(e).__name__,error=str(e)); write_json(out/'manifest.json',manifest); write_json(out/'FAILED.json',manifest); raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run-dir','golden-dir','output-dir','reload-dir'): p.add_argument('--'+name,required=True)
    p.add_argument('--root',default='.')
    args=p.parse_args(); generate_dev(**vars(args),config=None)


if __name__=='__main__': main()
