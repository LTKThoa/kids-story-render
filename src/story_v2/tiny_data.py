"""M6 corpus verification and train-only BPE; imports without torch/CUDA."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .sft import preflight, pad_batch

SPECIALS = ['<|unk|>', '<|pad|>', '<|bos|>', '<|eos|>', '<|system|>', '<|user|>', '<|assistant|>']
DIMENSIONS = ['request_adherence','plot_coherence','natural_vietnamese','age_appropriateness','lesson_via_actions']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def seal(directory):
    directory=Path(directory)
    write_json(directory/'COMPLETE.json',{p.relative_to(directory).as_posix():digest(p)
        for p in directory.rglob('*') if p.is_file() and p.name not in ('COMPLETE.json','desktop.ini')})


def verify(directory, required):
    directory=Path(directory).resolve(); hashes=read_json(directory/'COMPLETE.json')
    for name in required:
        if name not in hashes: raise ValueError(f'Missing sealed file: {name}')
    for name, expected in hashes.items():
        path=(directory/name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or digest(path)!=expected:
            raise ValueError(f'Artifact hash mismatch: {name}')
    return hashes


def config(path):
    cfg=read_json(path)
    for key in ('seed','vocab_size','context','layers','d_model','heads','ffn','batch_size','accumulation','epochs','patience'):
        if type(cfg[key]) is not int or cfg[key] < (0 if key=='seed' else 1): raise ValueError(f'Invalid {key}')
    if not 8 <= cfg['vocab_size'] <= 8000 or cfg['d_model'] % cfg['heads'] or cfg['epochs']>30:
        raise ValueError('Invalid vocabulary, attention dimensions or epoch limit')
    if cfg['epochs']>10 and (cfg.get('experiment',{}).get('name')!='m6_accum1_30ep_v1' or cfg['patience']!=3 or (cfg['batch_size'],cfg['accumulation'])!=(4,1)):
        raise ValueError('Beyond 10 epochs requires the approved accum1_30ep experiment with patience 3')
    import math
    for key in ('learning_rate','weight_decay','gradient_clip','dropout'):
        if not isinstance(cfg[key],(int,float)) or not math.isfinite(cfg[key]) or cfg[key]<0: raise ValueError(f'Invalid {key}')
    if cfg['learning_rate']==0 or cfg['gradient_clip']==0 or cfg['dropout']>=1: raise ValueError('Invalid optimization config')
    if (cfg['batch_size'],cfg['accumulation']) not in ((4,4),(4,1),(1,16)): raise ValueError('Use batch/accumulation 4/4, experimental 4/1 or OOM fallback 1/16')
    return cfg


def validate_rows(splits, originals):
    ids=set(); groups={}; hashes={}
    for split in ('train','validation'):
        if not splits[split]: raise ValueError('Empty split')
        groups[split]=set(); hashes[split]=set()
        for row in splits[split]:
            meta=row['metadata']; sid=meta['source_id']; group=meta['m3_group_id']; messages=row['messages']
            if any(str(row.get(k,'')).lower() not in ('',split) for k in ('split','evaluation_split')):
                raise ValueError('Evaluation/final input forbidden')
            if [m.get('role') for m in messages]!=['system','user','assistant']: raise ValueError('Invalid message roles')
            if sid in ids or not group: raise ValueError('Duplicate ID or empty group')
            original=originals.get(sid,{})
            text=messages[-1]['content']; h=hashlib.sha256(text.encode()).hexdigest()
            if (original.get('review_status')!='approved' or original.get('metadata_review_status')!='approved'
                or original.get('m3_group_id')!=group or original.get('processed_text')!=text or meta['target_sha256']!=h):
                raise ValueError('Approval/provenance/target hash mismatch')
            ids.add(sid); groups[split].add(group); hashes[split].add(h)
    if groups['train'] & groups['validation'] or hashes['train'] & hashes['validation']:
        raise ValueError('Split leakage')


def load_corpus(cfg, root):
    root=Path(root); corpus=root/cfg['corpus_dir']
    verify(corpus,['manifest.json','effective_config.json','train.jsonl','validation.jsonl','excluded_pending.json'])
    manifest=read_json(corpus/'manifest.json')
    if manifest.get('stage')!='M5_corpus' or manifest.get('status')!='ready': raise ValueError('Not a ready M5 corpus')
    source_cfg=corpus/'effective_config.json'; source=preflight(source_cfg,root)
    if any(source['input_sha256'][k]!=manifest['input_sha256'].get(k) for k in ('dataset_complete','reviewed_source','selected_prompt')): raise ValueError('M5 provenance changed')
    # Original config bytes differ from sealed effective JSON; its values are checked by preflight.
    splits={s:read_rows(corpus/(s+'.jsonl')) for s in ('train','validation')}
    originals={r['source_id']:r for r in read_rows(root/source['config']['reviewed_source'])}
    validate_rows(splits,originals)
    for split,rows in splits.items():
        source_rows={r['metadata']['source_id']:r for r in source['rows'][split]}
        if len(rows)!=manifest['eligible_counts'][split]: raise ValueError('Count differs from M5')
        for r in rows:
            if source_rows.get(r['metadata']['source_id'])!=r: raise ValueError('Membership differs from M5')
    excluded=read_json(corpus/'excluded_pending.json')
    accepted={r['metadata']['source_id'] for rows in splits.values() for r in rows}
    rejected=[r['source_id'] for r in excluded]
    all_ids={r['metadata']['source_id'] for rows in source['rows'].values() for r in rows}
    if len(set(rejected))!=len(rejected) or accepted & set(rejected) or accepted | set(rejected)!=all_ids:
        raise ValueError('M5 exclusions do not partition source')
    return splits,{'corpus_complete_sha256':digest(corpus/'COMPLETE.json'),'source_hashes':source['input_sha256']}


def check_messages(messages):
    if any(not isinstance(m.get('content'),str) or not m['content'].strip() for m in messages): raise ValueError('Empty content')
    reserved=SPECIALS+['<|im_start|>','<|im_end|>','<|endoftext|>']
    if any(t in m['content'] for m in messages for t in reserved): raise ValueError('Reserved token in content')


def fit_tokenizer(train_rows, vocab_size):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    if not 8 <= vocab_size <= 8000: raise ValueError('Vocabulary outside plan')
    tokenizer=Tokenizer(models.BPE(unk_token=SPECIALS[0]))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    for r in train_rows: check_messages(r['messages'])
    tokenizer.train_from_iterator((m['content'] for r in train_rows for m in r['messages']),
        trainers.BpeTrainer(vocab_size=vocab_size,special_tokens=SPECIALS,show_progress=False))
    return tokenizer


def prompt_ids(messages, tokenizer):
    check_messages(messages)
    ids=[tokenizer.token_to_id('<|bos|>')]
    for message in messages:
        if message['role'] not in ('system','user'): raise ValueError('Prompt must contain system/user only')
        ids += [tokenizer.token_to_id('<|'+message['role']+'|>')]+tokenizer.encode(message['content']).ids
    return ids+[tokenizer.token_to_id('<|assistant|>')]


def encode_example(row, tokenizer, context):
    messages=row['messages']; check_messages(messages)
    if [m['role'] for m in messages]!=['system','user','assistant']: raise ValueError('Invalid roles')
    prefix=prompt_ids(messages[:-1],tokenizer)
    target=tokenizer.encode(messages[-1]['content']).ids+[tokenizer.token_to_id('<|eos|>')]
    ids=prefix+target
    if len(ids)>context: raise ValueError(f'over_context:{len(ids)}>{context}')
    return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':[-100]*len(prefix)+target,'target_start':len(prefix)}


def collate_examples(examples, pad_id):
    return pad_batch(examples,pad_id)


def prepare(config_path, root, output_dir):
    cfg=config(config_path); splits,contract=load_corpus(cfg,root)
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=False)
    try:
        tok=fit_tokenizer(splits['train'],cfg['vocab_size']); tok.save(str(output/'tokenizer.json'))
        import importlib.metadata, platform
        write_json(output/'environment.json',{'python':platform.python_version(),'tokenizers':importlib.metadata.version('tokenizers'),'device':'cpu','training_executed':False})
        encoded={}; errors=[]
        for split,rows in splits.items():
            encoded[split]=[]
            for row in rows:
                try: encoded[split].append({'source_id':row['metadata']['source_id'],**encode_example(row,tok,cfg['context'])})
                except ValueError as e: errors.append({'source_id':row['metadata']['source_id'],'split':split,'reason':str(e)})
        write_json(output/'context_errors.json',errors)
        if errors: raise ValueError('M6 serialization exceeds context or invalid content; shared snapshot unchanged. See context_errors.json')
        for split,rows in encoded.items():
            with (output/(split+'.jsonl')).open('x',encoding='utf-8') as f:
                for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
        manifest={'stage':'M6_corpus','status':'ready','contract':contract,
            'counts':{s:len(r) for s,r in encoded.items()},'source_ids':{s:[r['metadata']['source_id'] for r in rows] for s,rows in splits.items()},
            'max_encoded_length':max(len(r['input_ids']) for rows in encoded.values() for r in rows),
            'preparation_source_sha256':digest(Path(__file__)),'vocab_size':tok.get_vocab_size(),'tokenizer_sha256':digest(output/'tokenizer.json'),
            'tokenizer_training_split':'train','rights_status':'unverified','serialization':'BOS role content; target-only loss including EOS',
            'prompt':read_json(Path(root)/cfg['corpus_dir']/'selected_prompt.json')['prompt']}
        write_json(output/'effective_config.json',cfg); write_json(output/'manifest.json',manifest); seal(output)
        return manifest
    except Exception as error:
        write_json(output/'FAILED.json',{'error_type':type(error).__name__,'error':str(error)})
        raise
