"""Diagnostic adaptation on two TRAIN examples; never a release checkpoint."""
import argparse
import json
import math
import random
from pathlib import Path

from .phobert_story_v2 import collate, reload_model
from .phobert_v2_diagnose import GenerationProbe
from .tiny_data import digest, read_json, read_rows, seal, write_json


def run(pilot, output, steps=100, learning_rate=3e-5, seed=42):
    import torch
    if not 1 <= steps <= 300 or not 0 < learning_rate <= 1e-3:
        raise ValueError('Invalid diagnostic steps or learning rate')
    model, tokenizer, cfg, policy = reload_model(pilot)
    manifest = read_json(pilot / 'manifest.json')
    rows = read_rows(Path(manifest['prepared']) / 'train.jsonl')[:2]
    if len(rows) != 2:
        raise ValueError('Two training examples required')
    # Audit the actual serialized labels before spending GPU time.
    for row in rows:
        labels = row['labels']
        if (not labels or labels[-1] != tokenizer.eos_token_id
                or any(t in (tokenizer.bos_token_id, tokenizer.pad_token_id,
                             tokenizer.eos_token_id) for t in labels[:-1])):
            raise ValueError('Target BOS/PAD/EOS contract failed')
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0)
    scaler = torch.amp.GradScaler('cuda')
    history, evaluations, private = [], [], ['# TRAIN-only diagnostic, adult review pending']

    def evaluate(stage):
        model.eval()
        with torch.inference_mode():
            for index, row in enumerate(rows):
                batch = collate([row], tokenizer.pad_token_id, 'cuda')
                logits = model(**batch).logits
                predicted = logits.argmax(-1)
                accuracy = float((predicted == batch['labels']).float().mean())
                eos_correct = bool(predicted[0, -1] == tokenizer.eos_token_id)
                probe = GenerationProbe(model, tokenizer, 'original')
                probe.generate(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                               **cfg['generation'])
                record = {'stage': stage, 'example': index + 1,
                          'teacher_forced_token_accuracy': accuracy,
                          'teacher_forced_eos_correct': eos_correct, **probe.stats}
                evaluations.append(record)
                print(json.dumps(record), flush=True)
                private.extend(['', f'## {stage} / train example {index + 1}',
                                'Target:', tokenizer.decode(row['labels'], skip_special_tokens=True),
                                'Generated (not approved):', probe.raw_text])

    evaluate('before')
    model.config.decoder.use_cache = False
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch = collate([rows[(step - 1) % len(rows)]], tokenizer.pad_token_id, 'cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if grad_norm == 0:
            write_json(output / 'history.json', history)
            raise ValueError(f'Zero gradient at step {step}')
        old_scale = scaler.get_scale()
        # FP16 overflow is handled by GradScaler: skip this update and lower scale.
        # Do not abort before scaler.step/update gets a chance to handle it.
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < old_scale
        record = {'step': step, 'loss': float(loss.detach()),
                  'gradient_norm': grad_norm if math.isfinite(grad_norm) else None,
                  'gradient_finite': math.isfinite(grad_norm),
                  'scale_before': old_scale, 'scale_after': scaler.get_scale(),
                  'optimizer_step_skipped': skipped}
        history.append(record)
        if step == 1 or step % 10 == 0 or skipped:
            print(json.dumps(record), flush=True)
        # Persist progress so an interrupted Colab run still has diagnostic evidence.
        if step % 10 == 0:
            write_json(output / 'history.json', history)
        if len(history) >= 10 and all(r['optimizer_step_skipped'] for r in history[-10:]):
            write_json(output / 'history.json', history)
            raise ValueError('Ten consecutive FP16 overflow skips; inspect history.json')
    model.config.decoder.use_cache = True
    evaluate('after')
    write_json(output / 'report.json', {
        'purpose': 'TRAIN-only memorization diagnostic, not validation or quality evaluation',
        'pilot': str(pilot), 'pilot_hash': digest(pilot / 'COMPLETE.json'),
        'code_hash': digest(__file__), 'steps': steps, 'learning_rate': learning_rate,
        'seed': seed, 'training_examples': 2, 'final_used': False,
        'checkpoint_saved': False, 'quality_review': 'pending',
        'label_contract': 'passed', 'history': history, 'evaluations': evaluations})
    (output / 'PRIVATE_ADULT_REVIEW.md').write_text('\n'.join(private), encoding='utf-8')
    seal(output)
    print('Report: ' + str(output / 'report.json'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=3e-5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run(args.run, args.output, args.steps, args.learning_rate, args.seed)


if __name__ == '__main__':
    main()
