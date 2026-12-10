"""Read-only CPU diagnosis of the sealed SFT corpus and existing epoch dev outputs."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from collections import Counter,defaultdict
from pathlib import Path
from .audit import _audit_text, _normalized_exact_key
from .baseline import sha256, prepare as prepare_dev
from .qlora import verify_artifact

COMMENTARY=re.compile(r"Ý nghĩa câu chuyện:|setup and payoff|Tác giả đã",re.I)
CJK=re.compile(r"[\u3400-\u9fff]")


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def rows(path): return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s]
def write(path,value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def surfaces(characters,text):
    # Chỉ kiểm tra bề mặt, không tự suy luận alias/vai hoặc tự sửa tên.
    return [name for name in characters if not re.search(r"(?<!\w)"+re.escape(name.casefold())+r"(?!\w)",text.casefold())]


def text_flags(text):
    flags,details=_audit_text(text,80,600)
    if CJK.search(text):flags.append("cjk_characters")
    if COMMENTARY.search(text):flags.append("explicit_commentary_candidate")
    return flags,details


def snapshot(corpus):
    corpus=Path(corpus)
    names=("manifest.json","train.jsonl","validation.jsonl","selected_prompt.json","effective_config.json","token_label_audit.json")
    verify_artifact(corpus,names)
    manifest=read(corpus/"manifest.json");selected=read(corpus/"selected_prompt.json")
    if manifest.get("status")!="ready":raise ValueError("Need ready corpus")
    prompt=selected["prompt"]
    checks={};all_rows=[];identities={};groups={};text_hashes={}
    for split in ("train","validation"):
        data=rows(corpus/(split+".jsonl"))
        if len(data)!=manifest["eligible_counts"][split]:raise ValueError("Corpus count mismatch")
        ids=set();group_ids=set();hashes=set();lengths=[];flag_counts=Counter()
        for index,row in enumerate(data):
            meta=row["metadata"];messages=row["messages"]
            if [m["role"] for m in messages] != ["system","user","assistant"]:raise ValueError("Unexpected conversation roles")
            text=messages[-1]["content"]
            digest=hashlib.sha256(text.encode()).hexdigest()
            if digest!=meta["target_sha256"]:raise ValueError("Target text hash mismatch")
            sid=meta["source_id"]
            if sid in ids:raise ValueError("Duplicate source ID inside split")
            ids.add(sid);group_ids.add(meta["m3_group_id"])
            hashes.add(hashlib.sha256(_normalized_exact_key(text).encode()).hexdigest())
            expected=prompt["user_template"].format(topic=meta["topic"],characters="; ".join(meta["characters"]),lesson=meta["lesson"],length_units=len(text.split()))
            if messages[0]["content"]!=prompt["system"] or messages[1]["content"]!=expected:raise ValueError("Prompt/metadata serialization mismatch")
            flags,details=text_flags(text)
            missing=surfaces(meta["characters"],text)
            if missing:flags.append("character_surface_missing_candidate")
            flag_counts.update(flags);lengths.append(len(text.split()))
            all_rows.append({"split":split,"index":index,"source_id":sid,"source_row_id":meta["source_row_id"],
                             "flags":sorted(set(flags)),"missing_character_surfaces":missing,
                             "length_units":len(text.split()),"target_sha256":digest,
                             "topic":meta["topic"],"characters":meta["characters"],"lesson":meta["lesson"],
                             "text":text,"review_status":"pending","details":details})
        identities[split]=ids;groups[split]=group_ids;text_hashes[split]=hashes
        checks[split]={"n":len(data),"length_units":{"min":min(lengths),"median":statistics.median(lengths),"max":max(lengths)},
                       "flag_counts":dict(flag_counts),"rows_with_flags":sum(bool(r["flags"]) for r in all_rows if r["split"]==split)}
    for kind,sets in (("source_ids",identities),("groups",groups),("normalized_exact_text",text_hashes)):
        if sets["train"] & sets["validation"]:raise ValueError("Train/validation overlap: "+kind)
    # Chỉ có 3 mẫu audit token đã lưu, không gọi đó là kiểm tra mọi token của toàn corpus.
    saved=read(corpus/"token_label_audit.json")
    for sample in saved:
        start,end=sample["target_start"],sample["target_end"]
        if not 0<start<end<len(sample["tokens"]):raise ValueError("Invalid audit target boundaries")
        for i,token in enumerate(sample["tokens"]):
            expected=token["token_id"] if start<=i<=end else -100
            if token["position"]!=i or token["label"]!=expected:raise ValueError("Saved token-label audit mismatch")
    return {"splits":checks,"split_overlap_checks":"passed_ids_groups_normalized_exact_text",
            "saved_token_label_samples_checked":len(saved),"near_duplicate_claim":"not_assessed"},all_rows


def compare_sources(config,root,pilot):
    _,dev,_,_=prepare_dev(root/config["baseline_config"],root)
    expected={r["case_id"]:r["messages"][-1] for r in dev}
    pilot_manifest=read(pilot/"manifest.json")
    history=pilot_manifest["validation_history"]
    result={};loaded={};common=None
    for epoch,path in config["epoch_sources"].items():
        if path is None:
            result[epoch]={"status":"pending_generation","quality_review_status":"pending"};continue
        directory=root/path
        verify_artifact(directory,("manifest.json","outputs.jsonl","environment.json","selected_prompt.json"))
        manifest=read(directory/"manifest.json");env=read(directory/"environment.json")
        data=rows(directory/"outputs.jsonl")
        if (manifest.get("stage")!="M5_dev" or manifest.get("split")!="dev" or manifest.get("branch")!="SFT"
                or manifest.get("status") not in ("completed","completed_with_errors")
                or len(data)!=20 or len({r["case_id"] for r in data})!=20 or {r["case_id"] for r in data}!=set(expected)):
            raise ValueError("Need same 20 completed SFT dev cases")
        if manifest["pilot_complete_sha256"]!=sha256(pilot/"COMPLETE.json"):raise ValueError("Different pilot")
        if manifest.get("checkpoint"):
            evidence=manifest["checkpoint"]
            if float(evidence["epoch"])!=float(epoch):raise ValueError("Checkpoint epoch mismatch")
            verify_artifact(pilot,tuple(evidence["files"]))
            for name,digest in evidence["files"].items():
                if sha256(pilot/name)!=digest:raise ValueError("Checkpoint evidence mismatch")
        else:
            best=Path(read(pilot/"manifest.json")["best_checkpoint"]).name
            state=read(pilot/"checkpoints"/best/"trainer_state.json")
            if float(state["epoch"])!=float(epoch):raise ValueError("Selected adapter epoch mismatch")
        selected=read(directory/"selected_prompt.json")
        if (manifest["selected_prompt_sha256"]!=sha256(directory/"selected_prompt.json")
                or selected!=read(pilot/"selected_prompt.json")
                or manifest["model_config"]!=selected["model_config"]
                or manifest["contract"]!=pilot_manifest["contract"]):
            raise ValueError("Source prompt/training identity differs from pilot")
        contract={k:manifest[k] for k in ("model_config","selected_prompt_sha256","contract","pilot_complete_sha256")}
        contract["environment"]={k:env[k] for k in ("versions","resolved_revision","inference_max_length")}
        messages={r["case_id"]:r["messages"] for r in data};contract["messages"]=messages
        if common is not None and contract!=common:raise ValueError("Epoch output contracts are not matched")
        common=contract
        for row in data:
            if row["messages"][-1]!=expected[row["case_id"]] or row.get("seed")!=manifest["model_config"]["seed"] or row.get("status") not in ("success","error"):
                raise ValueError("Request/seed/status mismatch")
        successful=[r for r in data if r["status"]=="success"]
        counts=Counter(flag for r in successful for flag in text_flags(r["raw_output"])[0])
        lengths=[len(r["raw_output"].split()) for r in successful]
        result[epoch]={"status":"available","n":20,"failed":20-len(successful),"flag_counts":dict(counts),
                       "median_length_units":statistics.median(lengths) if lengths else None,
                       "truncated":sum(r.get("truncated") is True for r in data),
                       "complete_sha256":sha256(directory/"COMPLETE.json"),"quality_review_status":"pending"}
        loaded[epoch]={r["case_id"]:r for r in data}
    return {"validation_history":history,"epochs":result,"quality_conclusion":"pending_blind_review; loss and flags are not quality scores"},loaded


def diagnose(config_path,root,output_dir):
    root=Path(root).resolve();cfg=read(config_path)
    corpus=root/cfg["corpus_dir"];pilot=root/cfg["pilot_run"]
    verify_artifact(pilot,("manifest.json","effective_config.json","selected_prompt.json"))
    if read(pilot/"manifest.json")["contract"]["corpus_complete_sha256"]!=sha256(corpus/"COMPLETE.json"):
        raise ValueError("Corpus differs from actual pilot snapshot")
    summary,data=snapshot(corpus)
    comparison,outputs=compare_sources(cfg,root,pilot)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    summary.update(stage="SFT_diagnosis",config_sha256=sha256(config_path),code_sha256=sha256(Path(__file__)),
                   corpus_complete_sha256=sha256(corpus/"COMPLETE.json"),pilot_complete_sha256=sha256(pilot/"COMPLETE.json"),
                   human_review_status="pending",seed=cfg["seed"],training_executed=False)
    write(out/"summary.json",summary);write(out/"checkpoint_comparison.json",comparison)
    fields=["split","index","source_id","source_row_id","flags","missing_character_surfaces","length_units","topic","characters","lesson","target_sha256","review_status","reviewer","reviewed_at","decision","reason"]
    with (out/"corpus_review.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",quoting=csv.QUOTE_ALL);writer.writeheader()
        for row in data:
            writer.writerow({**row,"flags":"|".join(row["flags"]),"missing_character_surfaces":"|".join(row["missing_character_surfaces"]),"characters":"; ".join(row["characters"])})
    # Rà nhóm rủi ro trước và thêm mẫu ngẫu nhiên có seed, không tuyên bố đại diện chất lượng toàn bộ corpus.
    flagged=[r for r in data if r["flags"]];other=[r for r in data if not r["flags"]]
    rng=random.Random(cfg["seed"]);rng.shuffle(flagged);rng.shuffle(other)
    sample=flagged[:cfg["flagged_sample_size"]]+other[:cfg["random_sample_size"]]
    write(out/"sample_ids.json",[{k:r[k] for k in ("split","source_id","source_row_id")} for r in sample])
    story=["# Mẫu audit: cờ không phải kết luận; mọi quyết định pending\n"]
    for row in sample:
        story.extend([f"\n## {row['split']} row {row['source_row_id']}\n",json.dumps({k:row[k] for k in ("topic","characters","lesson","flags","missing_character_surfaces")},ensure_ascii=False),"\n\n",row["text"],"\n"])
    (out/"sample_stories.md").write_text("".join(story),encoding="utf-8")
    # Gói so sánh ẩn danh checkpoint sẵn có; không điền điểm AI hoặc chọn checkpoint.
    shuffled=[(epoch,row) for epoch,rs in outputs.items() for row in rs.values()]
    rng.shuffle(shuffled);mapping={};review=[];stories=["# Checkpoint dev: output thô cho người lớn chấm; không mở mapping\n"]
    from .prompt_review import SCORE_FIELDS,RUBRIC
    for i,(epoch,row) in enumerate(shuffled,1):
        blind=f"C{i:03d}";digest=hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        locked=dict(blind_id=blind,case_id=row["case_id"],output_sha256=digest,generation_status=row["status"])
        mapping[blind]={**locked,"epoch":epoch};review.append({**locked,"review_status":"pending"})
        stories.extend([f"\n## {blind} — {row['case_id']}\n",row["messages"][-1]["content"],"\n",row.get("raw_output","Generation error"),"\n"])
    (out/"checkpoint_review").mkdir()
    with (out/"checkpoint_review/scores.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=SCORE_FIELDS,quoting=csv.QUOTE_ALL);writer.writeheader();writer.writerows(review)
    (out/"checkpoint_review/stories.md").write_text("".join(stories),encoding="utf-8")
    rubric=RUBRIC.split("Thứ tự chọn:")[0]+"\nPhiếu chẩn đoán checkpoint; chưa chọn checkpoint hoặc thay adapter demo.\n"
    (out/"checkpoint_review/RUBRIC.md").write_text(rubric,encoding="utf-8")
    write(out/"checkpoint_mapping_private.json",mapping)
    report=["# SFT diagnosis — chỉ đọc snapshot và dev\n\n",json.dumps(summary,ensure_ascii=False,indent=2),"\n\n# Checkpoint evidence\n\n",json.dumps(comparison,ensure_ascii=False,indent=2),
            "\n\nGiới hạn: kiểm tra tên chỉ theo bề mặt, alias/mô tả vai có thể làm cờ sai. Cờ không phải lỗi đã xác nhận. Không kiểm tra near duplicate, không chứng nhận an toàn/sư phạm. Audit token chỉ áp dụng mẫu đã lưu, không chứng minh toàn corpus. Epoch thiếu output vẫn pending; chưa kết luận overfit hay chọn checkpoint.\n"]
    (out/"REPORT.md").write_text("".join(report),encoding="utf-8")
    write(out/"COMPLETE.json",{p.relative_to(out).as_posix():sha256(p) for p in out.rglob("*") if p.is_file()})
    return summary


def generate_missing(config_path,root,output_dir,install=False):
    """Explicit GPU mode: infer missing epochs only; never train or replace the selected adapter."""
    from .evaluate_run import ensure_environment,stream
    import os,sys
    root=Path(root).resolve();cfg=read(config_path)
    out=Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.update(PYTHONPATH=str(root/"src"),PYTHONUNBUFFERED="1")
    demo=read(root/"configs/demo_m8.json")
    if (root/demo["sft_run"]).resolve()!=(root/cfg["pilot_run"]).resolve():
        raise ValueError("Diagnostic pilot differs from environment evidence demo")
    ensure_environment(root,demo,install,stream,env)
    pilot=root/cfg["pilot_run"]
    for epoch,path in list(cfg["epoch_sources"].items()):
        if path is not None:continue
        matches=[]
        for checkpoint in (pilot/"checkpoints").glob("checkpoint-*"):
            state=read(checkpoint/"trainer_state.json")
            if float(state["epoch"])==float(epoch):matches.append(state["global_step"])
        if len(matches)!=1:raise ValueError("Need exactly one saved checkpoint for epoch "+epoch)
        destination=out/("dev_epoch_"+epoch)
        stream([sys.executable,"-u","-m","story_v2.qlora_dev","generate","--root",root,
                "--pilot-run",pilot,"--pilot-check",root/demo["sft_reload"],"--branch","SFT",
                "--checkpoint-step",str(matches[0]),"--output-dir",destination],root,env)
        cfg["epoch_sources"][epoch]=str(destination)
    effective=out/"effective_config.json";write(effective,cfg)
    return diagnose(effective,root,out/"audit")


def main():
    import signal
    def stop(signum,frame):raise KeyboardInterrupt("Diagnostic process stopped")
    signal.signal(signal.SIGTERM,stop)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True);p.add_argument("--root",default=".");p.add_argument("--output-dir",required=True)
    p.add_argument("--generate-missing-dev",action="store_true")
    p.add_argument("--install-missing",action="store_true")
    args=p.parse_args()
    result=generate_missing(args.config,args.root,args.output_dir,args.install_missing) if args.generate_missing_dev else diagnose(args.config,args.root,args.output_dir)
    print(json.dumps(result,ensure_ascii=True))


if __name__=="__main__":main()
