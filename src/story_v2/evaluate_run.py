"""One invocation for M7 dev: pinned environment, fresh run, generation and review bundle."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path


def log(message, **kwargs):
    # Windows console cũ có thể không hỗ trợ tiếng Việt; không để lỗi log dừng pipeline.
    encoding=getattr(sys.stdout,"encoding",None) or "utf-8"
    safe=str(message).encode(encoding,errors="backslashreplace").decode(encoding)
    print(safe, **kwargs)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stream(command, root, env):
    """Unbuffered child output, also compatible with Colab; never imports GPU in parent."""
    log("Đang chạy: " + " ".join(map(str,command)), flush=True)
    process = subprocess.Popen(list(map(str,command)), cwd=root, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
    try:
        for line in process.stdout:
            log(line,end="",flush=True)
        if process.wait() != 0:
            raise RuntimeError("Bước thất bại (exit %s): %s" % (process.returncode, " ".join(map(str,command))))
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        process.stdout.close()


def versions(names):
    result={}
    for name in names:
        try: result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name]=None
    return result


def ensure_environment(root, demo, install, execute, env, inspect=versions):
    from .qlora import verify_artifact
    # Kiểm tra bằng chứng môi trường trước khi tạo output model, không tự sửa torch.
    check_dir=root/demo["sft_reload"]
    verify_artifact(check_dir,("check.json",))
    check=read(check_dir/"check.json")
    if check.get("status")!="passed": raise ValueError("M5 reload chưa passed")
    expected=check["versions"]
    if "torch" not in expected: raise ValueError("Thiếu phiên bản torch trong reload evidence")
    current=inspect(expected)
    if current.get("torch")!=expected["torch"]:
        raise ValueError("torch không khớp môi trường đã reload; không tự thay torch: actual=%s expected=%s" % (current.get("torch"),expected["torch"]))
    tiny=root/demo["tiny_run"]
    verify_artifact(tiny,("manifest.json",))
    tiny_versions=read(tiny/"manifest.json")["contract"]["versions"]
    if tiny_versions["torch"]!=expected["torch"] or tiny_versions["python"]!=platform.python_version():
        raise ValueError("Python/torch của Tiny không khớp runtime này; dừng trước sinh dev")
    if "tokenizers" in expected and expected["tokenizers"]!=tiny_versions["tokenizers"]:
        raise ValueError("M5/M6 yêu cầu tokenizers khác nhau")
    expected={**expected,"tokenizers":tiny_versions["tokenizers"]}
    current=inspect(expected)
    missing={k:v for k,v in expected.items() if current.get(k)!=v}
    if missing:
        log("Cần khôi phục thư viện đã ghim: " + json.dumps(missing),flush=True)
        if not install: raise ValueError("Môi trường chưa đủ; cho phép --install-missing hoặc chuẩn bị stack đã ghi")
        # Cài đồng thời toàn bộ bộ phiên bản, bao gồm torch đã khớp để resolver không nâng nó.
        execute([sys.executable,"-u","-m","pip","install",*[f"{k}=={v}" for k,v in expected.items()]],root,env)
        if inspect(expected)!=expected:
            raise ValueError("Sau cài đặt vẫn lệch phiên bản; xem log pip, không tiếp tục sinh dev")
    log("Phiên bản M5/M6 đã khớp. Kiểm tra GPU...",flush=True)
    execute([sys.executable,"-u","-c", "import torch; assert torch.cuda.is_available(), 'Cần Colab GPU'; print('GPU:', torch.cuda.get_device_name(0), flush=True)"],root,env)
    # Mọi lần nạp model sau cài đều trong process mới nên không dùng module cũ trong kernel.


def run(root, config="configs/evaluate_m7_dev.json", install=False, execute=stream, check_environment=ensure_environment):
    root=Path(root).resolve()
    cfg=read(root/config)
    if cfg.get("split")!="dev": raise ValueError("Chỉ chạy dev; final vẫn khóa")
    demo=read(root/cfg["demo_config"])
    env=os.environ.copy()
    env.update(PYTHONPATH=str(root/"src"),PYTHONUNBUFFERED="1",GRADIO_ANALYTICS_ENABLED="False")
    # Mỗi lần gọi có thư mục mới, kể cả gọi lại sau lỗi; không xóa/ghi đè run trước.
    session=root/"runs"/("m7_dev_"+uuid.uuid4().hex)
    session.mkdir(parents=True,exist_ok=False)
    log("SESSION mới: "+str(session),flush=True)
    log("Không train; không đọc final. Dừng demo M8 trước để giải phóng GPU.",flush=True)
    started=time.perf_counter()
    status={"stage":"M7_dev_pipeline","status":"running","session":str(session)}
    def save():
        (session/"pipeline_status.json").write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding="utf-8")
    def module(name,*args): execute([sys.executable,"-u","-m",name,*map(str,args)],root,env)
    save()
    try:
        status["step"]="environment";save()
        log("[1/6] Kiểm tra môi trường và artifact",flush=True)
        check_environment(root,demo,install,execute,env)
        cfg["sources"]={}
        for number,branch in ((2,"Base"),(3,"SFT")):
            log(f"[{number}/6] Sinh 20 đề dev: {branch}",flush=True)
            status["step"]=branch;save()
            destination=session/("dev_"+branch.lower())
            module("story_v2.qlora_dev","generate","--root",root,"--pilot-run",root/demo["sft_run"],
                   "--pilot-check",root/demo["sft_reload"],"--branch",branch,"--output-dir",destination)
            cfg["sources"][branch]=str(destination)
        log("[4/6] Reload Tiny và sinh 20 đề dev",flush=True)
        status["step"]="Tiny";save()
        reload_dir=session/"tiny_reload"
        module("story_v2.tiny","reload-check","--run-dir",root/demo["tiny_run"],"--output-dir",reload_dir)
        golden=read(root/cfg["baseline_config"])["golden_dir"]
        destination=session/"dev_tiny"
        module("story_v2.tiny","dev","--run-dir",root/demo["tiny_run"],"--golden-dir",root/golden,
               "--output-dir",destination,"--reload-dir",reload_dir,"--root",root)
        cfg["sources"]["Tiny"]=str(destination)
        effective=session/"evaluation_config.json"
        effective.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding="utf-8")
        log("[5/6] Xuất 60 phiếu chấm ẩn danh pending",flush=True)
        status["step"]="bundle";save()
        bundle=session/"bundle"
        module("story_v2.evaluate","--prepare",effective,"--root",root,"--split","dev","--output-dir",bundle)
        log("[6/6] Báo cáo kỹ thuật; chưa có điểm người thật",flush=True)
        status["step"]="report";save()
        report=session/"pending_report"
        module("story_v2.evaluate","--manifest",bundle/"manifest.json","--split","dev","--output-dir",report)
        status.update(status="completed_pending_human_review",bundle=str(bundle),report=str(report))
        log("HOÀN TẤT. Phiếu: "+str(bundle/"review/scores.csv"),flush=True)
        log("Truyện: "+str(bundle/"review/stories.md"),flush=True)
        log("Báo cáo: "+str(report/"report.md"),flush=True)
        return session
    except BaseException as error:
        status.update(status="interrupted" if isinstance(error,KeyboardInterrupt) else "failed",error_type=type(error).__name__)
        log("Đã dừng ở bước: "+status.get("step", "unknown")+". Giữ nguyên run lỗi: "+str(session),flush=True)
        raise
    finally:
        status["elapsed_seconds"]=time.perf_counter()-started
        save()


def main():
    import signal
    # Notebook terminate phải đi qua finally để dừng cả process GPU đang chạy.
    def stop(signum, frame):
        raise KeyboardInterrupt("Pipeline được yêu cầu dừng")
    signal.signal(signal.SIGTERM, stop)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default=".")
    p.add_argument("--config",default="configs/evaluate_m7_dev.json")
    p.add_argument("--install-missing",action="store_true",help="Restore pinned M5/M6 dependencies, never change mismatched torch")
    args=p.parse_args()
    run(args.root,args.config,args.install_missing)


if __name__=="__main__": main()
