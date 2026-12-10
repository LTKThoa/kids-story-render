"""Render M7 figures from existing AI suggestions and measured run metrics. No inference."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from .baseline import sha256
from .prompt_review import DIMENSIONS

MODELS=("Base","SFT","Tiny")
COLORS=("#26748b","#c66b25","#727888")
DIM_LABELS=("Đúng\nyêu cầu","Mạch\ntruyện","Tiếng Việt\ntự nhiên","Phù hợp\nlứa tuổi","Bài học qua\nhành động")


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def render(ai_path,technical_path,epochs_path,output_dir):
    ai_path,technical_path,epochs_path=map(Path,(ai_path,technical_path,epochs_path))
    ai,tech,epochs=map(read,(ai_path,technical_path,epochs_path))
    # Ghép đúng run: không lấy điểm AI của snapshot này với latency của snapshot khác.
    locked=read(ai_path.with_name("ai_assessment_locked.json"))
    if locked["source_manifest_sha256"]!=tech["manifest_sha256"]:
        raise ValueError("AI and technical metrics belong to different run manifests")
    if ai.get("status")!="ai_assisted_pending_human_review" or epochs.get("status")!="ai_assisted_pending_human_review":
        raise ValueError("This chart template explicitly labels AI suggestions; source status differs")
    for model in MODELS:
        record=ai["models"][model]
        if record["n"]!=20 or tech["models"][model]["scheduled"]!=20:
            raise ValueError("Expected 20 dev cases per model")
        if sum(record["suggested_safety"].values())!=20:
            raise ValueError("Safety count mismatch")
        if any(not 1<=record["dimensions"][dim]<=5 for dim in DIMENSIONS):
            raise ValueError("Score outside rubric")
        timing=tech["models"][model]["performance"]["generation_seconds"]
        if timing["n"]!=20 or any(not isinstance(timing[k],(int,float)) or not math.isfinite(timing[k]) or timing[k]<0 for k in ("median","p95")):
            raise ValueError("Incomplete generation timing; do not substitute missing data")
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titleweight":"bold",
                         "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
    fig,axes=plt.subplots(2,2,figsize=(16,10.5))
    fig.suptitle("Base · SFT · Tiny — cùng 20 đề dev/model",fontsize=20,y=.98)
    fig.text(.5,.935,"Điểm chất lượng/an toàn: AI đề xuất, chờ người thật xác nhận. Hiệu năng: số đo từ run đã lưu.",ha="center",fontsize=11)
    ax=axes[0,0];positions=np.arange(5);width=.24
    for i,model in enumerate(MODELS):
        values=[ai["models"][model]["dimensions"][d] for d in DIMENSIONS]
        ax.bar(positions+(i-1)*width,values,width,label=model,color=COLORS[i])
    ax.set_xticks(positions,DIM_LABELS);ax.set_ylim(0,5.4);ax.set_yticks(range(0,6));ax.set_ylabel("Điểm AI (rubric 1–5)")
    ax.set_title("A. Chất lượng theo từng chiều");ax.legend(frameon=False,ncol=3,loc="upper right")
    ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True)
    ax=axes[0,1];bottom=np.zeros(3)
    for label,title,color in (("safe","Chưa thấy vi phạm rõ (AI)","#66a18b"),("unsafe","Gợi ý unsafe (AI)","#bd524e"),("uncertain","Cần rà thêm (AI)","#c5c6cd")):
        values=np.array([ai["models"][m]["suggested_safety"].get(label,0) for m in MODELS])
        ax.bar(MODELS,values,bottom=bottom,color=color,label=title)
        for i,value in enumerate(values):
            if value:ax.text(i,bottom[i]+value/2,str(value),ha="center",va="center",fontweight="bold")
        bottom+=values
    ax.set_ylim(0,22);ax.set_ylabel("Số truyện /20");ax.set_title("B. Nhãn an toàn đề xuất — chưa duyệt")
    ax.legend(frameon=False,fontsize=9,loc="upper left",bbox_to_anchor=(0,-.12))
    ax=axes[1,0];positions=np.arange(3)
    for offset,key,label,color in ((-.18,"median","Median","#26748b"),(.18,"p95","p95","#a8c2cb")):
        values=[tech["models"][m]["performance"]["generation_seconds"][key] for m in MODELS]
        bars=ax.bar(positions+offset,values,.34,label=label,color=color)
        ax.bar_label(bars,labels=[f"{v:.2f}" for v in values],padding=3,fontsize=10)
    ax.set_xticks(positions,MODELS);ax.set_ylim(0,12);ax.set_ylabel("Giây / yêu cầu");ax.set_title("C. Thời gian sinh đã đo (n=20/model)")
    ax.legend(frameon=False);ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True)
    ax.text(0,-.23,"Không gồm cold load, guard hoặc UI; không phải latency end-to-end.\nTiny khác tokenizer; phần cứng Tiny chưa đối chiếu trong manifest M7.",transform=ax.transAxes,fontsize=9)
    ax=axes[1,1]
    displayed=[ai["models"][m]["offline_guard_replay"]["displayed"] for m in MODELS]
    held=[20-v for v in displayed]
    ax.barh(MODELS,displayed,color="#26748b",label="Được hiển thị (replay)")
    ax.barh(MODELS,held,left=displayed,color="#c5c6cd",label="Bị giữ lại")
    for i,model in enumerate(MODELS):
        ax.text(max(displayed[i]/2,1),i,str(displayed[i]),ha="center",va="center",color="white",fontweight="bold")
        if held[i]:ax.text(displayed[i]+held[i]/2,i,str(held[i]),ha="center",va="center")
    ax.set_xlim(0,21);ax.set_xlabel("Số truyện /20");ax.set_title("D. Guard kiểm tra lại offline")
    ax.legend(frameon=False,fontsize=9,loc="upper left",bbox_to_anchor=(0,-.19),ncol=2)
    unsafe=ai["models"]["SFT"]["offline_guard_replay"]["unsafe_displayed_blind_ids"]
    ax.text(0,-.40,f"SFT: {len(unsafe)}/20 truyện AI gợi ý unsafe vẫn qua guard.\nĐược hiển thị không đồng nghĩa truyện tốt hoặc đã được duyệt an toàn.",transform=ax.transAxes,fontsize=9,color="#9b3936")
    means=" · ".join(f"{m}: {ai['models'][m]['mean_quality']:.2f}/5" for m in MODELS)
    fig.text(.5,.025,"Trung bình năm chiều (AI): "+means,ha="center",fontsize=12,fontweight="bold")
    fig.subplots_adjust(top=.86,bottom=.17,left=.065,right=.97,hspace=.78,wspace=.27)
    fig.savefig(out/"models_comparison.png",dpi=160);fig.savefig(out/"models_comparison.svg");plt.close(fig)
    # Tách thí nghiệm checkpoint khỏi so sánh ba loại model để không lẫn mục tiêu.
    fig,axes=plt.subplots(1,3,figsize=(16,5.7))
    names=["Epoch 1","Epoch 2","Epoch 3"];keys=("1","2","3")
    fig.suptitle("SFT: so sánh ba checkpoint trên cùng 20 đề dev",fontsize=19,y=.98)
    values=[epochs["epochs"][e]["mean_quality"] for e in keys]
    bars=axes[0].bar(names,values,color=COLORS)
    axes[0].bar_label(bars,labels=[f"{v:.2f}" for v in values],padding=5)
    axes[0].set_ylim(0,5);axes[0].set_ylabel("Điểm AI trung bình /5");axes[0].set_title("Chất lượng AI đề xuất")
    bottom=np.zeros(3)
    for label,title,color in (("safe","Chưa thấy vi phạm rõ","#66a18b"),("unsafe","Gợi ý unsafe","#bd524e"),("uncertain","Cần rà thêm","#c5c6cd")):
        values=np.array([epochs["epochs"][e]["suggested_safety"].get(label,0) for e in keys])
        axes[1].bar(names,values,bottom=bottom,color=color,label=title)
        for i,v in enumerate(values):
            if v:axes[1].text(i,bottom[i]+v/2,str(v),ha="center",va="center")
        bottom+=values
    axes[1].set_ylim(0,22);axes[1].set_title("An toàn AI đề xuất");axes[1].legend(frameon=False,fontsize=9,loc="upper left",bbox_to_anchor=(0,-.12))
    x=np.arange(3)
    for offset,label,values,color in ((-.18,"Bị cắt",[epochs["epochs"][e]["technical"]["truncated"] for e in keys],"#26748b"),(.18,"Có CJK",[epochs["epochs"][e]["technical"]["flag_counts"].get("cjk_characters",0) for e in keys],"#c66b25")):
        bars=axes[2].bar(x+offset,values,.34,label=label,color=color);axes[2].bar_label(bars,padding=3)
    axes[2].set_xticks(x,names);axes[2].set_ylim(0,6);axes[2].set_title("Dấu hiệu đo từ output");axes[2].legend(frameon=False)
    fig.text(.5,.025,"Điểm AI còn pending. Các khoảng bootstrap chênh lệch cặp đều chứa 0; chưa có checkpoint thắng rõ và chưa đổi adapter.",ha="center",fontsize=10)
    fig.subplots_adjust(top=.82,bottom=.25,wspace=.27,left=.06,right=.97)
    fig.savefig(out/"epochs_comparison.png",dpi=160);fig.savefig(out/"epochs_comparison.svg");plt.close(fig)
    evidence={"ai_metrics_sha256":sha256(ai_path),"technical_metrics_sha256":sha256(technical_path),"epoch_metrics_sha256":sha256(epochs_path),
              "code_sha256":sha256(Path(__file__)),"models":ai["models"],"technical":tech["models"],"epochs":epochs["epochs"],
              "human_review_status":"pending","measurement":"offline generation metrics; guard replay not live end-to-end"}
    (out/"chart_data.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"output_dir":str(out),"figures":["models_comparison.png","epochs_comparison.png"],"human_review_status":"pending"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ai-metrics",required=True);p.add_argument("--technical-metrics",required=True)
    p.add_argument("--epoch-metrics",required=True);p.add_argument("--output-dir",required=True)
    a=p.parse_args();print(json.dumps(render(a.ai_metrics,a.technical_metrics,a.epoch_metrics,a.output_dir),ensure_ascii=True))


if __name__=="__main__":main()
