"""Lazy real-model backend. Imported only inside the isolated model process."""
import gc
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class ModelBackend:
    def __init__(self, root, cfg):
        self.root, self.cfg = Path(root), cfg
        self.branch = self.backend = self.selected = self.tiny = None

    def unload(self):
        # Worker chỉ giữ một nhánh. Bỏ tham chiếu trước khi giải phóng CUDA cache.
        self.backend = self.tiny = self.selected = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.branch = None

    def load(self, branch):
        if self.branch == branch:
            return
        if self.branch is not None:
            self.unload()
        if branch == "Tiny":
            from .tiny import load_model
            from .tiny_data import verify
            run = self.root / self.cfg["tiny_run"]
            verify(run, ["prepared_manifest.json"])
            self.tiny = load_model(run)
            self.selected = {"prompt": read(run / "prepared_manifest.json")["prompt"]}
        else:
            from .qlora import verify_artifact, load_base, adapter_fingerprint
            from .baseline import GPUBackend
            run = self.root / self.cfg["sft_run"]
            verify_artifact(run, ("manifest.json", "effective_config.json", "selected_prompt.json",
                                  "adapter/adapter_config.json", "adapter/adapter_model.safetensors"))
            check_dir = self.root / self.cfg["sft_reload"]
            verify_artifact(check_dir, ("check.json",))
            state, check = read(run / "manifest.json"), read(check_dir / "check.json")
            if (state.get("mode") != "pilot" or check.get("status") != "passed"
                    or check.get("contract") != state.get("contract")
                    or check.get("adapter_fingerprint") != state.get("adapter_fingerprint")):
                raise ValueError("Pilot reload mismatch")
            selected = read(run / "selected_prompt.json")
            config = {**read(run / "effective_config.json"), "max_length": self.cfg["inference_context"]}
            model, tok, fast, torch, environment = load_base(config, selected)
            if environment["versions"] != check["versions"]:
                raise ValueError("Runtime differs from pilot reload")
            if branch == "SFT":
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, str(run / "adapter"), is_trainable=False)
                if adapter_fingerprint(model) != state["adapter_fingerprint"]:
                    raise ValueError("Adapter fingerprint mismatch")
            fast.for_inference(model)
            self.backend = GPUBackend(selected["model_config"])
            self.backend.model, self.backend.tokenizer, self.backend.torch = model.eval(), tok, torch
            self.selected = selected
        if self.selected["prompt"]["version"] != self.cfg["prompt_version"]:
            raise ValueError("Prompt version differs from demo configuration")
        self.branch = branch

    def generate(self, fields, length):
        prompt = self.selected["prompt"]
        # Không nội suy input vào system; giữ nguyên prompt đã chọn và ví dụ đã đóng băng.
        messages = [{"role": "system", "content": prompt["system"]}]
        messages += prompt.get("example_messages", [])
        messages += [{"role": "user", "content": prompt["user_template"].format(**fields, length_units=length)}]
        if self.branch == "Tiny":
            from .tiny_dev import generate
            model, tokenizer, _, device = self.tiny
            cfg = read(self.root / self.cfg["tiny_run"] / "effective_config.json")
            return generate(model, tokenizer, messages, cfg["generation"], cfg["seed"], device)
        return self.backend.generate(messages, self.selected["model_config"]["seed"])


def worker(connection, root, cfg):
    # Chỉ truyền mã lỗi ra parent; không truyền exception có thể chứa user payload.
    backend = ModelBackend(root, cfg)
    try:
        while True:
            branch, fields, length = connection.recv()
            try:
                import time
                tick = time.perf_counter()
                backend.load(branch)
                connection.send(("loaded", time.perf_counter() - tick))
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                result = backend.generate(fields, length)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    result["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
                connection.send(("result", result))
            except Exception:
                connection.send(("error", "model_load_or_generation_failed"))
                return
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()
