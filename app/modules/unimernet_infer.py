"""Инференс UniMERNet (HF wanderkid/unimernet_*) поверх вендоренного пакета 0.2.3."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
_THIRD = _ROOT / "third_party"
_WEIGHT_NAMES = (
    "unimernet_tiny.pth",
    "unimernet_small.pth",
    "unimernet_base.pth",
    "pytorch_model.pth",
)


def _ensure_import_path() -> None:
    third = str(_THIRD)
    if third not in sys.path:
        sys.path.insert(0, third)


def weights_path(model_dir: Path) -> Path:
    for name in _WEIGHT_NAMES:
        candidate = model_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"В {model_dir} нет весов ({', '.join(_WEIGHT_NAMES)})"
    )


class UniMERNetRecognizer:
    def __init__(self, model_dir: Path, device: Optional[str] = None) -> None:
        _ensure_import_path()
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

        import argparse

        from omegaconf import OmegaConf
        from unimernet.common.config import Config
        import unimernet.tasks as tasks
        from unimernet.processors import load_processor

        self.model_dir = Path(model_dir)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        cfg_file = _ROOT / "configs" / "unimernet_infer.yaml"
        raw = OmegaConf.load(cfg_file)
        raw.model.model_config.model_name = str(self.model_dir)
        raw.model.tokenizer_config.path = str(self.model_dir)
        raw.run.device = "cuda" if device == "cuda" else "cpu"
        runtime_cfg = self.model_dir / "_runtime_infer.yaml"
        OmegaConf.save(raw, runtime_cfg)

        args = argparse.Namespace(cfg_path=str(runtime_cfg), options=None)
        cfg = Config(args)
        task = tasks.setup_task(cfg)
        model = task.build_model(cfg)
        self._load_weights(model, weights_path(self.model_dir))
        self.model = model.to(self.device)
        self.model.eval()
        self.processor = load_processor(
            "formula_image_eval",
            cfg.config.datasets.formula_rec_eval.vis_processor.eval,
        )

    @staticmethod
    def _load_weights(model, path: Path) -> None:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        if not isinstance(state, dict):
            raise RuntimeError(f"Непонятный чекпоинт: {path}")
        cleaned = {k.replace("module.", "", 1): v for k, v in state.items()}
        msg = model.load_state_dict(cleaned, strict=False)
        missing = len(msg.missing_keys)
        unexpected = len(msg.unexpected_keys)
        print(
            f"UniMERNet weights {path.name}: missing={missing} unexpected={unexpected}",
            flush=True,
        )
        if missing > 50:
            print("  missing sample:", msg.missing_keys[:8], flush=True)

    def predict_path(self, image_path: Path) -> str:
        image = Image.open(image_path).convert("RGB")
        return self.predict_pil(image)

    def predict_pil(self, image: Image.Image) -> str:
        pixel = self.processor(image).unsqueeze(0).to(self.device)
        return self.predict_pils([image])[0]

    def predict_pils(self, images: list, use_cache: bool = True) -> list:
        pixels = torch.stack([self.processor(image) for image in images]).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                {"image": pixels},
                temperature=0.0,
                do_sample=False,
                top_p=0.95,
                use_cache=use_cache,
            )
        return list(output["pred_str"])
