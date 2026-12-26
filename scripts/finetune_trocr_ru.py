"""Дообучение TrOCR на синтетических русских строках.

Старт — локальный microsoft/trocr-base-printed или уже сохранённый models/ru-trocr.
Сначала учатся только эмбеддинги. Когда их loss перестаёт падать (или кончается
бюджет эмбеддингов), размораживаются последние слои декодера с отдельным меньшим lr.
Чекпоинт перезаписывает --out только если CER на val не хуже старта.

    python scripts/finetune_trocr_ru.py --base models\\ru-trocr --steps 2000 --batch 4 --lr 0.001
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "datasets" / "synthetic_ru"
DEFAULT_BASE = ROOT / "models" / "hf_pretrained" / "trocr-base-printed"
DEFAULT_OUT = ROOT / "models" / "ru-trocr"


class LineDataset(Dataset):
    def __init__(self, jsonl: Path, processor) -> None:
        self.root = jsonl.parent
        self.rows = []
        with jsonl.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self.rows.append(json.loads(line))
        self.processor = processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        image = Image.open(self.root / row["file"]).convert("RGB")
        pixel = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            row["text"],
            padding="max_length",
            max_length=80,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        # Убираем ведущий <s>: для TrOCR первый предсказанный токен — уже текст, старт декодера = eos.
        bos_id = self.processor.tokenizer.bos_token_id
        pad_id = self.processor.tokenizer.pad_token_id
        if labels.numel() and int(labels[0]) == bos_id:
            labels = torch.cat([labels[1:], labels.new_full((1,), pad_id)])
        labels[labels == pad_id] = -100
        return {"pixel_values": pixel, "labels": labels}


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    prev = list(range(len(right) + 1))
    for i, ca in enumerate(left, 1):
        cur = [i]
        for j, cb in enumerate(right, 1):
            cur.append(
                min(
                    cur[-1] + 1,
                    prev[j] + 1,
                    prev[j - 1] + (ca != cb),
                )
            )
        prev = cur
    return prev[-1]


def decoder_layers(model):
    decoder = model.decoder
    inner = getattr(decoder, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None and inner is not None:
        layers = getattr(getattr(inner, "decoder", None), "layers", None)
    if layers is None or len(layers) == 0:
        raise RuntimeError("Не найден ModuleList слоёв декодера TrOCR")
    return layers


def configure_trainable(model, n_decoder_layers: int) -> int:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.decoder.get_output_embeddings().parameters():
        parameter.requires_grad = True
    for parameter in model.decoder.get_input_embeddings().parameters():
        parameter.requires_grad = True
    layers = decoder_layers(model)
    n_take = min(max(n_decoder_layers, 0), len(layers))
    if n_take:
        for layer in list(layers)[-n_take:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        inner = getattr(model.decoder, "model", None)
        layer_norm = getattr(inner, "layer_norm", None) if inner is not None else None
        if layer_norm is not None:
            for parameter in layer_norm.parameters():
                parameter.requires_grad = True
    return n_take


def make_optimizer(model, embed_lr: float, decoder_lr: float):
    embed_ids = set()
    embed_params = []
    for module in (
        model.decoder.get_input_embeddings(),
        model.decoder.get_output_embeddings(),
    ):
        if module is None:
            continue
        for parameter in module.parameters():
            if parameter.requires_grad and id(parameter) not in embed_ids:
                embed_ids.add(id(parameter))
                embed_params.append(parameter)
    other = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in embed_ids
    ]
    groups = [{"params": embed_params, "lr": embed_lr}]
    if other:
        groups.append({"params": other, "lr": decoder_lr})
    return torch.optim.AdamW(groups)


def load_val_rows(n: int) -> list:
    rows = []
    with (DATA / "val.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


@torch.no_grad()
def evaluate_cer(model, processor, device: str, rows: list) -> dict:
    was_training = model.training
    model.eval()
    cer_sum = 0.0
    exact = 0
    samples = []
    for row in rows:
        image = Image.open(DATA / row["file"]).convert("RGB")
        pixels = processor(image, return_tensors="pt").pixel_values.to(device)
        ids = model.generate(pixels, max_new_tokens=64)
        pred = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        ref = row["text"].strip()
        dist = _levenshtein(pred, ref)
        cer_sum += (dist / len(ref)) if ref else (0.0 if not pred else 1.0)
        if pred == ref:
            exact += 1
        if len(samples) < 3:
            samples.append({"pred": pred, "ref": ref})
    if was_training:
        model.train()
    n = len(rows) or 1
    return {
        "n": len(rows),
        "cer": cer_sum / n,
        "exact": exact,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--decoder-layers",
        type=int,
        default=2,
        help="Сколько последних слоёв декодера разморозить после плато эмбеддингов",
    )
    parser.add_argument(
        "--decoder-lr",
        type=float,
        default=2e-5,
        help="lr слоёв декодера. 1e-3 на всём декодере раньше застревал на loss ~3.3",
    )
    parser.add_argument(
        "--decoder-steps",
        type=int,
        default=1000,
        help="Минимум шагов после разморозки, даже если --steps уже исчерпан",
    )
    parser.add_argument("--embed-min", type=int, default=400)
    parser.add_argument("--plateau-tol", type=float, default=0.02)
    parser.add_argument("--eval-n", type=int, default=40)
    parser.add_argument(
        "--start-phase",
        choices=("embeddings", "decoder"),
        default="embeddings",
        help="decoder: сразу последние слои, без повторной заморозки уже обученного чекпоинта",
    )
    args = parser.parse_args()

    train_json = DATA / "train.jsonl"
    if not train_json.is_file():
        raise SystemExit("Нет train.jsonl. Сначала: python scripts/generate_synthetic_ru.py")

    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from transformers.models.vision_encoder_decoder.modeling_vision_encoder_decoder import (
        shift_tokens_right,
    )

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = TrOCRProcessor.from_pretrained(args.base, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(args.base)
    # У trocr-base-printed старт декодера — eos (id 2), не <s>. Подмена на cls ломает сдвиг меток.
    model.config.decoder_start_token_id = processor.tokenizer.eos_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.generation_config.decoder_start_token_id = processor.tokenizer.eos_token_id
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
    model.generation_config.eos_token_id = processor.tokenizer.sep_token_id
    n_layers = len(decoder_layers(model))
    phase = "embeddings"
    taken_layers = 0
    if args.start_phase == "decoder":
        taken_layers = configure_trainable(model, args.decoder_layers)
        phase = "decoder"
    else:
        configure_trainable(model, 0)
    model.to(device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    dataset = LineDataset(train_json, processor)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=0)
    embed_lr = args.lr if phase == "embeddings" else min(args.lr, 1e-4)
    optimizer = make_optimizer(model, embed_lr, args.decoder_lr)
    use_fp16 = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    model.train()

    val_rows = load_val_rows(args.eval_n) if args.eval_n > 0 else []
    baseline: Optional[dict] = None
    if val_rows:
        baseline = evaluate_cer(model, processor, device, val_rows)
        print(
            f"cer_before={baseline['cer']:.4f} exact={baseline['exact']}/{baseline['n']}",
            flush=True,
        )
        for sample in baseline["samples"]:
            print(f"  before pred: {sample['pred']}", flush=True)
            print(f"  before ref:  {sample['ref']}", flush=True)

    step = 0
    loss_sum = 0.0
    window = 0
    history = []
    flat_hits = 0
    target = args.steps
    hard_cap = args.steps + max(args.decoder_steps, 0)
    preview = val_rows[0] if val_rows else json.loads(
        (DATA / "val.jsonl").open(encoding="utf-8").readline()
    )
    preview_image = Image.open(DATA / preview["file"]).convert("RGB")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        "device={0} samples={1} embed_steps={2} decoder_layers_ready={3}/{4} "
        "trainable={5} phase={6} embed_lr={7}".format(
            device,
            len(dataset),
            args.steps,
            taken_layers,
            n_layers,
            trainable,
            phase,
            embed_lr,
        ),
        flush=True,
    )

    def unfreeze(reason: str) -> None:
        nonlocal phase, optimizer, target, embed_lr
        taken = configure_trainable(model, args.decoder_layers)
        # Эмбеддинги на 1e-3 уже сдвинулись. Дальше им хватает меньшего шага,
        # иначе последние слои декодера не догоняют скачущий выход.
        embed_lr = min(args.lr, 1e-4)
        optimizer = make_optimizer(model, embed_lr, args.decoder_lr)
        phase = "decoder"
        target = min(hard_cap, max(args.steps, step + args.decoder_steps))
        trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            "unfreeze step={0} reason={1} layers={2} embed_lr={3} decoder_lr={4} "
            "target={5} trainable={6}".format(
                step,
                reason,
                taken,
                embed_lr,
                args.decoder_lr,
                target,
                trainable_now,
            ),
            flush=True,
        )

    while step < target:
        for batch in loader:
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            decoder_input_ids = shift_tokens_right(
                labels,
                model.config.pad_token_id,
                model.config.decoder_start_token_id,
            )
            # Свой CE без сдвига: в transformers 4.57 ForCausalLMLoss сдвигает метки ещё раз,
            # поверх shift_tokens_right, и строка не обучается.
            with torch.amp.autocast("cuda", enabled=use_fp16):
                logits = model(
                    pixel_values=pixels,
                    decoder_input_ids=decoder_input_ids,
                ).logits
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                )
            scaler.scale(loss).backward()
            if phase == "decoder":
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    1.0,
                )
            scaler.step(optimizer)
            scaler.update()
            step += 1
            loss_sum += float(loss.detach())
            window += 1
            if step % 20 == 0 or step == target:
                window_loss = loss_sum / max(window, 1)
                history.append(window_loss)
                recent_s = ""
                if phase == "embeddings" and step >= args.embed_min and len(history) >= 20:
                    recent = sum(history[-10:]) / 10.0
                    prev = sum(history[-20:-10]) / 10.0
                    recent_s = f" recent={recent:.4f} prev={prev:.4f}"
                    if prev - recent < args.plateau_tol * max(prev, 1e-6):
                        flat_hits += 1
                    else:
                        flat_hits = 0
                print(
                    f"step {step}/{target} loss {window_loss:.4f} phase={phase}{recent_s}",
                    flush=True,
                )
                loss_sum = 0.0
                window = 0
                if phase == "embeddings" and flat_hits >= 2 and step >= args.embed_min:
                    unfreeze("plateau")
                    flat_hits = 0
            if step % 100 == 0:
                model.eval()
                preview_pixels = processor(preview_image, return_tensors="pt").pixel_values.to(device)
                with torch.no_grad():
                    ids = model.generate(preview_pixels, max_new_tokens=48)
                pred = processor.batch_decode(ids, skip_special_tokens=True)[0]
                print(f"  preview: {pred}", flush=True)
                print(f"  target:  {preview['text']}", flush=True)
                model.train()
            if phase == "embeddings" and step >= args.steps:
                unfreeze("embed_budget")
            if step >= target:
                break

    after = None
    if val_rows:
        after = evaluate_cer(model, processor, device, val_rows)
        print(
            f"cer_after={after['cer']:.4f} exact={after['exact']}/{after['n']}",
            flush=True,
        )
        for sample in after["samples"]:
            print(f"  after pred: {sample['pred']}", flush=True)
            print(f"  after ref:  {sample['ref']}", flush=True)

    improved = baseline is None or after is None or after["cer"] <= baseline["cer"] + 1e-4
    if improved:
        args.out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.out)
        processor.save_pretrained(args.out)
        print(f"сохранено: {args.out}", flush=True)
    else:
        print(
            "чекпоинт не перезаписан: CER {0:.4f} хуже старта {1:.4f}".format(
                after["cer"], baseline["cer"]
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
