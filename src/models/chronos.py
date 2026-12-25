# src/models/chronos.py
"""Wrapper de ChronosPipeline con fine-tuning sobre el T5 interno."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from chronos import ChronosPipeline
from transformers import Trainer, TrainingArguments

from src.config import settings

logger = logging.getLogger(__name__)


class ChronosForecaster:
    """Encapsula carga, inference y fine-tuning de Chronos-T5."""

    def __init__(
        self,
        model_id: str | None = None,
        device: str | None = None,
        num_samples: int | None = None,
        quantile_levels: List[float] | None = None,
    ):
        self.model_id = model_id or settings.CHRONOS_MODEL_ID
        self.device = device or settings.CHRONOS_DEVICE
        self.num_samples = num_samples or settings.CHRONOS_NUM_SAMPLES
        self.quantile_levels = quantile_levels or [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        logger.info("Cargando ChronosPipeline: %s en %s", self.model_id, self.device)
        self.pipeline = ChronosPipeline.from_pretrained(
            self.model_id, device_map=self.device, torch_dtype=torch.float32
        )

    # ── Inference ──────────────────────────────────────────────────────────
    def predict_quantiles(
        self, context: np.ndarray, prediction_length: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Retorna (cuantiles, media) con shape (h, K) y (h,)."""
        q, mean = self.pipeline.predict_quantiles(
            torch.tensor(context, dtype=torch.float32),
            prediction_length=prediction_length,
            quantile_levels=self.quantile_levels,
            num_samples=self.num_samples,
        )
        return q[0].numpy(), mean[0].numpy()

    # ── Fine-tuning ────────────────────────────────────────────────────────
    @staticmethod
    def _build_windows(
        train: np.ndarray, ctx_len: int, pred_len: int, min_past: int
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Ventanas deslizantes (contexto -> etiqueta) SOLO desde el train."""
        wins = []
        for i in range(min_past, len(train)):
            ctx = train[max(0, i - ctx_len) : i]
            if len(ctx) < ctx_len:
                ctx = np.concatenate([np.full(ctx_len - len(ctx), np.nan), ctx])
            lbl = train[i : i + pred_len]
            if len(lbl) < pred_len:
                lbl = np.concatenate([lbl, np.full(pred_len - len(lbl), np.nan)])
            if len(lbl) == 0:
                continue
            wins.append((ctx, lbl))
        return wins

    def _make_dataset(self, series_dict, train_range):
        """Tokeniza ventanas con el ChronosTokenizer oficial."""
        tok = self.pipeline.tokenizer
        ctx_len = self.pipeline.model.config.context_length
        pred_len = self.pipeline.model.config.prediction_length
        rows = []
        for s in series_dict.values():
            train = s.loc[train_range[0] : train_range[1]].to_numpy(dtype=np.float32)
            for ctx, lbl in self._build_windows(train, ctx_len, pred_len, settings.FT_MIN_PAST):
                ids, att, scale = tok.context_input_transform(torch.tensor(ctx).unsqueeze(0))
                lab, lab_mask = tok.label_input_transform(torch.tensor(lbl).unsqueeze(0), scale)
                lab = lab.clone()
                lab[lab_mask == 0] = -100
                rows.append({"input_ids": ids[0], "attention_mask": att[0], "labels": lab[0]})
        if not rows:
            raise RuntimeError("No se generaron ventanas de entrenamiento")
        ds = torch.utils.data.TensorDataset(
            torch.stack([r["input_ids"] for r in rows]),
            torch.stack([r["attention_mask"] for r in rows]),
            torch.stack([r["labels"] for r in rows]),
        )

        class Wrap(torch.utils.data.Dataset):
            def __len__(self_):
                return len(ds)

            def __getitem__(self_, i):
                a, b, c = ds[i]
                return {"input_ids": a, "attention_mask": b, "labels": c}

        return Wrap()

    def fine_tune(
        self,
        series_dict,
        train_range,
        output_dir: str = "/tmp/chronos-ft",
    ):
        """Ajuste fino del T5 interno con SOLO el train."""
        train_dataset = self._make_dataset(series_dict, train_range)
        num_steps = max(1, len(train_dataset) * settings.FT_EPOCHS // settings.FT_BATCH_SIZE)
        warmup_steps = max(1, int(settings.FT_WARMUP_RATIO * num_steps))
        logger.info(
            "Ventanas: %d | Pasos: %d | Warmup: %d",
            len(train_dataset), num_steps, warmup_steps,
        )

        args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=settings.FT_BATCH_SIZE,
            num_train_epochs=settings.FT_EPOCHS,
            learning_rate=settings.FT_LR,
            warmup_steps=warmup_steps,
            logging_steps=50,
            save_strategy="no",
            report_to=[],
            use_cpu=(self.device == "cpu"),
            fp16=False,
            seed=settings.RANDOM_SEED,
            dataloader_num_workers=0,
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=self.pipeline.inner_model, args=args, train_dataset=train_dataset
        )
        trainer.train()
        try:
            self.pipeline.inner_model.save_pretrained(output_dir)
            logger.info("Pesos fine-tuned guardados en %s", output_dir)
        except Exception as e:
            logger.warning("No se pudo guardar: %s", e)
        return self