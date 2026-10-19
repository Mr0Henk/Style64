"""Local 64-dimensional literary style embeddings."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from model_architecture import PairStyleLatentConfig, PairStyleLatentModel

ROOT = Path(__file__).resolve().parent


class Style64:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна в установленной версии PyTorch")
        config = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))
        config["encoder_name"] = str(ROOT / "encoder")
        self.model = PairStyleLatentModel(PairStyleLatentConfig.from_mapping(config))
        self.model.load_state_dict(load_file(str(ROOT / "style64.safetensors")), strict=True)
        self.model.to(self.device).float().eval()
        self.tokenizer = self.model.tokenizer

    def segments(self, text, overlap=0):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Текст пуст")
        if not 0 <= overlap < 1:
            raise ValueError("Перекрытие должно быть в диапазоне [0, 1)")
        encoding = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                  truncation=False, verbose=False)
        offsets = encoding["offset_mapping"]
        num_special = self.tokenizer.num_special_tokens_to_add(pair=False)
        capacity = 512 - num_special
        # Запас 2 токена на префикс/границы при токенизации вырезанного куска отдельно
        safe_capacity = max(1, capacity - 2)
        stride = max(1, round(safe_capacity * (1 - overlap)))
        result = []
        start = 0
        while start < len(offsets):
            end = min(start + safe_capacity, len(offsets))
            # Не режем слово посередине
            while end < len(offsets) and end > start + 2:
                pos = offsets[end][0]
                if pos == 0 or not (text[pos - 1].isalnum() and text[pos].isalnum()):
                    break
                end -= 1
            # Проверяем, что кусок влезает в 512 токенов вместе со спецтокенами
            while end > start + 1:
                a, b = offsets[start][0], offsets[end - 1][1]
                chunk = text[a:b]
                tok_len = len(self.tokenizer(
                    chunk, add_special_tokens=True, truncation=False, verbose=False
                )["input_ids"])
                if tok_len <= 512:
                    break
                end -= 1
            a, b = offsets[start][0], offsets[end - 1][1]
            chunk = text[a:b]
            result.append({
                "start_char": a,
                "end_char": b,
                "tokens": len(self.tokenizer(
                    chunk, add_special_tokens=False, truncation=False, verbose=False
                )["input_ids"]),
                "text": chunk
            })
            if end == len(offsets):
                break
            previous = start
            next_start = min(start + stride, end)
            while next_start > previous + 1 and next_start < end:
                pos = offsets[next_start][0]
                if pos == 0 or not (text[pos - 1].isalnum() and text[pos].isalnum()):
                    break
                next_start -= 1
            start = next_start
        return result
        
    def encode(self, texts, batch_size=8):
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts or any(not isinstance(x, str) or not x.strip() for x in texts):
            raise ValueError("Передайте непустые текстовые фрагменты")
        lengths = self.tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        if any(len(x) > 512 for x in lengths):
            raise ValueError("Фрагмент превышает 512 токенов. Используйте segments().")
        if batch_size < 1:
            raise ValueError("batch_size должен быть положительным")
        result = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                inputs = self.tokenizer(texts[i:i + batch_size], padding=True,
                                        truncation=False, return_tensors="pt").to(self.device)
                z = self.model.encode_texts(input_ids=inputs.input_ids,
                                            attention_mask=inputs.attention_mask)
                result.append(z.cpu().numpy())
        return np.concatenate(result)

    @staticmethod
    def centroid(vectors):
        v = np.asarray(vectors, dtype=np.float32)
        if v.ndim != 2 or v.shape[1] != 64 or len(v) == 0 or not np.isfinite(v).all():
            raise ValueError("Ожидается непустой массив конечных векторов формы (N, 64)")
        center = v.mean(axis=0)
        norm = np.linalg.norm(center)
        if norm == 0:
            raise ValueError("Нулевая норма центроида")
        return center / norm
