"""The vision-language model that W47 and W48 read: Qwen3-VL-2B, frozen, at one pinned revision."""

from __future__ import annotations

import numpy as np

REPO = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"


class Donor:
    """Load once, then call `answer_logits` (W48) or `states` (W47)."""

    def __init__(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(REPO, revision=REVISION)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            REPO, revision=REVISION, dtype=torch.bfloat16
        )
        self.model.to(self.device).eval()
        self.encoded = {}

    def _texts(self, conversations: list[list[dict]]) -> tuple[list[str], list[np.ndarray]]:
        """Each conversation is a list of {"role", "text", "image" (optional array)} turns."""
        texts, images = [], []
        for turns in conversations:
            messages = []
            for turn in turns:
                content = [{"type": "text", "text": turn["text"]}]
                if turn.get("image") is not None:
                    content.insert(0, {"type": "image"})
                    images.append(turn["image"])
                messages.append({"role": turn["role"], "content": content})
            texts.append(
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        self.tokenizer.padding_side = "left"
        return texts, images

    def _encode(self, picture: np.ndarray):
        """The vision encoder's output for one picture. W48 repeats its pictures a lot, so each is encoded once.

        The copies wait in main memory. Several hundred of them would fill a gigabyte on the GPU.
        """
        key = picture.shape, picture.tobytes()
        if key not in self.encoded:
            inputs = self.processor.image_processor(images=[picture], return_tensors="pt").to(self.device)
            grid = inputs["image_grid_thw"]
            out = self.model.model.get_image_features(inputs["pixel_values"], grid, return_dict=True)
            self.encoded[key] = [part[0].cpu() for part in (grid, out.pooler_output, *out.deepstack_features)]
        grid, features, *levels = (part.to(self.device) for part in self.encoded[key])
        return grid, features, levels

    def _inputs(self, conversations: list[list[dict]]) -> dict:
        """What the model needs for a batch of conversations, with ready-made picture features."""
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            BaseModelOutputWithDeepstackFeatures,
        )

        texts, pictures = self._texts(conversations)
        grids, features, levels = zip(*(self._encode(picture) for picture in pictures), strict=True)
        # The template leaves one placeholder per picture. The model wants one per image token.
        sizes = iter(len(f) for f in features)
        pad = self.processor.image_token
        texts = ["".join(part + pad * next(sizes) for part in t.split(pad)[:-1]) + t.split(pad)[-1] for t in texts]
        tokens = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.device)
        return {
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "mm_token_type_ids": (tokens["input_ids"] == self.model.config.image_token_id).int(),
            "image_grid_thw": self.torch.stack(grids),
            "mm_encoder_outputs": {
                "image": BaseModelOutputWithDeepstackFeatures(
                    pooler_output=features, deepstack_features=[list(level) for level in zip(*levels, strict=True)]
                )
            },
        }

    def answer_logits(
        self, conversations: list[list[dict]], answers: list[str], batch: int = 24
    ) -> np.ndarray:
        """(conversations, answers): log probability of each one-token answer as the next token."""
        ids = [self.tokenizer.encode(a, add_special_tokens=False) for a in answers]
        assert all(len(i) == 1 for i in ids), f"not one token each: {answers}"
        columns = [i[0] for i in ids]
        rows = []
        with self.torch.inference_mode():
            for start in range(0, len(conversations), batch):
                inputs = self._inputs(conversations[start : start + batch])
                logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1]
                rows.append(logits.float().log_softmax(-1)[:, columns].cpu().numpy())
        return np.concatenate(rows)

    def states(self, picture: np.ndarray, layers: list[int], question: str = "Describe this image."):
        """The image tokens' residual states: a tensor (layers, rows * cols, width) and (rows, cols).

        Layer 0 is what enters the language model. Layer k is the output of its k-th block.
        """
        with self.torch.inference_mode():
            inputs = self._inputs([[{"role": "user", "text": question, "image": picture}]])
        self.encoded.clear()  # W47 shows every picture once
        _, height, width = inputs["image_grid_thw"][0].tolist()
        merge = self.model.config.vision_config.spatial_merge_size
        with self.torch.inference_mode():
            hidden = self.model.model(
                **inputs, output_hidden_states=True, use_cache=False
            ).hidden_states
            is_image = inputs["input_ids"][0] == self.model.config.image_token_id
            grid = (height // merge, width // merge)
            assert int(is_image.sum()) == grid[0] * grid[1], "image tokens don't fill the grid"
            return self.torch.stack([hidden[k][0, is_image].float() for k in layers]), grid
