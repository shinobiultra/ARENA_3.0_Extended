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

    def _inputs(self, conversations: list[list[dict]]):
        """Each conversation is a list of {"role", "text", "image" (optional array)} turns."""
        from PIL import Image

        texts, images = [], []
        for turns in conversations:
            messages = []
            for turn in turns:
                content = [{"type": "text", "text": turn["text"]}]
                if turn.get("image") is not None:
                    content.insert(0, {"type": "image"})
                    images.append(Image.fromarray(turn["image"]))
                messages.append({"role": turn["role"], "content": content})
            texts.append(
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        self.tokenizer.padding_side = "left"
        return self.processor(
            text=texts, images=images or None, padding=True, return_tensors="pt"
        ).to(self.device)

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
        inputs = self._inputs([[{"role": "user", "text": question, "image": picture}]])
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
