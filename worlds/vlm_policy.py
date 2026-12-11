"""Constrained next-token decisions from a frozen SmolVLM backbone and replaceable output rows."""

import torch
from safetensors import safe_open
from transformers import AutoModelForVision2Seq, AutoProcessor

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
REVISION = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"


class ActionTokenPolicy:
    def __init__(self, model_path, letters, prompt):
        self.letters = letters
        source = model_path or MODEL
        self.processor = AutoProcessor.from_pretrained(source, revision=REVISION)
        self.model = AutoModelForVision2Seq.from_pretrained(
            source, revision=REVISION, torch_dtype=torch.float32
        ).eval()
        self.model.requires_grad_(False)
        token_ids = [
            self.processor.tokenizer.encode(c, add_special_tokens=False)
            for c in letters
        ]
        if any(len(ids) != 1 for ids in token_ids):
            raise ValueError("Each command must be represented by one output token")
        self.ids = torch.tensor(token_ids).flatten()
        self.head = self.model.get_output_embeddings().weight
        self.original = self.head[self.ids].detach().clone()
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.max_image_size = {"longest_edge": 256}
        self.processor.image_processor.size = {"longest_edge": 256}
        self.processor.image_seq_len = 16
        self.default_instruction = prompt

    @torch.no_grad()
    def encode(self, image, instruction=None):
        prompt = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": instruction or self.default_instruction,
                        },
                    ],
                }
            ],
            add_generation_prompt=True,
        )

        inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        return self.model.model(**inputs, use_cache=False).last_hidden_state[0, -1]

    @torch.no_grad()
    def act(self, features):
        return int(torch.mv(self.head[self.ids], features).argmax())

    @torch.no_grad()
    def restore(self, path):
        with safe_open(path, framework="pt") as checkpoint:
            meta = checkpoint.metadata() or {}
            if (
                meta.get("model") != MODEL
                or meta.get("revision") != REVISION
                or meta.get("tokens", "ABC") != self.letters
            ):
                raise ValueError("Checkpoint belongs to a different model revision")
            rows = checkpoint.get_tensor("action_rows")
        if rows.shape != self.original.shape or not rows.isfinite().all():
            raise ValueError("Invalid action-token weights")
        self.head.index_copy_(0, self.ids, rows)
