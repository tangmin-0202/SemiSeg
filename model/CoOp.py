# -*- codeing = utf-8 -*-
# @Time :2026/8/4 16:36
# @Author : 202122450625唐敏
# @File :CoOp.py
# @Software: PyCharm
import torch
import torch.nn as nn

from model.CLIP.clip import tokenize


class TextEncoder(nn.Module):
    """调用 CLIP 原始文本 Transformer 编码 CoOp 生成的连续提示。"""

    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        # prompts: [K, 77, ctx_dim]
        x = prompts.to(self.dtype)
        x = x + self.positional_embedding.to(self.dtype)
        x = x.permute(1, 0, 2)  # [K,L,D] -> [L,K,D]
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # [L,K,D] -> [K,L,D]
        x = self.ln_final(x).to(self.dtype)

        eos_index = tokenized_prompts.argmax(dim=-1)
        batch_index = torch.arange(x.shape[0], device=x.device)
        x = x[batch_index, eos_index]
        return x @ self.text_projection


class PromptLearner(nn.Module):
    """
    九类 2D 腹部 CT 的 CoOp 提示学习器。

    固定文本示例：
        "the liver in an abdominal CT slice"

    加入 n_ctx=4 后，模型内部的提示近似为：
        X X X X the liver in an abdominal CT slice.

    X 并不是实际单词，而是可训练的连续上下文向量。
    """

    def __init__(
        self,
        args,
        prompts,
        clip_model,
        n_ctx=4,
        CSC=True,
        class_token_position="end",
    ):
        super().__init__()

        if class_token_position not in {"end", "middle", "front"}:
            raise ValueError(
                "class_token_position 必须为 'end'、'middle' 或 'front'"
            )

        self.n_cls = len(prompts)
        self.n_ctx = n_ctx
        self.class_token_position = class_token_position
        self.dtype = clip_model.dtype

        ctx_dim = clip_model.ln_final.weight.shape[0]

        # CSC=True：每一类拥有自己独立的可学习上下文。
        if CSC:
            ctx_vectors = torch.empty(
                self.n_cls, n_ctx, ctx_dim,
                device=args.device,
                dtype=self.dtype,
            )
        else:
            ctx_vectors = torch.empty(
                n_ctx, ctx_dim,
                device=args.device,
                dtype=self.dtype,
            )

        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)

        prompts = [p.replace("_", " ").strip() for p in prompts]
        prompt_prefix = " ".join(["X"] * n_ctx)
        full_prompts = [f"{prompt_prefix} {p}." for p in prompts]

        tokenized_prompts = torch.cat(
            [tokenize(p) for p in full_prompts],
            dim=0,
        ).to(args.device)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts)
            embedding = embedding.to(self.dtype)

        self.register_buffer(
            "tokenized_prompts",
            tokenized_prompts,
        )
        self.register_buffer(
            "token_prefix",
            embedding[:, :1, :],
        )
        self.register_buffer(
            "token_suffix",
            embedding[:, 1 + n_ctx:, :],
        )

        # middle/front 模式需要知道类别文本 token 长度。
        tokenizer = getattr(clip_model, "tokenizer", None)
        self.name_lens = []
        if tokenizer is not None:
            for name in prompts:
                self.name_lens.append(len(tokenizer.encode(name)))
        else:
            # OpenAI CLIP 未暴露 tokenizer 时，用 tokenized 结果近似统计。
            for i in range(self.n_cls):
                tokens = tokenized_prompts[i]
                non_special = ((tokens != 0) & (tokens != tokens.max())).sum()
                self.name_lens.append(max(int(non_special.item()) - n_ctx, 1))

    def forward(self):
        ctx = self.ctx

        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            return torch.cat([prefix, ctx, suffix], dim=1)

        prompts = []

        if self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2

            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i:i + 1]
                class_i = suffix[i:i + 1, :name_len]
                suffix_i = suffix[i:i + 1, name_len:]
                ctx_i_1 = ctx[i:i + 1, :half_n_ctx]
                ctx_i_2 = ctx[i:i + 1, half_n_ctx:]

                prompts.append(
                    torch.cat(
                        [prefix_i, ctx_i_1, class_i, ctx_i_2, suffix_i],
                        dim=1,
                    )
                )

        elif self.class_token_position == "front":
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i:i + 1]
                class_i = suffix[i:i + 1, :name_len]
                suffix_i = suffix[i:i + 1, name_len:]
                ctx_i = ctx[i:i + 1]

                prompts.append(
                    torch.cat(
                        [prefix_i, class_i, ctx_i, suffix_i],
                        dim=1,
                    )
                )

        return torch.cat(prompts, dim=0)


class PromptMaker(nn.Module):
    """独立于分割模型的 CoOp 文本模块，使用方法与 3D 版本一致。"""

    def __init__(
        self,
        args,
        prompts,
        clip_model,
        n_ctx=4,
        CSC=True,
        class_token_position="end",
    ):
        super().__init__()

        self.prompt_learner = PromptLearner(
            args=args,
            prompts=prompts,
            clip_model=clip_model,
            n_ctx=n_ctx,
            CSC=CSC,
            class_token_position=class_token_position,
        )
        self.text_encoder = TextEncoder(clip_model)

    def forward(self):
        prompts = self.prompt_learner()
        tokenized_prompts = self.prompt_learner.tokenized_prompts

        text_features = self.text_encoder(
            prompts,
            tokenized_prompts,
        )
        text_features = text_features / text_features.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)

        # [9, 512]
        return text_features