"""Training-only GTC attention auxiliary decoder for FeatherOCR.

The decoder is never part of the ONNX export path: it guides the shared CNN
encoder and SVTR context during training, while evaluation/export call only
``GTCModel.backbone`` (identical inference graph to the CTC-only Reader).
"""

from __future__ import annotations

import math

import torch
from torch import nn

try:
    from labels import ALPHABET
except ModuleNotFoundError:  # imported as ``train.gtc`` from repository root
    from train.labels import ALPHABET

PAD_ID = 0
BOS_ID = len(ALPHABET) + 1
EOS_ID = len(ALPHABET) + 2
VOCAB_SIZE = len(ALPHABET) + 3


def encode_text(text: str) -> list[int]:
    """Map a label string to GTC token ids (chars share CTC ids 1..62)."""
    if not text:
        return []
    return [ALPHABET.index(ch) + 1 for ch in text]


def make_teacher_forcing_targets(texts: list[str], device=None):
    """Return ``(decoder_in, targets)`` padded with ``PAD_ID``."""
    encoded = [encode_text(text) for text in texts]
    max_len = max((len(ids) for ids in encoded), default=0) + 1
    decoder_in = torch.full((len(texts), max_len), PAD_ID, dtype=torch.long)
    targets = torch.full((len(texts), max_len), PAD_ID, dtype=torch.long)
    for row, ids in enumerate(encoded):
        seq_in = [BOS_ID] + ids
        seq_out = ids + [EOS_ID]
        decoder_in[row, :len(seq_in)] = torch.tensor(seq_in, dtype=torch.long)
        targets[row, :len(seq_out)] = torch.tensor(seq_out, dtype=torch.long)
    if device is not None:
        decoder_in = decoder_in.to(device)
        targets = targets.to(device)
    return decoder_in, targets


class GTCAttentionDecoder(nn.Module):
    """Lightweight 2-layer Transformer decoder trained with teacher forcing."""

    def __init__(self, in_channels: int = 384, d_model: int = 128,
                 nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 vocab_size: int = VOCAB_SIZE, max_source_steps: int = 64,
                 max_target_steps: int = 64):
        super().__init__()
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.max_source_steps = int(max_source_steps)
        self.max_target_steps = int(max_target_steps)

        self.input_proj = nn.Linear(self.in_channels, self.d_model)
        self.src_pos_embed = nn.Parameter(
            torch.randn(1, self.max_source_steps, self.d_model) * 0.02)
        self.tgt_embed = nn.Embedding(self.vocab_size, self.d_model,
                                      padding_idx=PAD_ID)
        self.tgt_pos_embed = nn.Parameter(
            torch.randn(1, self.max_target_steps, self.d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=self.d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=False)
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.output_proj = nn.Linear(self.d_model, self.vocab_size)
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05,
                                           ignore_index=PAD_ID)

    def _position_embedding(self, table: torch.Tensor, steps: int,
                            name: str) -> torch.Tensor:
        limit = table.size(1)
        if steps <= limit:
            return table[:, :steps]
        # Allow longer inputs at training time via linear interpolation.
        pos = table.transpose(1, 2)
        pos = nn.functional.interpolate(pos, size=steps, mode='linear',
                                        align_corners=False)
        return pos.transpose(1, 2)

    def encode_memory(self, z: torch.Tensor) -> torch.Tensor:
        """Convert [B, C, 1, T] visual features to [B, T, d_model] memory."""
        if z.dim() == 4:
            z = z.squeeze(2)
        if z.dim() != 3:
            raise ValueError(f'expected [B, C, 1, T] or [B, C, T], got {tuple(z.shape)}')
        if z.size(1) == self.in_channels:
            z = z.transpose(1, 2)
        elif z.size(-1) != self.in_channels:
            raise ValueError(
                f'expected C={self.in_channels}, got feature shape {tuple(z.shape)}')
        steps = z.size(1)
        memory = self.input_proj(z)
        memory = memory + self._position_embedding(
            self.src_pos_embed, steps, 'source')
        return memory

    def forward(self, z: torch.Tensor, tgt_in: torch.Tensor | None = None,
                tgt_out: torch.Tensor | None = None,
                texts: list[str] | None = None):
        if tgt_in is None:
            if texts is None:
                raise ValueError('provide texts or tgt_in for teacher forcing')
            tgt_in, auto_out = make_teacher_forcing_targets(texts, device=z.device)
            if tgt_out is None:
                tgt_out = auto_out
        elif tgt_out is None:
            raise ValueError('tgt_out is required when tgt_in is provided')

        memory = self.encode_memory(z)
        if tgt_in.dim() != 2:
            raise ValueError('tgt_in must have shape [B, L]')
        steps = tgt_in.size(1)
        if steps > self.max_target_steps:
            raise ValueError(
                f'target length {steps} exceeds max_target_steps={self.max_target_steps}')
        x = self.tgt_embed(tgt_in) * math.sqrt(self.d_model)
        x = x + self.tgt_pos_embed[:, :steps]
        causal = torch.triu(
            torch.ones(steps, steps, dtype=torch.bool, device=x.device),
            diagonal=1)
        padding = tgt_in.eq(PAD_ID)
        x = self.decoder(x, memory, tgt_mask=causal,
                         tgt_key_padding_mask=padding)
        logits = self.output_proj(x)
        if tgt_out is None:
            return logits
        loss = self.loss_fn(logits.reshape(-1, self.vocab_size),
                            tgt_out.reshape(-1))
        return logits, loss


class GTCModel(nn.Module):
    """Wrap a Reader backbone with the training-only GTC auxiliary head.

    ``forward(x, texts=...)`` during training encodes ``x`` once and returns
    ``(ctc_logits, attn_loss)``.  In eval mode (and for export) it delegates
    directly to ``self.backbone(x)``, so the inference graph is unchanged.
    """

    def __init__(self, backbone, *, in_channels: int | None = None, **gtc_kwargs):
        super().__init__()
        self.backbone = backbone
        if in_channels is None:
            in_channels = getattr(backbone, 'encoded_channels', None)
            if in_channels is None:
                in_channels = 120
        self.gtc = GTCAttentionDecoder(in_channels=in_channels, **gtc_kwargs)

    def forward(self, x: torch.Tensor, texts: list[str] | None = None,
                tgt_in: torch.Tensor | None = None,
                tgt_out: torch.Tensor | None = None):
        if not self.training or (texts is None and tgt_in is None):
            # Evaluation and inference use only the CTC backbone.
            return self.backbone(x)
        z = self.backbone.encode(x)
        ctc_logits = self.backbone.decode(z)
        _, attn_loss = self.gtc(z, tgt_in=tgt_in, tgt_out=tgt_out, texts=texts)
        return ctc_logits, attn_loss

    def export_onnx(self, path, width):
        return self.backbone.export_onnx(path, width)
