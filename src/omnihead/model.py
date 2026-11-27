# SPDX-FileCopyrightText: 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: AGPL-3.0-only

"""OmniHead neural network model definitions.

Architecture overview
---------------------
``OmniHead`` is the top-level model consisting of:

* **Encoder** — :class:`Swin3D` wrapping the standalone Apache-2.0
  ``SwinTransformer3D`` backbone (Video-Swin-Transformer, matching the
  ``omnivore_swinT`` trunk layout).  Input shape: ``(B, T, C, H, W)``.
* **Decoder** — :class:`FaceDecoder`, a DETR-style cross-attention decoder.
  Each facial-behaviour task gets a dedicated learnable query token that
  attends to the projected spatial feature map.  MLP heads map each token
  to the task output space.

Factory functions
-----------------
``create_model_finetune(checkpoint_path)``
    Builds the inference model and loads fine-tuned weights.

Intermediate features
---------------------
``register_feature_hooks(model, window_size)``
    Attaches forward hooks that collect the projected spatial feature map
    and all task-token embeddings during inference.
"""

import copy
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Type

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from omnihead.swin3d import SwinTransformer3D

# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

_SWIN3D_CONFIGS = {
    "omnivore_swinT": dict(
        patch_size=(2, 4, 4),
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=(8, 7, 7),
        drop_path_rate=0.2,
        patch_norm=True,
    ),
}


class Swin3D(nn.Module):
    """3-D Swin Transformer encoder matching the Omnivore SwinT trunk.

    Uses the standalone Apache-2.0 ``SwinTransformer3D`` architecture directly
    instead of fetching ``facebookresearch/omnivore`` via ``torch.hub``.

    Parameters
    ----------
    name:
        Backbone configuration name (default ``"omnivore_swinT"``).
    """

    def __init__(self, name: str = "omnivore_swinT") -> None:
        super().__init__()
        if name not in _SWIN3D_CONFIGS:
            raise ValueError(
                f"Unsupported Swin3D variant {name!r}; expected one of {sorted(_SWIN3D_CONFIGS)}."
            )
        self.encoder = SwinTransformer3D(**_SWIN3D_CONFIGS[name])
        self.output_features: int = self.encoder.num_features

    def forward(self, x: Tensor) -> Tensor:
        """Encode a batch of video clips.

        Parameters
        ----------
        x:
            Input tensor of shape ``(B, T, C, H, W)`` in ``float32``.

        Returns
        -------
        Tensor
            Spatial feature map of shape ``(B, D, T_out, H_out, W_out)``.
        """
        b, t, c, h, w = x.size()
        x = rearrange(x, "b t c h w -> b c t h w")
        # Swin3D requires at least 2 temporal frames; duplicate when T=1.
        if t == 1:
            x = x.repeat(1, 1, 2, 1, 1)
        return self.encoder(x)  # (B, D, T_out, H_out, W_out)


# ---------------------------------------------------------------------------
# Transformer decoder components
# ---------------------------------------------------------------------------

def _get_clones(module: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


def _get_activation_fn(activation: str):
    """Return an activation function given its name (``"relu"``, ``"gelu"``, ``"glu"``)."""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise ValueError(f"activation must be 'relu', 'gelu', or 'glu', got '{activation}'.")


class TransformerDecoderLayer(nn.Module):
    """Single pre-norm cross-attention + feed-forward decoder layer.

    The first layer skips self-attention (``apply_self_attn=False``) so that
    task tokens only cross-attend to the visual memory in that layer.

    Parameters
    ----------
    d_model:
        Embedding / hidden dimension.
    nhead:
        Number of attention heads.
    dropout:
        Dropout probability (applied after each sub-layer).
    activation:
        Activation function name for the FFN (``"relu"`` or ``"gelu"``).
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)

    @staticmethod
    def _with_pos_embed(tensor: Tensor, pos: Optional[Tensor]) -> Tensor:
        return tensor if pos is None else tensor + pos

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
        apply_self_attn: bool = True,
    ) -> Tensor:
        """Forward pass (pre-norm formulation).

        Parameters
        ----------
        tgt:
            Query tokens, shape ``(B, N_queries, D)``.
        memory:
            Flattened encoder feature map, shape ``(B, H*W, D)``.
        apply_self_attn:
            Whether to apply the self-attention sub-layer.  Disabled for the
            first decoder layer.
        """
        if apply_self_attn:
            tgt2 = self.norm1(tgt)
            q = k = self._with_pos_embed(tgt2, query_pos)
            tgt2, _ = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                                     key_padding_mask=tgt_key_padding_mask)
            tgt = tgt + self.dropout1(tgt2)

        tgt2 = self.norm2(tgt)
        tgt2, _ = self.multihead_attn(
            query=self._with_pos_embed(tgt2, query_pos),
            key=self._with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt


class TransformerDecoder(nn.Module):
    """Stack of :class:`TransformerDecoderLayer` modules.

    Parameters
    ----------
    decoder_layer:
        A single :class:`TransformerDecoderLayer` instance (deep-copied
        ``num_layers`` times).
    num_layers:
        Number of decoder layers.
    return_intermediate:
        If ``True``, return stacked intermediate outputs from each layer
        instead of only the final output.
    """

    def __init__(
        self,
        decoder_layer: TransformerDecoderLayer,
        num_layers: int,
        return_intermediate: bool = False,
    ) -> None:
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(self.layers[-1].d_model)
        self.return_intermediate = return_intermediate

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ) -> Tensor:
        """Run all decoder layers in sequence.

        Parameters
        ----------
        tgt:
            Task-token queries, shape ``(B*T, N_tasks, D)``.
        memory:
            Flattened encoder feature map, shape ``(B*T, H*W, D)``.

        Returns
        -------
        Tensor
            Decoded tokens, shape ``(B*T, N_tasks, D)`` (or stacked
            intermediates if ``return_intermediate=True``).
        """
        output = tgt
        intermediate = []

        for layer_i, layer in enumerate(self.layers):
            output = layer(
                output, memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
                apply_self_attn=(layer_i > 0),
            )
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        output = self.norm(output)
        if self.return_intermediate:
            intermediate[-1] = output
            return torch.stack(intermediate)

        return output


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------

class PositionEmbeddingRandom(nn.Module):
    """Random Fourier feature positional encoding on a 2-D grid.

    Projects (x, y) coordinates to a ``2 * num_pos_feats``-dimensional
    embedding using random Gaussian frequencies (fixed at init, not learned).

    Parameters
    ----------
    num_pos_feats:
        Half the output dimension (output is ``sin`` + ``cos`` concatenated).
    scale:
        Standard deviation of the Gaussian frequency matrix.
    """

    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        scale = scale if (scale is not None and scale > 0.0) else 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: Tensor) -> Tensor:
        """Encode normalised [0, 1]² coordinates to Fourier features."""
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * torch.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> Tensor:
        """Return positional encoding grid of shape ``(2*num_pos_feats, H, W)``.

        Parameters
        ----------
        size:
            ``(H, W)`` spatial dimensions of the feature map.
        """
        h, w = size
        device: Any = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        y_embed = (grid.cumsum(dim=0) - 0.5) / h
        x_embed = (grid.cumsum(dim=1) - 0.5) / w
        return self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1)).permute(2, 0, 1)

    def forward_with_coords(self, coords_input: Tensor, image_size: Tuple[int, int]) -> Tensor:
        """Positionally encode arbitrary (unnormalised) point coordinates.

        Parameters
        ----------
        coords_input:
            Shape ``(B, N, 2)`` in pixel space (x, y).
        image_size:
            ``(H, W)`` used for normalisation.
        """
        coords = coords_input.clone().to(torch.float)
        coords[..., 0] /= image_size[1]
        coords[..., 1] /= image_size[0]
        return self._pe_encoding(coords)


# ---------------------------------------------------------------------------
# MLP heads
# ---------------------------------------------------------------------------

class MLPLayer(nn.Module):
    """Multi-layer perceptron with configurable depth, width, and activation.

    Parameters
    ----------
    in_features:
        Input dimension.
    hidden_dim:
        Hidden layer dimension (same for all hidden layers).
    num_layers:
        Total number of linear layers (including the output layer).
    out_features:
        Output dimension.
    dropout:
        Dropout probability between hidden layers (0 disables dropout).
    activation:
        Activation applied between hidden layers.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_layers: int,
        out_features: int,
        dropout: float = 0.0,
        activation: nn.Module = nn.ReLU(),
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        dims = [in_features] + [hidden_dim] * (num_layers - 1) + [out_features]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout) if dropout else None
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = self.activation(layer(x)) if i < self.num_layers - 1 else layer(x)
            if self.dropout is not None and i < self.num_layers - 1:
                x = self.dropout(x)
        return x


class MLPHead(nn.Module):
    """Task-specific MLP head that handles 2-D, 3-D, and 5-D inputs.

    Flattens the temporal and spatial dimensions before applying
    :class:`MLPLayer`, then restores the shape.

    Parameters
    ----------
    in_features:
        Input feature dimension.
    hidden_dim, num_layers, out_features, dropout, activation:
        Forwarded to :class:`MLPLayer`.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_layers: int,
        out_features: int,
        dropout: float = 0.0,
        activation: nn.Module = nn.ReLU(),
    ) -> None:
        super().__init__()
        self.layer = MLPLayer(
            in_features=in_features,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            out_features=out_features,
            dropout=dropout,
            activation=activation,
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() == 5:
            b, c, t, h, w = x.size()
            x = x.mean((-2, -1))                        # (B, C, T)
            x = rearrange(x, "b c t -> (b t) c")
            x = self.layer(x)
            return rearrange(x, "(b t) f -> b t f", b=b, t=t)
        if x.dim() == 3:
            b, c, t = x.size()
            x = rearrange(x, "b c t -> (b t) c")
            x = self.layer(x)
            return rearrange(x, "(b t) f -> b t f", b=b, t=t)
        if x.dim() == 2:
            return self.layer(x)
        raise ValueError(f"MLPHead expects 2-, 3-, or 5-D input, got {x.dim()}-D.")


# ---------------------------------------------------------------------------
# Face decoder
# ---------------------------------------------------------------------------

class HeadDict:
    """Lightweight container pairing task names with (partial) module constructors.

    Parameters
    ----------
    names:
        Task names, e.g. ``["head_gesture", "blink", ...]``.
    modules:
        Corresponding ``partial`` constructors for each task head.
    """

    def __init__(self, names: List[str], modules: List[partial]) -> None:
        self.heads: Dict[str, partial] = dict(zip(names, modules))


class FaceDecoder(nn.Module):
    """Cross-attention face decoder with one learnable query token per task.

    For each frame (flattened from ``B*T`` inputs), the spatial feature map
    from the encoder is projected to ``transformer_dim`` dimensions and
    positionally encoded.  Each task token then cross-attends to this map and
    is decoded by a task-specific MLP head.

    Parameters
    ----------
    in_features:
        Channel dimension of the encoder feature map.
    transformer_dim:
        Hidden dimension used throughout the transformer and task tokens.
    transformer:
        :class:`TransformerDecoder` instance.
    task_token_names:
        Ordered list of task names (one query token per task).
    task_token_heads:
        Ordered list of ``partial`` constructors for each task's MLP head.
    """

    def __init__(
        self,
        in_features: int,
        transformer_dim: int,
        transformer: nn.Module,
        task_token_names: List[str] = (),
        task_token_heads: List[Type[partial]] = (),
    ) -> None:
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        self.task_token_names = list(task_token_names)
        self.task_token = nn.ModuleDict(
            {name: nn.Embedding(1, transformer_dim) for name in task_token_names}
        )
        self.task_token_id = {name: i for i, name in enumerate(task_token_names)}
        self.task_token_heads = nn.ModuleDict(
            {
                name: head(in_features=transformer_dim)
                for name, head in zip(task_token_names, task_token_heads)
            }
        )
        self.pe_layer = PositionEmbeddingRandom(transformer_dim // 2)
        self.proj = nn.Conv2d(in_features, transformer_dim, kernel_size=1, bias=False)

    def forward(self, image_embeddings: Tensor) -> Dict[str, Tensor]:
        """Decode all task predictions from the encoder feature map.

        Parameters
        ----------
        image_embeddings:
            Encoder output, shape ``(B, D, T, H_d, W_d)``.

        Returns
        -------
        dict
            ``{task_name: tensor}`` where each tensor has shape
            ``(B, T, out_features_for_task)``.
        """
        b, d, t, h_d, w_d = image_embeddings.size()
        img = rearrange(image_embeddings, "b d t h w -> (b t) d h w")
        img = self.proj(img)  # (B*T, transformer_dim, H_d, W_d)

        tokens = torch.cat([self.task_token[k].weight for k in self.task_token], dim=0)
        tokens = tokens.unsqueeze(0).expand(img.size(0), -1, -1)  # (B*T, N_tasks, D)

        _, _, h, w = img.shape
        pos_src = self.pe_layer((h, w)).unsqueeze(0).expand(img.size(0), -1, -1, -1)

        output = self.transformer(
            tgt=tokens,
            memory=rearrange(img, "bt d h w -> bt (h w) d"),
            pos=rearrange(pos_src, "bt d h w -> bt (h w) d"),
        )  # (B*T, N_tasks, D)

        return {
            name: head(output[:, self.task_token_id[name], :]).view(b, t, -1)
            for name, head in self.task_token_heads.items()
        }


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class OmniHead(nn.Module):
    """Unified multi-task head model combining a video encoder and task decoders.

    Parameters
    ----------
    encoder:
        Video encoder (e.g. :class:`Swin3D`).  Must expose an
        ``output_features`` attribute giving the channel count of its output.
    head_dict:
        :class:`HeadDict` whose ``partial`` constructors are instantiated
        with ``in_features=encoder.output_features``.
    additional_heads:
        Optional list of post-decoder modules (e.g. :class:`FlameHead`) that
        receive the full prediction dict and augment it with extra outputs.
    """

    def __init__(
        self,
        encoder: nn.Module,
        head_dict: HeadDict,
        additional_heads: Optional[List[nn.Module]] = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.ModuleDict(
            {name: module(in_features=self.encoder.output_features)
             for name, module in head_dict.heads.items()}
        )
        self.additional_heads = nn.ModuleList(additional_heads) if additional_heads else []

    def freeze_encoder(self) -> None:
        """Freeze all encoder parameters (no gradient updates)."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def freeze_decoder(self, mode: Optional[str] = None, names: List[str] = ()) -> None:
        """Selectively freeze decoder parameters.

        Parameters
        ----------
        mode:
            ``"PT"``
                Prompt-tuning: only the task tokens for *names* are trainable.
            ``"PTMLP"``
                Prompt-tuning + MLP heads: task tokens and MLP heads for *names*
                are trainable; everything else is frozen.
            ``"DFT"``
                Decoder fine-tuning: everything trainable except tokens **not**
                in *names*.
        names:
            Task names used for filtering when ``mode`` is set.
        """
        if mode == "PT":
            for param in self.decoder.parameters():
                param.requires_grad = False
            for name, param in self.decoder.facedecoder.task_token.named_parameters():
                if any(n in name for n in names):
                    param.requires_grad = True

        elif mode == "PTMLP":
            for param in self.decoder.parameters():
                param.requires_grad = False
            for name, param in self.decoder.facedecoder.task_token.named_parameters():
                if any(n in name for n in names):
                    param.requires_grad = True
            for name, param in self.decoder.facedecoder.task_token_heads.named_parameters():
                if any(n in name for n in names):
                    param.requires_grad = True

        elif mode == "DFT":
            for param in self.decoder.parameters():
                param.requires_grad = True
            for name, param in self.decoder.facedecoder.task_token.named_parameters():
                if not any(n in name for n in names):
                    param.requires_grad = False

        else:
            raise ValueError(f"Unknown freeze mode: '{mode}'. Choose 'PT', 'PTMLP', or 'DFT'.")

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        """Run the full encoder → decoder → additional-heads pipeline.

        Parameters
        ----------
        x:
            Input video clips, shape ``(B, T, C, H, W)``.

        Returns
        -------
        dict
            Per-task prediction tensors, each of shape ``(B, T, out_dim)``.
            Intermediate FLAME parameter keys are removed from the output.
        """
        b, t_in, c, h, w = x.size()

        features = self.encoder(x)  # (B, D, T_out, H_out, W_out)

        # Upsample temporal dim back to T_in when the encoder subsamples time.
        if t_in != 1 and t_in != features.size(2):
            features = F.interpolate(
                features,
                size=(t_in, features.size(3), features.size(4)),
                mode="trilinear",
                align_corners=True,
            )

        predictions: Dict[str, Tensor] = {}
        for name, module in self.decoder.items():
            out = module(features)
            if isinstance(out, dict):
                predictions.update(out)
            else:
                predictions[name] = out

        for head in self.additional_heads:
            predictions.update(head(predictions))

        # Remove raw FLAME parameters — downstream code only needs the
        # decoded outputs produced by FlameHead.
        _flame_keys = {
            "flame_shape", "flame_expression", "flame_jaw",
            "flame_rotation", "flame_translation", "flame_scale",
        }
        for key in _flame_keys:
            predictions.pop(key, None)

        return predictions


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def _build_finetune_model() -> OmniHead:
    """Construct the inference OmniHead architecture."""
    return OmniHead(
        encoder=Swin3D(name="omnivore_swinT"),
        additional_heads=None,
        head_dict=HeadDict(
            names=["facedecoder"],
            modules=[
                partial(FaceDecoder,
                        transformer_dim=256,
                        transformer=TransformerDecoder(
                            decoder_layer=TransformerDecoderLayer(d_model=256, nhead=8),
                            num_layers=2,
                        ),
                        task_token_names=[
                            "head_gesture", "blink", "saccade",
                            "expression", "action_unit", "valence_arousal", "gaze",
                        ],
                        task_token_heads=[
                            partial(MLPHead, hidden_dim=256, num_layers=2, out_features=6),   # head gesture
                            partial(MLPHead, hidden_dim=256, num_layers=2, out_features=2),   # blink
                            partial(MLPHead, hidden_dim=256, num_layers=2, out_features=2),   # saccade
                            partial(MLPHead, hidden_dim=256, num_layers=2, out_features=8),   # expression
                            partial(MLPHead, hidden_dim=256, num_layers=2, out_features=12),  # action unit
                            partial(MLPHead, hidden_dim=256, num_layers=2, out_features=2),   # valence/arousal
                            partial(MLPHead, hidden_dim=256, num_layers=2, out_features=3),   # gaze
                        ]),
            ],
        ),
    )


def create_model_finetune(checkpoint_path: str) -> OmniHead:
    """Build and load the fine-tuned OmniHead inference model.

    The model predicts seven facial behaviour streams:
    head gesture (6), blink (2), saccade (2), facial expression (8),
    action units (12), valence/arousal (2), and gaze direction (3).

    Parameters
    ----------
    checkpoint_path:
        Path to the ``.pt`` file produced by the fine-tuning stage
        (typically ``checkpoints/omnihead_finetuned.pt``).

    Returns
    -------
    OmniHead
        Model in evaluation mode with fine-tuned weights loaded.
    """
    model = _build_finetune_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Total parameters: {n_params / 1e6:.2f}M")

    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # Checkpoints saved with Omnivore's RGB-D wrapper contain unused depth_patch_embed keys.
    weights = {
        k: v for k, v in weights.items()
        if not k.startswith("encoder.encoder.depth_patch_embed.")
    }
    model.load_state_dict(weights, strict=True)
    model.eval()
    print(f"[INFO] Loaded fine-tuned weights from '{checkpoint_path}'.")
    return model


# ---------------------------------------------------------------------------
# Feature hook registration
# ---------------------------------------------------------------------------

def register_feature_hooks(
    model: OmniHead,
    window_size: int = 16,
) -> Tuple[Dict[str, Tensor], List]:
    """Attach forward hooks to collect intermediate features during inference.

    Two hooks are registered:

    * **feature_map** — the projected spatial features after ``FaceDecoder.proj``,
      average-pooled over H and W.  Shape: ``(B, T, D)``.
    * **token_<task>** — the decoded embedding for each task token after the
      transformer.  Shape: ``(B, T, D)`` per task.

    Parameters
    ----------
    model:
        A :class:`OmniHead` instance whose decoder is a ``FaceDecoder``.
    window_size:
        Number of temporal frames per clip (used to reshape the flattened
        ``B*T`` batch dimension back to ``(B, T)``).  Must match the value
        used during inference (default 16).

    Returns
    -------
    collected_outputs : dict
        Mutable dict populated in-place by the hooks on each forward pass.
        Keys: ``"feature_map"`` and ``"token_<task_name>"`` for each task.
    handles : list
        Hook handles.  Call ``h.remove()`` for each handle to deregister the
        hooks after inference is complete.

    Example
    -------
    >>> collected, handles = register_feature_hooks(model, window_size=16)
    >>> with torch.no_grad():
    ...     pred = model(clip)
    ...     pred.update(collected)
    >>> for h in handles:
    ...     h.remove()
    """
    collected_outputs: Dict[str, Tensor] = {}

    def hook_feature_map(module, input, output):
        b_t, d, h, w = output.shape
        # Reshape (B*T, D, H, W) → (B, T, D) via spatial average-pooling.
        collected_outputs["feature_map"] = (
            output.detach()
            .reshape(-1, window_size, d, h, w)
            .mean(dim=(-2, -1))
        )

    def hook_task_token(module, input, output):
        tasks = model.decoder.facedecoder.task_token_names
        n_tasks = len(tasks)
        # output shape: (B*T, N_tasks, D)
        out = output.detach().reshape(-1, window_size, n_tasks, output.shape[-1])
        for i, task_name in enumerate(tasks):
            collected_outputs[f"token_{task_name}"] = out[:, :, i]  # (B, T, D)

    handles = [
        model.decoder.facedecoder.proj.register_forward_hook(hook_feature_map),
        model.decoder.facedecoder.transformer.register_forward_hook(hook_task_token),
    ]

    return collected_outputs, handles
