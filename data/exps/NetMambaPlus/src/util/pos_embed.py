import numpy as np

import torch

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid = np.arange(grid_size**2, dtype=np.float32)
    #print(grid.shape)

    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

def interpolate_pos_embed(model, checkpoint_model):
    """Interpolate positional embeddings for 1-D NetMamba+ size/IAT streams.

    The byte branch is tied to the released fixed 10-packet byte representation
    and is kept bit-identical. Only the two variable-length size/IAT token groups
    are resized. The generic square-grid interpolation remains as a fallback for
    the original image-based models.
    """
    if 'pos_embed' not in checkpoint_model:
        return
    pos_embed_checkpoint = checkpoint_model['pos_embed']

    if all(hasattr(model, name) for name in (
        'num_size_patches', 'num_iat_patches', 'num_byte_patches'
    )):
        target_size = int(model.num_size_patches)
        target_iat = int(model.num_iat_patches)
        if target_size != target_iat:
            raise ValueError("NetMamba+ size and IAT sequence lengths must match")
        num_byte_patches = int(model.num_byte_patches)
        extra_len = num_byte_patches + 3
        seq_tokens = int(pos_embed_checkpoint.shape[1]) - extra_len
        if seq_tokens <= 0 or seq_tokens % 2:
            raise ValueError(
                f"Invalid NetMamba+ checkpoint pos_embed shape: {tuple(pos_embed_checkpoint.shape)}"
            )
        source_size = seq_tokens // 2
        if source_size == target_size:
            return
        size = pos_embed_checkpoint[:, :source_size]
        size_cls = pos_embed_checkpoint[:, source_size:source_size + 1]
        iat_start = source_size + 1
        iat = pos_embed_checkpoint[:, iat_start:iat_start + source_size]
        iat_cls = pos_embed_checkpoint[:, iat_start + source_size:iat_start + source_size + 1]
        byte = pos_embed_checkpoint[:, iat_start + source_size + 1:]
        if byte.shape[1] != num_byte_patches + 1:
            raise ValueError("Unexpected NetMamba+ byte positional token layout")

        def resize(tokens):
            return torch.nn.functional.interpolate(
                tokens.transpose(1, 2), size=target_size,
                mode='linear', align_corners=False
            ).transpose(1, 2)

        checkpoint_model['pos_embed'] = torch.cat(
            (resize(size), size_cls, resize(iat), iat_cls, byte), dim=1
        )
        if checkpoint_model['pos_embed'].shape != model.pos_embed.shape:
            raise RuntimeError(
                "NetMamba+ positional embedding interpolation produced an unexpected shape: "
                f"{tuple(checkpoint_model['pos_embed'].shape)} != {tuple(model.pos_embed.shape)}"
            )
        return

    embedding_size = pos_embed_checkpoint.shape[-1]
    num_patches = model.num_patches
    num_extra_tokens = model.pos_embed.shape[-2] - num_patches
    orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
    new_size = int(num_patches ** 0.5)
    if orig_size != new_size:
        extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
        pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
        pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
        pos_tokens = torch.nn.functional.interpolate(
            pos_tokens, size=(new_size, new_size), mode='bicubic', align_corners=False
        )
        pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
        checkpoint_model['pos_embed'] = torch.cat((extra_tokens, pos_tokens), dim=1)
