"""Top-k value selection within per-row [start, end) windows."""
import torch


def topk_select(index_score, starts, ends, topk=1024):
    s_kv = index_score.shape[2]
    positions = torch.arange(s_kv, device=index_score.device)[None, None, :, None]
    valid = (positions >= starts[:, :, None, None]) & (positions < ends[:, :, None, None])
    masked = index_score.masked_fill(~valid, -float("inf"))
    indexes = torch.topk(masked, int(topk), dim=2).indices
    in_window = valid.expand_as(index_score).gather(2, indexes)
    indexes = torch.where(in_window, indexes, s_kv)
    return indexes.permute(0, 1, 3, 2).to(torch.int32).contiguous()
