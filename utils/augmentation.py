"""Shared image augmentation for training batches only."""
import torch


def training_inputs(x, args):
    if x.ndim != 4:
        return x
    p = getattr(args, 'crop_padding', 0)
    if p:
        n, c, h, w = x.shape
        offsets = torch.randint(2*p+1, (2,n,1,1), device=x.device)
        rows = offsets[0] + torch.arange(h, device=x.device)[None,:,None]
        cols = offsets[1] + torch.arange(w, device=x.device)
        padded = torch.nn.functional.pad(x, (p,p,p,p), mode='reflect')
        x = padded.permute(0,2,3,1)[torch.arange(n, device=x.device)[:,None,None],
                                    rows, cols].permute(0,3,1,2)
    if not getattr(args, 'flip', True):
        return x
    mask = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
    return torch.where(mask, x.flip(-1), x)
