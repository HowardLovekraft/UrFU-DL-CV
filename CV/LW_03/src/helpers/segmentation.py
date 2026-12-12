import torch
    

def iou_score(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    output = torch.squeeze(output, dim=1)
    tp, fp, fn, tn = smp.metrics.get_stats(output.long(), target.long(), mode='binary', threshold=0.5)
    iou_score = smp.metrics.iou_score(tp, fp, fn, tn, reduction="macro")
    return iou_score