import torch.nn.functional as F


def class_balanced_focal_loss(logits, targets, alpha, gamma):
    log_probs = F.log_softmax(logits, dim=-1)
    log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    pt = log_pt.exp()
    alpha_t = alpha[targets]
    loss = -alpha_t * (1.0 - pt) ** gamma * log_pt
    return loss.sum() / alpha_t.sum()
