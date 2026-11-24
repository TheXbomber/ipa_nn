"""Port masks shared by teacher training, distillation and routing evaluation.

The per-hop IPA features start with the 8 interface states and the normalized
ingress port index, so the ports the router may use are recoverable from
`student_x` alone.
"""

import torch


def router_port_mask(student_x: torch.Tensor, num_ports: int = 8) -> torch.Tensor:
    """Boolean [N, num_ports] mask of the ports the router may choose.

    A port is usable when its link is up. The ingress port is excluded only
    when at least one other forward port is up, matching the masking applied
    by the routing walk. This is the mask to use for accuracy and routing.

    The walk also masks non-destination ground-station neighbours; the 42
    per-hop features carry no node type, so that rule is not representable
    here. Satellite-to-satellite hops have no GS neighbour, so it does not
    affect those datasets.
    """
    up = student_x[:, :num_ports] != 0
    ingress_idx = (student_x[:, num_ports] * (num_ports + 1)).round().long() - 1
    rows = torch.arange(student_x.size(0), device=student_x.device)
    exclude = (ingress_idx >= 0) & (ingress_idx < num_ports) & (up.sum(dim=-1) > 1)
    mask = up.clone()
    mask[rows[exclude], ingress_idx[exclude]] = False
    return mask


def loss_port_mask(student_x: torch.Tensor, y: torch.Tensor, num_ports: int = 8) -> torch.Tensor:
    """Router mask with the label port forced open, for losses only.

    The Local Oracle contains hops whose label is the ingress port, which the
    router mask removes. Forcing the label open keeps those rows out of an
    all-masked softmax. Do not use this mask for accuracy: it would credit a
    port the router cannot select.
    """
    mask = router_port_mask(student_x, num_ports)
    rows = torch.arange(mask.size(0), device=mask.device)
    mask[rows, y] = True
    return mask
