"""Debiased semantic Sinkhorn divergence with a checked envelope gradient."""
import torch

def sinkhorn_divergence(p,q,cost,epsilon=.2,iterations=60):
    """Return per-object divergence and marginal residual.

    Inputs are unit-mass positive distributions and a fixed symmetric class
    cost. Dual solves are detached; the envelope gradient is valid to the
    precision of the reported marginal convergence. This avoids retaining
    every Sinkhorn iteration in the detector's backward graph.
    """
    if epsilon<=0 or iterations<1:raise ValueError('Invalid Sinkhorn solver settings.')
    p=p.float();q=q.float();cost=cost.float()
    if cost.ndim==2:cost=cost.expand(len(p),-1,-1)
    with torch.no_grad():
        a=torch.stack([p.detach(),p.detach(),q.detach()]).clamp_min(1e-8)
        b=torch.stack([q.detach(),p.detach(),q.detach()]).clamp_min(1e-8)
        a=a/a.sum(-1,keepdim=True);b=b/b.sum(-1,keepdim=True)
        la,lb=a.log(),b.log();kernel=-cost[None]/epsilon
        u=torch.zeros_like(la);v=torch.zeros_like(lb)
        for _ in range(iterations):
            u=la-torch.logsumexp(kernel+v[...,None,:],dim=-1)
            v=lb-torch.logsumexp(kernel+u[...,:,None],dim=-2)
        coupling=(kernel+u[...,:,None]+v[...,None,:]).exp()
        residual=torch.maximum((coupling.sum(-1)-a).abs().amax((0,2)),
                               (coupling.sum(-2)-b).abs().amax((0,2)))
        values=epsilon*((a*u).sum(-1)+(b*v).sum(-1))
        value=values[0]-.5*values[1]-.5*values[2]
        derivative=epsilon*(u[0]-.5*(u[1]+v[1]))
        derivative=derivative-derivative.mean(-1,keepdim=True)
    surrogate=(p*derivative).sum(-1)
    return value+surrogate-surrogate.detach(),residual
