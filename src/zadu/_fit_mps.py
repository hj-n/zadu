"""Two-dimensional Metal fits for Procrustes and non-metric stress."""

from functools import lru_cache, partial

import numpy as np

from . import _training_mps

_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// QR followed by the polar factor of the 2 x 2 upper triangle.
// Small or ill-conditioned cross-products use the original SVD.
kernel void polar(device const float2 *y,device const float *x,
                  device const float *unit,device const long *ids,
                  device const float *energy,device float2 *contrib,
                  device float *losses,constant uint &n,constant uint &k,
                  constant uint &d,uint i [[thread_position_in_grid]]) {
    float2 patch[32],basis[32];
    float2 anchor=y[ids[i*k]],mean=0;
    for (uint j=0;j<k;j++) {
        patch[j]=(y[ids[i*k+j]]-anchor)/unit[i];
        mean+=patch[j];
    }
    mean/=float(k);
    for (uint j=0;j<k;j++) patch[j]-=mean;
    float xx=0,xy=0,yy=0;
    for (uint l=0;l<d;l++) {
        float2 h=0;
        for (uint j=0;j<k;j++) h+=x[(i*k+j)*d+l]*patch[j];
        basis[l]=h;
        xx+=h.x*h.x;
        xy+=h.x*h.y;
        yy+=h.y*h.y;
    }
    float a=sqrt(xx), b=xy/a, cc=0;
    for (uint l=0;l<d;l++) {
        basis[l].x/=a;
        basis[l].y-=b*basis[l].x;
        cc+=basis[l].y*basis[l].y;
    }
    float c=sqrt(cc);
    float2 rot=normalize(float2(a+c,b));
    for (uint l=0;l<d;l++) {
        float2 q=basis[l];
        basis[l]=q.x*rot+(q.y/c)*float2(-rot.y,rot.x);
    }
    float error=0;
    float2 correction=0;
    for (uint j=0;j<k;j++) {
        float2 g=patch[j];
        for (uint l=0;l<d;l++) {
            float u=x[(i*k+j)*d+l];
            float residual=u-dot(basis[l],patch[j]);
            error+=residual*residual;
            g-=u*basis[l];
        }
        correction+=g;
        contrib[i*k+j]=g;
    }
    bool bad=!(a*c>1e-3f*(xx+yy)) || !(xx+yy>1e-20f);
    for (uint j=0;j<k;j++) {
        float2 g=(contrib[i*k+j]-correction/float(k))*(2.f/(n*energy[i]*unit[i]));
        bad |= any((as_type<uint2>(g)&0x7f800000u)==0x7f800000u);
        contrib[i*k+j]=g;
    }
    losses[i]=bad ? -INFINITY : error/(n*energy[i]);
}

kernel void gather_patch(device const int *order,device const int *offsets,
                         device const float2 *contrib,device float2 *grad,
                         device float *losses,uint idx [[thread_position_in_grid]]) {
    uint i=idx/32,lane=idx%32;
    float2 g=0;
    for (int j=offsets[i]+lane;j<offsets[i+1];j+=32) g+=contrib[order[j]];
    g=simd_sum(g);
    if (!lane) {
        grad[i]=g;
        if (any((as_type<uint2>(g)&0x7f800000u)==0x7f800000u)) losses[i]=-INFINITY;
    }
}

inline uint pair_id(uint i,uint j,uint n) {
    uint a=min(i,j);
    return a*(2*n-a-1)/2+max(i,j)-a-1;
}

// The original ordering and its isotonic projection stay on the host.
// Stream projected lengths and the envelope derivative without index grids.
kernel void lengths(device const float2 *y,device float *v,
                    constant uint &n,constant float &scale,
                    uint idx [[thread_position_in_grid]]) {
    uint i=idx/32,lane=idx%32;
    for (uint j=i+1+lane;j<n;j+=32) {
        float2 d=(y[i]-y[j])*scale;
        float s=max(abs(d.x),abs(d.y));
        v[pair_id(i,j,n)]=s>0 ? length(d/s)*s:0.f;
    }
}

kernel void fit_grad(device const float2 *y,device const float *v,
                     device const float *fit,device const float *energy,
                     device const float *loss,device float2 *grad,
                     constant uint &n,constant float &scale,
                     uint idx [[thread_position_in_grid]]) {
    uint i=idx/32,lane=idx%32;
    float2 g=0;
    for (uint j=lane;j<n;j+=32) {
        if (i==j) continue;
        uint p=pair_id(i,j,n);
        float r=v[p];
        if (r>0) g+=((r-fit[p])-(*loss)*r)*(((y[i]-y[j])*scale)/r);
    }
    g=simd_sum(g);
    if (!lane) grad[i]=g*(2.f*scale/ *energy);
}
"""


@lru_cache(maxsize=1)
def _library():
    import torch

    if _training_mps._library() is None:
        return None
    try:
        return torch.mps.compile_shader(_SOURCE)
    except RuntimeError:
        return None


def _patches(y, grad, losses, inputs):
    x, unit, ids, energy, order, offsets = inputs
    n, k, d = x.shape
    contrib = y.new_empty((n * k, 2))
    lib = _library()
    lib.polar(y, x, unit, ids, energy, contrib, losses, n, k, d, threads=n)
    lib.gather_patch(
        order, offsets, contrib, grad, losses, threads=n * 32, group_size=32
    )


def procrustes(runner, y, native):
    import torch

    from ._cadi_loss import _incidence
    from ._proc_loss import _target, proc_loss
    from ._profile_mps import Profile

    reference = partial(proc_loss, runner)
    k = runner._metrics[0].params["k"]
    if (
        not native
        or not 3 <= k <= 32
        or runner.orig.shape[1] < 2
        or runner.orig.dtype.kind not in "biuf"
        or _library() is None
    ):
        return Profile(reference, None, ())
    target = _target(runner, y)
    cache = getattr(runner, "_metal_proc_target", None)
    if cache is None or cache[0] is not target:
        indices = runner._resource_cache.arguments_for(
            runner._execution_plan.metric_plans[0]
        )["knn_info"]
        order, offsets = _incidence(
            np.ascontiguousarray(indices, dtype=np.int64).ravel(), len(y)
        )
        with torch.inference_mode(False), torch.no_grad():
            cache = target, tuple(
                y.new_tensor(a, dtype=torch.int32) for a in (order, offsets)
            )
        runner._metal_proc_target = cache
    return Profile(reference, _patches, (*target, *cache[1]))


def stress(runner, emb, unit):
    import torch

    from ._nm_stress_loss import _checked_order, _fit_levels, nm_stress_loss
    from ._pair_cpu import attach

    reference = partial(nm_stress_loss, runner, unit=unit)
    if (
        runner._metrics[0].params["ties"] == "primary"
        or _library() is None
        or not 1e-8 <= unit <= 1e8
    ):
        return reference(emb)
    order = _checked_order(runner)
    n = len(emb)
    y = emb.detach()
    v = y.new_empty(n * (n - 1) // 2)
    lib = _library()
    lib.lengths(y, v, n, 1.0 / unit, threads=n * 32, group_size=32)
    fit = _fit_levels(runner, order, v)
    residual = v - fit
    energy = torch.dot(v, v)
    loss = torch.dot(residual, residual) / energy
    grad = y.new_empty(y.shape)
    lib.fit_grad(
        y, v, fit, energy, loss, grad, n, 1.0 / unit, threads=n * 32, group_size=32
    )
    if not torch.isfinite(grad).all() or not 1e-8 < loss.item() <= 1.0:
        return reference(emb)
    return attach(emb, loss, grad, reference)
