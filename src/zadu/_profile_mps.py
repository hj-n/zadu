"""Metal reductions for two-dimensional density and fixed-label losses."""

import math
from functools import lru_cache, partial
from typing import NamedTuple

import numpy as np

from . import _training_mps

_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline bool bad2(float2 v) {
    return any((as_type<uint2>(v)&0x7f800000u)==0x7f800000u);
}

// TopoAE DTM. Revisit distances rather than keeping n x n tensors.
// Each unordered pair enters the diameter search exactly once.
kernel void farthest(device const float2 *y, device float *rows,
                     constant uint &n, uint idx [[thread_position_in_grid]]) {
    uint i=idx/32, lane=idx%32;
    float high=0.f;
    for (uint j=i+1+lane;j<n;j+=32) {
        float2 delta=y[i]-y[j];
        high=max(high,dot(delta,delta));
    }
    high=simd_max(high);
    if (!lane) rows[i]=high;
}

kernel void diameter(device const float *rows,device float *out,
                     constant uint &n, uint lane [[thread_index_in_simdgroup]]) {
    float high=0.f;
    for (uint i=lane;i<n;i+=32) high=max(high,rows[i]);
    high=simd_max(high);
    if (!lane) *out=high;
}

kernel void density(device const float2 *y,device const float *d2,
                    device float4 *rows,constant uint &n,constant float &sigma,
                    uint idx [[thread_position_in_grid]]) {
    uint i=idx/32,lane=idx%32;
    float4 sums=0;
    for (uint j=lane;j<n;j+=32) {
        float2 delta=y[i]-y[j];
        float sq=dot(delta,delta);
        float e=(sq/ *d2)/sigma;
        float w=exp(-e);
        sums+=float4(w,w*e,float(j>i && sq>=*d2*(1.f-2e-6f)),0.f);
    }
    sums=simd_sum(sums);
    if (!lane) rows[i]=sums;
}

// For q = rows/Z the upstream derivative is (sign(q-p)-dot(q,sign))/Z.
// The scale derivative comes from differentiating the squared diameter.
kernel void shares(device const float4 *rows, device const float *p,
                   device float *weights, device float2 *output,
                   constant uint &n, uint lane [[thread_index_in_simdgroup]]) {
    float3 totals=0;
    for (uint j=lane;j<n;j+=32) totals+=rows[j].xyz;
    totals=simd_sum(totals);
    float4 s=0;
    for (uint j=lane;j<n;j+=32) {
        float q=rows[j].x/totals.x, diff=q-p[j];
        float a=sign(diff);
        s+=float4(abs(diff),a*q,a*rows[j].y,float(abs(diff)<=4e-6f*(q+p[j])));
    }
    s=simd_sum(s);
    for (uint j=lane;j<n;j+=32)
        weights[j]=(sign(rows[j].x/totals.x-p[j])-s.y)/totals.x;
    // Defer near-equal shares and ambiguous maxima to the checked graph.
    if (!lane) *output=float2((s.w>0 || totals.z!=1) ? -INFINITY : s.x,
                              (s.z-s.y*totals.y)/totals.x);
}

kernel void density_grad(device const float2 *y,device const float *d2,
                         device const float *weights,device const float2 *stats,
                         device float2 *grad, device float *losses,
                         constant uint &n,constant float &sigma,
                         uint idx [[thread_position_in_grid]]) {
    uint i=idx/32,lane=idx%32;
    float2 g=0;
    for (uint j=lane;j<n;j+=32) {
        float2 delta=y[i]-y[j];
        float sq=dot(delta,delta);
        float weight=-(weights[i]+weights[j])*exp(-(sq/ *d2)/sigma)/sigma;
        if (sq==*d2) weight+=stats->y;
        g+=delta*weight;
    }
    g=simd_sum(g)*(2.f/ *d2);
    if (!lane) {
        grad[i]=g;
        losses[i]=bad2(g) ? -INFINITY : (i==0 ? stats->x:0.f);
    }
}

// One SIMD group per observation. The sorted membership list keeps
// each class contiguous without reordering coordinates or dropping ties.
kernel void silhouette(device const float2 *y,device const int *ids,
                       device const int *order,device const int *offsets,
                       device float4 *coeff,device float *losses,
                       constant uint &n,constant uint &groups,
                       uint idx [[thread_position_in_grid]]) {
    uint i=idx/32,lane=idx%32;
    int own=ids[i],rival=0, size=offsets[own+1]-offsets[own];
    float a=0, b=INFINITY, next=INFINITY;
    bool unsafe=false;
    if (size>1) {
        for (int c=0;c<int(groups);c++) {
            float sum=0;
            for (int t=offsets[c]+lane;t<offsets[c+1];t+=32) {
                float2 d=y[i]-y[order[t]];
                float sq=dot(d,d);
                unsafe |= sq<1e-30f && any(d!=0.f);
                sum+=sqrt(sq);
            }
            float mean=simd_sum(sum)/(offsets[c+1]-offsets[c]-int(c==own));
            if (c==own) a=mean;
            else if (mean<b) { next=b; b=mean; rival=c; }
            else next=min(next,mean);
        }
    }
    unsafe=simd_any(unsafe);
    if (!lane) {
        float4 w=float4(0,0,-1,0);
        float loss=1.f;
        if (size>1 && max(a,b)>0.f) {
            float den=max(a,b);
            // d(1-s)/da=b/den² and d(1-s)/db=-a/den² on either side.
            w=float4((b/den)/den/(size-1),-(a/den)/den/(offsets[rival+1]-offsets[rival]),rival,0);
            loss=1.f-(b-a)/den;
            unsafe |= groups>2 && next-b<=4e-6f*next;
        }
        coeff[i]=w;
        losses[i]=unsafe ? -INFINITY:loss/n;
    }
}

kernel void silhouette_grad(device const float2 *y,device const int *ids,
                            device const float4 *coeff,device float2 *grad,
                            device float *losses,constant uint &n,
                            uint idx [[thread_position_in_grid]]) {
    uint i=idx/32,lane=idx%32;
    float2 g=0;
    for (uint j=lane;j<n;j+=32) {
        float4 a=coeff[i],b=coeff[j];
        float w=ids[i]==ids[j] ? a.x+b.x :
            (ids[j]==int(a.z) ? a.y:0.f)+(ids[i]==int(b.z) ? b.y:0.f);
        float2 d=y[i]-y[j];
        float r=length(d);
        if (r>0.f) g+=w*(d/r);
    }
    g=simd_sum(g)/n;
    if (!lane) {
        grad[i]=g;
        if (bad2(g)) losses[i]=-INFINITY;
    }
}

// DSC. Work relative to y[0] and sum offsets from one class member,
// so a large common translation does not erase the within-class spread.
// The final SIMD group computes the global scatter independently.
kernel void centers(device const float2 *y,device const int *order,
                    device const int *offsets,device float2 *means,
                    device float4 *stats,constant uint &n,constant uint &groups,
                    uint idx [[thread_position_in_grid]]) {
    uint c=idx/32,lane=idx%32;
    if (c==groups) {
        float2 grand=0;
        for (uint j=lane;j<n;j+=32) grand+=y[j]-y[0];
        grand=simd_sum(grand)/n;
        float s=0;
        for (uint j=lane;j<n;j+=32) {
            float2 d=(y[j]-y[0])-grand;
            s+=dot(d,d);
        }
        s=simd_sum(s);
        if (!lane) *stats=float4(grand,s/n,0);
        return;
    }
    float2 anchor=y[order[offsets[c]]],sum=0;
    for (int t=offsets[c]+lane;t<offsets[c+1];t+=32)
        sum+=y[order[t]]-anchor;
    sum=simd_sum(sum);
    if (!lane) means[c]=(anchor-y[0])+sum/(offsets[c+1]-offsets[c]);
}

kernel void margins(device const float2 *y,device const int *ids,
                    device const float2 *means,device const float4 *stats,
                    device float4 *rows,device float *losses,
                    constant uint &n,constant uint &groups,constant float &tau,
                    uint i [[thread_position_in_grid]]) {
    float2 x=y[i]-y[0],d=x-means[ids[i]];
    float a=dot(d,d),b=INFINITY,next=INFINITY;
    int rival=0;
    for (int c=0;c<int(groups);c++) {
        if (c==ids[i]) continue;
        float2 u=x-means[c];
        float r=dot(u,u);
        if (r<b) { next=b; b=r; rival=c; }
        else next=min(next,r);
    }
    float diff=(a-b)/stats->z;
    float p=1.f/(1.f+exp(-diff/tau));
    float h=(p*(1.f-p)/n/tau)/stats->z;
    rows[i]=float4(h,rival,h*diff,0);
    bool unsafe=!(stats->z>1e-25f) || (groups>2 && next-b<=8e-6f*(stats->z+next));
    losses[i]=unsafe ? -INFINITY:p/n;
}

// Sum the center derivatives once per class. Divide by the population
// because each member shifts its center by 1/count.
kernel void center_grad(device const float2 *y,device const int *ids,
                        device const int *offsets,device const float2 *means,
                        device const float4 *rows,device float2 *change,device float4 *stats,
                        constant uint &n,uint idx [[thread_position_in_grid]]) {
    uint c=idx/32,lane=idx%32;
    float3 sum=0;
    for (uint j=lane;j<n;j+=32) {
        float4 row=rows[j];
        float sign=float(int(row.y)==int(c))-float(ids[j]==int(c));
        sum+=float3((y[j]-y[0]-means[c])*(sign*row.x),row.z);
    }
    sum=simd_sum(sum);
    if (!lane) {
        change[c]=sum.xy/(offsets[c+1]-offsets[c]);
        if (!c) stats->w=sum.z/n;
    }
}

kernel void dsc_grad(device const float2 *y,device const int *ids,
                     device const float2 *means,device const float4 *rows,
                     device const float2 *change,device const float4 *stats,
                     device float2 *grad,device float *losses,
                     uint i [[thread_position_in_grid]]) {
    float4 r=rows[i];
    int own=ids[i];
    float2 g=2.f*(r.x*(means[int(r.y)]-means[own])+change[own]
                  -stats->w*(y[i]-y[0]-stats->xy));
    grad[i]=g;
    if (bad2(g)) losses[i]=-INFINITY;
}

// CADI computes each triplet once, then gathers the three contributions
// in fixed index order. No atomics and no resampling in backward.
kernel void angles(device const float2 *y,device const long *ids,
                   device const float *target,device float2 *contrib,
                   device float *terms,constant uint &m,constant float &divisor,
                   uint t [[thread_position_in_grid]]) {
    float2 x=y[ids[t]];
    float2 u=y[ids[t+m]]-x,v=y[ids[t+2*m]]-x;
    float a=length(u),b=length(v);
    u/=a;
    v/=b;
    float cosine=clamp(dot(u,v),-1.f,1.f);
    float residual=cosine-target[t];
    float scale=2.f*residual/(m*divisor);
    float2 left=(v-cosine*u)*(scale/a),right=(u-cosine*v)*(scale/b);
    contrib[t]=-(left+right);
    contrib[t+m]=left;
    contrib[t+2*m]=right;
    terms[t]=(min(a,b)<1e-14f || bad2(left) || bad2(right)) ?
             -INFINITY : residual*residual/(m*divisor);
}

kernel void gather_angles(device const int *order,device const int *offsets,
                          device const float2 *contrib,device const float *terms,
                          device float2 *grad,device float *losses,constant uint &n,
                          constant uint &m,uint idx [[thread_position_in_grid]]) {
    uint i=idx/32,lane=idx%32;
    float2 g=0;
    for (int j=offsets[i]+lane;j<offsets[i+1];j+=32) g+=contrib[order[j]];
    float loss=0;
    for (uint j=idx;j<m;j+=32*n) loss+=terms[j];
    g=simd_sum(g);
    loss=simd_sum(loss);
    if (!lane) {
        grad[i]=g;
        losses[i]=bad2(g) ? -INFINITY:loss;
    }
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


def supports(metric, params):
    return (
        metric in ("cadi", "dsc", "proc")
        or (metric == "ivm" and params["measure"] == "silhouette")
        or (metric == "dtm" and params["method"] == "topoae")
    )


def _density(y, grad, losses, inputs):
    p, sigma = inputs
    n = len(y)
    lib = _library()
    d2 = y.new_empty(())
    rows = y.new_empty((n, 4))
    weights = y.new_empty(n)
    stats = y.new_empty(2)
    lib.farthest(y, losses, n, threads=n * 32, group_size=32)
    lib.diameter(losses, d2, n, threads=32, group_size=32)
    lib.density(y, d2, rows, n, sigma, threads=n * 32, group_size=32)
    lib.shares(rows, p, weights, stats, n, threads=32, group_size=32)
    lib.density_grad(
        y, d2, weights, stats, grad, losses, n, sigma, threads=n * 32, group_size=32
    )


def _silhouette(y, grad, losses, inputs):
    ids, order, offsets = inputs
    n = len(y)
    lib = _library()
    coeff = y.new_empty((n, 4))
    lib.silhouette(
        y,
        ids,
        order,
        offsets,
        coeff,
        losses,
        n,
        len(offsets) - 1,
        threads=n * 32,
        group_size=32,
    )
    lib.silhouette_grad(y, ids, coeff, grad, losses, n, threads=n * 32, group_size=32)


def _dsc(y, grad, losses, inputs):
    ids, order, offsets, tau = inputs
    n = len(y)
    k = len(offsets) - 1
    lib = _library()
    means = y.new_empty((k, 2))
    changes = y.new_empty((k, 2))
    rows = y.new_empty((n, 4))
    stats = y.new_empty(4)
    lib.centers(
        y, order, offsets, means, stats, n, k, threads=(k + 1) * 32, group_size=32
    )
    lib.margins(y, ids, means, stats, rows, losses, n, k, tau, threads=n)
    lib.center_grad(
        y, ids, offsets, means, rows, changes, stats, n, threads=k * 32, group_size=32
    )
    lib.dsc_grad(y, ids, means, rows, changes, stats, grad, losses, threads=n)


def _cadi(y, grad, losses, inputs):
    indices, targets, divisor, order, offsets = inputs
    n = len(y)
    m = len(targets)
    lib = _library()
    contrib = y.new_empty((3 * m, 2))
    terms = y.new_empty(m)
    lib.angles(y, indices, targets, contrib, terms, m, float(divisor), threads=m)
    lib.gather_angles(
        order,
        offsets,
        contrib,
        terms,
        grad,
        losses,
        n,
        m,
        threads=n * 32,
        group_size=32,
    )


class Profile(NamedTuple):
    reference: object
    kernel: object
    inputs: tuple

    def enqueue(self, points, *, inspection=None):
        n = len(points)
        grad = points.new_empty(points.shape)
        losses = points.new_empty(n)
        self.kernel(points.detach(), grad, losses, self.inputs)
        return _training_mps.total(losses, inspection), grad

    def loss(self, points, inspection):
        from ._pair_cpu import attach

        if self.kernel is None:
            inspection.peak()
        else:
            value, grad = self.enqueue(points, inspection=inspection)
            if 1e-8 <= inspection.peak() <= 1e8 and 0 <= inspection.value < math.inf:
                return attach(points, value, grad, self.reference)
        return self.reference(points)


def _dtm_reference(runner, points):
    from ._density_loss import density_l1
    from ._pair_loss import _projection_unit

    return density_l1(runner, points, _projection_unit(points, "TopoAE DTM"))


def _silhouette_reference(label, points):
    from ._pair_loss import _projection_unit
    from ._silhouette_loss import silhouette_loss

    # MPS index_add can change the summation order between evaluations.
    # Near a tie this can even change which rival receives the gradient.
    host = points.cpu()
    unit = _projection_unit(host, "Silhouette", allow_collapsed=True)
    return silhouette_loss(host, label, unit).to(points.device)


def _dsc_reference(label, temperature, points):
    from ._dsc_loss import dsc_loss, prepare_dsc

    # Keep the checked class sums reproducible for the same reason as above.
    host = points.cpu()
    return dsc_loss(host, *prepare_dsc(host, label, temperature)).to(points.device)


def prepare(runner, y, label, temperature):
    """Reuse the guarded graph, including precisely the same CADI draws."""
    import torch

    metric = runner._definitions[0].alias
    params = runner._metrics[0].params
    native = 128 <= len(y) <= 32768 and _library() is not None
    if metric == "proc":
        from ._fit_mps import procrustes

        if label is not None:
            raise ValueError("proc does not use label")
        return procrustes(runner, y, native)
    if metric == "dtm":
        from ._density_loss import _original_density

        if label is not None:
            raise ValueError("dtm does not use label")
        sigma = float(params["sigma"])
        kernel = _density if native and 1e-6 <= sigma <= 1e6 else None
        return Profile(
            partial(_dtm_reference, runner),
            kernel,
            (_original_density(runner, y), sigma),
        )
    if metric == "cadi":
        from ._cadi_loss import prepare_cadi

        sample = (
            native and params["sampling"] != "exact" and params["n_triplets"] <= 2000000
        )
        objective = prepare_cadi(runner, y, label, gather=sample)
        if not sample:
            return Profile(objective, None, ())
        args = objective.keywords
        return Profile(
            objective,
            _cadi,
            (args["indices"], args["targets"], args["divisor"], *objective.gather),
        )

    from ._dsc_loss import prepare_dsc
    from ._ivm_loss import groups

    # Encode on the host once. Retain the validated partition, not a view
    # of mutable caller labels, for a later higher-order backward.
    host = torch.empty((len(y), 0), dtype=y.dtype, device="cpu")
    if metric == "ivm":
        ids, counts, _ = groups(host, label)
        reference = partial(_silhouette_reference, ids.numpy())
        kernel = _silhouette
        extra = ()
    else:
        (ids, counts, _), tau = prepare_dsc(host, label, temperature)
        reference = partial(_dsc_reference, ids.numpy(), tau)
        kernel = _dsc
        native = native and 1e-4 <= tau <= 1e4
        extra = (tau,)
    if not native or len(counts) > 128:
        return Profile(reference, None, ())
    order = np.argsort(ids.numpy(), kind="stable")
    offsets = np.r_[0, np.cumsum(counts.numpy(), dtype=np.int32)]
    arrays = tuple(
        _training_mps.upload_ids(y, a) for a in (ids.numpy(), order, offsets)
    )
    return Profile(reference, kernel, (*arrays, *extra))
