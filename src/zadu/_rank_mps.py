"""Soft rank losses for bounded 2D MPS batches. Keep exact X ranks on input."""

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// A single SIMD group needs neither shared memory nor a barrier.
// Larger groups broadcast their partial sums in the same lane order.
inline float4 reduce4(float4 v, threadgroup float4 *tmp, uint t) {
    v=simd_sum(v);
    if (WIDTH==32) return v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((t%32)==0) tmp[t/32]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(t%32 < WIDTH/32 ? tmp[t%32] : float4(0.f));
}

// Each group owns one anchor. The input penalty contains either the
// rank excess, MRRE rank, or LCMC miss indicator. Labels stay call-local.
kernel void ranks(device const float2 *y, device const float *costs,
                  device const int *neighbors, device const int *offsets,
                  device const float *weights, device const int *labels,
                  device float *coeff, device float *losses,
                  constant uint &n, constant uint &k, constant uint &mode,
                  constant uint &flags, constant float &tau, device float *parts,
                  uint i [[threadgroup_position_in_grid]],
                  uint t [[thread_position_in_threadgroup]]) {
    threadgroup float4 tmp[8];
    float d[8], z[8], g[8], odds[8], cost[8], prev[8];
    float energy=0;
    bool mrre = mode==1, ca = mode==2, nh = mode==3;
    bool unsafe=false;
    for (uint l=0;l<8;l++) {
        uint j=t+WIDTH*l;
        float2 delta=j<n ? y[i]-y[j] : float2(0);
        float sq=dot(delta,delta);
        unsafe |= (sq<1e-30f && any(delta!=0.f));
        d[l]=sqrt(sq);
        energy+=sq;
        g[l]=0;
        prev[l]=0;
        if (mode!=4 && (flags&1) && j<n) {
            bool same=(ca||nh) && labels[j]==labels[i];
            cost[l]=same ? 0.f : (nh ? 1.f:costs[i*n+j]);
        } else cost[l]=0;
    }
    float inv=rsqrt(reduce4(float4(energy),tmp,t).x/(n-1));
    float sum=0;
    for (uint l=0;l<8;l++) {
        uint j=t+WIDTH*l;
        z[l]=d[l]*inv;
        odds[l]=(j<n && j!=i) ? exp(-z[l]/tau) : 0.f;
        sum+=odds[l];
    }
    float value=0;
    if (flags&1) {
        uint first=mrre ? 1:k;
        float f=first/reduce4(float4(sum),tmp,t).x;
        for (uint r=first;r<=k;r++) {
            float a[8],c[8];
            for (uint l=0;l<8;l++) {
                float x=cost[l];
                c[l]=!mrre ? x : (r==k ? abs(x-r)/r :
                       (x<=r ? -x:x)/(r*(r+1)));
            }
            bool converged=false;
            float avg=0.f;
            for (uint it=0;it<12;it++) {
                float4 s=0;
                for (uint l=0;l<8;l++) {
                    float q=odds[l]*f;
                    a[l]=q/(1.f+q);
                    float w=a[l]*(1.f-a[l]);
                    s+=float4(a[l],w,w*a[l],w*c[l]);
                }
                s=reduce4(s,tmp,t);
                if (!(s.y > 1e-5f*r)) break;
                converged=abs(s.x-r) < 5e-7f*r;
                if (converged) {
                    // Carry the derivative sum from the accepted evaluation.
                    avg=s.w/s.y;
                    if (r==k) break;
                }
                // Halley in relative odds. Only the initial guess is shared
                // with the next slot, whose mass must pass its own check.
                float goal=converged ? r+1:r, e=goal-s.x;
                float den=s.y*s.y-e*s.z;
                float ratio=1.f+e*s.y/den;
                f*=den>0 && ratio>=0.1f && ratio<=10.f ? ratio :
                   exp(clamp(log(goal/s.x)*s.x/s.y,-16.f,converged?4.f:16.f));
                if (converged) break;
            }
            unsafe |= !converged;
            if (mode==4) {
                for (uint l=0;l<8 && t+WIDTH*l<n;l++)
                    coeff[i*n+t+WIDTH*l]=a[l];
                float failed=reduce4(float4(float(unsafe)),tmp,t).x;
                if (!t) losses[i]=failed>0 ? -INFINITY:0.f;
                return;
            }
            for (uint l=0;l<8;l++) {
                float x=cost[l];
                value+=(a[l]-prev[l])*(mrre ? abs(x-r)/r:x);
                prev[l]=a[l];
                g[l]+=a[l]*(1.f-a[l])*(avg-c[l])/tau;
            }
        }
    }

    if (flags&4) {
        float projected=reduce4(float4(value),tmp,t).x;
        if (!t) parts[i]=projected;
    }
    if (flags&2) {
        for (int p=offsets[i];p<offsets[i+1];p++) {
            uint other=neighbors[p];
            if (ca && labels[i]!=labels[other]) continue;
            float threshold=length(y[i]-y[other])*inv;
            float2 sums=0;
            float w[8];
            for (uint l=0;l<8;l++) {
                uint j=t+WIDTH*l;
                float a=(j<n && j!=i && j!=other) ?
                         1.f/(1.f+exp((z[l]-threshold)/tau)) : 0.f;
                w[l]=a*(1.f-a);
                sums+=float2(a,w[l]);
            }
            sums=reduce4(float4(sums,0,0),tmp,t).xy;
            float r=mrre ? float(p-offsets[i]+1) : float(k);
            float diff=sums.x+1.f-r;
            // Crossing an abs or hinge kink changes the derivative.
            unsafe |= abs(diff)<2e-5f*r;
            if (!mrre && diff<=0) continue;
            float weight=mrre ? 1.f/r : weights[p];
            if (t==0) value+=abs(diff)*weight;
            float factor=sign(diff)*weight/tau;
            for (uint l=0;l<8;l++)
                g[l]+=factor*(t+WIDTH*l==other ? sums.y : -w[l]);
        }
    }
    float radial=0;
    for (uint l=0;l<8;l++) radial+=g[l]*z[l];
    float4 totals=reduce4(float4(radial,value,float(unsafe),0),tmp,t);
    radial=totals.x/(n-1);
    for (uint l=0;l<8;l++) {
        uint j=t+WIDTH*l;
        if (j<n) coeff[i*n+j]=d[l]>0 ? (g[l]-z[l]*radial)*inv/d[l]:0.f;
    }
    if (!t) losses[i]=totals.z>0 ? -INFINITY : totals.y;
}

kernel void pullback(device const float2 *y, device const float *coeff,
                     device float2 *grad, device float *losses, constant uint &n,
                     constant float &factor, uint idx [[thread_position_in_grid]]) {
    uint i=idx/32, lane=idx%32;
    float2 s=0;
    for (uint j=lane;j<n;j+=32)
        s+=(y[i]-y[j])*(coeff[i*n+j]+coeff[j*n+i]);
    s=simd_sum(s)*factor;
    if (!lane) {
        grad[i]=s;
        bool bad=any((as_type<uint2>(s)&0x7f800000u)==0x7f800000u);
        losses[i]=bad ? -INFINITY : losses[i]*abs(factor);
    }
}
// ND uses the same solved membership as the other projected objectives.
// Keep the two dense products in PyTorch and reduce the two possible
// signs separately. A close contest needs the float64 tie rule.
kernel void nd_residual(device float *matrix, device const float *target,
                        device float2 *sums, constant uint &n,
                        uint idx [[thread_position_in_grid]]) {
    uint i=idx/32, lane=idx%32;
    float2 s=0;
    for (uint j=lane;j<n;j+=32) {
        uint p=i*n+j;
        float delta=i==j ? 0.f:target[p]-matrix[p];
        matrix[p]=delta;
        float2 separate=float2(max(delta,0.f),min(delta,0.f));
        s+=separate*separate;
    }
    s=simd_sum(s);
    if (!lane) sums[i]=s;
}

kernel void nd_sign(device const float2 *sums, device float *result,
                    constant uint &n, constant uint &k,
                    uint lane [[thread_index_in_simdgroup]]) {
    float2 s=0;
    for (uint i=lane;i<n;i+=32) s+=sums[i];
    s=simd_sum(s);
    if (!lane) {
        float larger=max(s.x,s.y);
        result[0]=(larger<1e-6f || abs(s.x-s.y)<1e-4f*larger) ?
                  -1.f : larger/(k*k);
        result[1]=s.x>s.y ? 1.f:-1.f;
    }
}

kernel void nd_select(device float *matrix, device const float *result,
                      uint idx [[thread_position_in_grid]]) {
    float v=matrix[idx];
    matrix[idx]=v*result[1]>0 ? v:0.f;
}

kernel void nd_backward(device const float2 *y, device const float *a,
                        device const float *up, device float *coeff,
                        constant uint &n, constant uint &both, constant float &tau,
                        uint i [[threadgroup_position_in_grid]],
                        uint t [[thread_position_in_threadgroup]]) {
    threadgroup float4 tmp[8];
    float slope[8], cost[8], sq[8];
    float4 sums=0;
    for (uint l=0;l<8;l++) {
        uint j=t+WIDTH*l;
        if (j>=n) break;
        uint p=i*n+j, q=j*n+i;
        float2 d=y[i]-y[j];
        sq[l]=dot(d,d);
        slope[l]=a[p]*(1.f-a[p]);
        cost[l]=both ? (up[p]+up[q])*(1.f-a[q]):up[p];
        sums+=float4(sq[l],slope[l],cost[l]*slope[l],0.f);
    }
    sums=reduce4(sums,tmp,t);
    float avg=sums.z/sums.y, inv=rsqrt(sums.x/(n-1)), radial=0;
    for (uint l=0;l<8 && t+WIDTH*l<n;l++) {
        float g=slope[l]*(avg-cost[l])/tau;
        cost[l]=g;
        radial+=g*sqrt(sq[l])*inv;
    }
    radial=reduce4(float4(radial),tmp,t).x/(n-1);
    for (uint l=0;l<8 && t+WIDTH*l<n;l++) {
        float d=sqrt(sq[l]);
        coeff[i*n+t+WIDTH*l]=d>0 ? (cost[l]-radial*d*inv)*inv/d : 0.f;
    }
}
"""


def _width(n):
    # Each lane owns eight entries. Use whole SIMD groups only.
    return 32 * ((n + 255) // 256)


@lru_cache(maxsize=8)
def _library(width=256):
    import torch

    try:
        return torch.mps.compile_shader(f"#define WIDTH {width}\n" + _SOURCE)
    except RuntimeError:
        return None


def supported(n, k, tau):
    # Up to 256 lanes with eight candidates per lane.
    # Limit register pressure, dense scratch and ill-conditioned cutoffs.
    return (
        n <= 2048 and k <= 32 and 0.02 <= tau <= 1 and _library(_width(n)) is not None
    )


def _fixed(runner, target, metric, n, emb):
    import torch

    cached = getattr(runner, "_metal_rank_target", None)
    if cached is not None and cached[0] is target:
        return cached[1]
    if metric == "lcmc":
        cost = np.ones((n, n), dtype=np.float32)
        cost[np.repeat(np.arange(n), np.diff(target.offsets)), target.neighbors] = 0
    else:
        cost = target.penalty.astype(np.float32)
        if cost.size and metric != "mrre":
            cost *= 0.5
            rows, cols = np.nonzero(cost == 0.5)
            cost[rows, cols] = target.boundary[rows]
    with torch.inference_mode(False), torch.no_grad():
        tensors = tuple(
            emb.new_tensor(a, dtype=dtype)
            for a, dtype in (
                (cost if cost.size else [0], torch.float32),
                (target.neighbors, torch.int32),
                (target.offsets, torch.int32),
                (target.weights, torch.float32),
            )
        )
    runner._metal_rank_target = (target, tensors)
    return tensors


def rank_inputs(runner, emb, target, metric, ca_classes, projected, original):
    from ._training_mps import upload_ids

    n = len(emb)
    mode = {"mrre": 1, "ca_tnc": 2, "nh": 3}.get(metric, 0)
    if original and np.diff(target.offsets).max() > 64:
        return None
    labels = target.classes if metric == "nh" else ca_classes
    points = emb.detach()
    classes = points if labels is None else upload_ids(emb, labels)
    fixed = (points,) * 4 if metric == "nh" else _fixed(runner, target, metric, n, emb)
    flags = int(projected) + 2 * int(original)
    factor = 1.0 / (n * target.divisor * (int(projected) + int(original)))
    return fixed, classes, mode, flags, factor


def rank_step(emb, k, tau, inputs, *, split=False, inspection=None):
    from . import _training_mps

    fixed, classes, mode, flags, factor = inputs
    n = len(emb)
    width = _width(n)
    lib = _library(width)
    points = emb.detach()
    coeff = emb.new_empty((n, n))
    losses = emb.new_empty(n)
    grad = emb.new_empty(emb.shape)
    parts = emb.new_empty(n) if split else losses
    lib.ranks(
        points,
        *fixed,
        classes,
        coeff,
        losses,
        n,
        k,
        mode,
        flags | (4 if split else 0),
        float(tau),
        parts,
        threads=n * width,
        group_size=width,
    )
    lib.pullback(points, coeff, grad, losses, n, factor, threads=n * 32, group_size=32)
    result = _training_mps.total(losses, inspection)
    projected = None
    if split:
        projected = emb.new_empty(())
        _training_mps._library().total(parts, projected, n, threads=32, group_size=32)
        projected = projected * (2 * factor)
    return result, grad, projected


def try_rank(
    runner, emb, target, metric, ca_classes, k, tau, projected, original, inspection
):
    from ._rank_loss import _attach_first_order

    inputs = rank_inputs(runner, emb, target, metric, ca_classes, projected, original)
    if inputs is None:
        return None
    result, grad, _ = rank_step(emb, k, tau, inputs, inspection=inspection)
    if not (1e-8 <= inspection.peak() <= 1e8 and 0 <= inspection.value < math.inf):
        return None
    return _attach_first_order(emb, result, grad)


def nd_inputs(runner, emb, k, tau):
    import torch

    from ._nd_loss import _target

    n = len(emb)
    union = runner._metrics[0].params["graph_mode"] == "undirected"
    saved = getattr(runner, "_metal_nd_target", None)
    if saved is None or saved[:2] != (k, tau):
        workers = min(4, torch.get_num_threads(), max(1, n // 256))
        with ThreadPoolExecutor(workers) as pool:
            overlap = _target(
                runner, k, tau, union, pool if workers > 1 else None, workers
            )
        with torch.inference_mode(False), torch.no_grad():
            saved = (k, tau, emb.new_tensor(overlap))
        runner._metal_nd_target = saved

    return union, saved[2]


def nd_step(emb, k, tau, inputs, *, inspection=None):
    import torch

    from . import _training_mps

    n = len(emb)
    union, overlap = inputs
    width = _width(n)
    lib = _library(width)
    points = emb.detach()
    a = emb.new_empty((n, n))
    losses = emb.new_empty(n)
    lib.ranks(
        points,
        points,
        points,
        points,
        points,
        points,
        a,
        losses,
        n,
        k,
        4,
        1,
        float(tau),
        losses,
        threads=n * width,
        group_size=width,
    )
    with torch.autocast(device_type="mps", enabled=False):
        b = torch.addcmul(a + a.T, a, a.T, value=-1) if union else a
        delta = b @ b.T
        totals = emb.new_empty((n, 2))
        selection = emb.new_empty(2)
        lib.nd_residual(delta, overlap, totals, n, threads=n * 32, group_size=32)
        lib.nd_sign(totals, selection, n, k, threads=32, group_size=32)
        lib.nd_select(delta, selection, threads=n * n)
        upstream = delta @ b
    lib.nd_backward(
        points,
        a,
        upstream,
        delta,
        n,
        int(union),
        float(tau),
        threads=n * width,
        group_size=width,
    )
    grad = emb.new_empty(emb.shape)
    lib.pullback(
        points, delta, grad, losses, n, -4.0 / (k * k), threads=n * 32, group_size=32
    )
    # A failed cutoff or nonfinite derivative flags the entire calculation.
    if inspection is not None:
        return inspection.total(losses, selection), grad
    return selection[0] + _training_mps.total(losses), grad


def try_nd(runner, emb, k, tau, inspection):
    from ._rank_loss import _attach_first_order

    result, grad = nd_step(
        emb, k, tau, nd_inputs(runner, emb, k, tau), inspection=inspection
    )
    if not (1e-8 <= inspection.peak() <= 1e8 and 0 <= inspection.value < math.inf):
        return None
    return _attach_first_order(emb, result, grad)
