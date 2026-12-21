"""Optional Metal reductions for 2D float32 training on Apple GPUs."""

import math
import platform
from functools import lru_cache

# One SIMD group per row. Each endpoint computes its own gradient, so
# there are no scatter atomics and no projected pair or index tensors.
_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline float2 point_bounds(device const float2 *y, uint n, uint lane) {
    float2 lo = INFINITY, hi = -INFINITY;
    uint invalid = 0;
    for (uint i=lane; i<n; i+=32) {
        float2 p = y[i];
        invalid |= any((as_type<uint2>(p) & 0x7f800000u) == 0x7f800000u);
        lo = min(lo,p);
        hi = max(hi,p);
    }
    lo = simd_min(lo);
    hi = simd_max(hi);
    float2 a = max(abs(lo),abs(hi));
    float size = max(a.x,a.y);
    // A large constant column must not set the unit for other columns.
    float active = max(lo.x==hi.x ? 0.f:a.x, lo.y==hi.y ? 0.f:a.y);
    bool bad = simd_any(invalid != 0);
    float peak = bad ? -1.f : (active==size ? active : 0.f);
    // Keep the power-of-two normalization on device between updates.
    uint exponent=(as_type<uint>(active)>>23)&255u;
    float scale=(exponent>0 && exponent<254) ? as_type<float>((254u-exponent)<<23) : 1.f;
    return float2(peak,scale);
}

kernel void inspect_points(device const float2 *y, device float *peak,
                           device float *scale, constant uint &n, uint lane [[thread_index_in_simdgroup]]) {
    float2 limits = point_bounds(y,n,lane);
    if (!lane) {
        *peak = limits.x;
        *scale = limits.y;
    }
}

// Single calls consume both scalars at once. The loss is kept on the
// device for autograd. No tensor element is used as an address here.
kernel void checked_total(device const float2 *y, device const float *rows,
                          device float2 *out, constant uint &n,
                          device const float *base, constant uint &add,
                          uint lane [[thread_index_in_simdgroup]]) {
    float peak = point_bounds(y,n,lane).x;
    float s=0;
    for (uint i=lane;i<n;i+=32) s+=rows[i];
    s=simd_sum(s);
    if (!lane) *out=float2(add ? s+base[0]:s,peak);
}

inline uint pair_id(uint i, uint j, uint n) {
    uint a = min(i,j);
    return a*(2*n-a-1)/2 + max(i,j)-a-1;
}

// 0 = stress, 1 = fitted stress, 2 = Pearson, 3 = Student KL.
kernel void moments(device const float2 *y, device const float *u,
                    device float4 *rows, constant uint &n, constant uint &mode,
                    constant float &scale, uint idx [[thread_position_in_grid]]) {
    uint i=idx/32, lane=idx%32;
    float4 sums = 0;
    for (uint j=i+1+lane; j<n; j+=32) {
        float2 d = (y[i]-y[j])*scale;
        float sq = dot(d,d), x = u[pair_id(i,j,n)];
        float v = sqrt(sq);
        sums += mode==3 ? float4(1.f/(1.f+sq),x,0,0) : float4(v,sq,x*v,x);
    }
    sums = simd_sum(sums);
    if (!lane) rows[i]=sums;
}

kernel void constants(device const float4 *rows, device const float *norm,
                      device float4 *params, constant uint &n, constant uint &mode,
                      uint lane [[thread_index_in_simdgroup]]) {
    float4 sums = 0;
    for (uint i=lane;i<n;i+=32) sums+=rows[i];
    sums = simd_sum(sums);
    if (lane) return;
    if (mode==3) {
        *params = float4(sums.y/sums.x,log(sums.x),0,0);
    } else if (mode==1) {
        *params = float4(sums.z/sums.y / *norm,0,0,0);
    } else {
        float m = float(n)*(n-1)*.5f;
        float mean = sums.x/m, scatter = sums.y-mean*sums.x;
        float fit = scatter > 1e-4f*sums.y ? rsqrt(scatter) : 0.f;
        float corr = (sums.z-mean*sums.w)*fit / *norm - 1.f;
        *params = float4(fit,mean,corr,sums.w/m / *norm);
    }
}

kernel void residual(device const float2 *y, device const float *u,
                     device const float *aux, device const float4 *params,
                     device float *losses, device float2 *gradient,
                     constant uint &n, constant uint &mode, constant float &scale,
                     uint idx [[thread_position_in_grid]]) {
    uint i=idx/32, lane=idx%32;
    float4 p = mode==0 ? float4(0.f) : *params;
    float norm = mode==3 ? 1.f : *aux;
    float fit = mode==0 ? 1.f/norm : p.x;
    float loss=0;
    float2 g=0;
    bool unsafe = false;
    for (uint j=lane;j<n;j+=32) {
        if (i==j) continue;
        uint pos=pair_id(i,j,n);
        float2 d=(y[i]-y[j])*scale;
        float sq=dot(d,d), x=u[pos];
        if (mode==3) {
            float w=1.f/(1.f+sq);
            loss += x*((aux[pos]+p.y)+log(1.f+sq));
            g += (2.f*w*(x-p.x*w))*d;
        } else {
            float v=sqrt(sq);
            unsafe |= (sq<1e-30f && any(y[i]!=y[j]));
            float estimate=(v-p.y)*fit;
            float diff=estimate-x/norm;
            loss += diff*diff;
            if (v>0) g += (diff+p.z*estimate+p.w)*(d/v);
        }
    }
    loss = simd_sum(loss);
    g = simd_sum(g);
    if (mode!=3) g *= fit*scale*(mode==2 ? 1.f : 2.f);
    unsafe = simd_any(unsafe) || (mode!=3 && !(fit>0)) ||
             any((as_type<uint2>(g)&0x7f800000u)==0x7f800000u);
    if (!lane) {
        gradient[i]=g;
        losses[i]=unsafe ? -INFINITY : loss*(mode==2 ? .25f:.5f);
    }
}

kernel void total(device const float *rows, device float *out, constant uint &n,
                  uint lane [[thread_index_in_simdgroup]]) {
    float s=0;
    for (uint i=lane;i<n;i+=32) s+=rows[i];
    s=simd_sum(s);
    if (!lane) *out=s;
}
"""


@lru_cache(maxsize=1)
def _library():
    import torch

    # These reductions use the 32-lane SIMD groups on Apple silicon.
    if platform.machine() != "arm64" or not hasattr(torch.mps, "compile_shader"):
        return None
    try:
        return torch.mps.compile_shader(_SOURCE)
    except RuntimeError:
        # Some PyTorch builds expose the API without a usable Metal compiler.
        return None


def inspect(emb):
    """Defer the input check only for supported contiguous 2D tensors."""
    import torch

    if not (
        emb.shape[1] == 2
        and 128 <= len(emb) <= 32768
        and type(emb) in (torch.Tensor, torch.nn.Parameter)
        and emb.dtype == torch.float32
        and emb.is_contiguous()
        and emb.storage_offset() == 0
        and not emb.is_neg()
        and not torch.compiler.is_compiling()
        and not getattr(torch._C, "_are_functorch_transforms_active", lambda: True)()
        and torch.autograd.forward_ad.unpack_dual(emb).tangent is None
        and _library() is not None
    ):
        return None
    return Inspection(emb)


class Inspection:
    """One public loss call. Never cache checks across mutable embeddings."""

    def __init__(self, emb):
        self.points = emb.detach()
        self._peak = None

    def peak(self):
        # Constant objectives, unsupported options and stateful samplers
        # must still validate before returning or consuming randomness.
        if self._peak is None:
            self._peak = bounds(self.points)[0].item()
        if self._peak < 0:
            raise ValueError("emb must contain only finite values")
        return self._peak

    def total(self, losses, base=None):
        out = self.points.new_empty(2)
        _library().checked_total(
            self.points,
            losses,
            out,
            len(losses),
            losses if base is None else base,
            int(base is not None),
            threads=32,
            group_size=32,
        )
        self.value, self._peak = out.cpu().tolist()
        return out[0]


def total(losses, inspection=None):
    if inspection is not None:
        return inspection.total(losses)
    # Optimizer windows already batch all reads, including the peak.
    out = losses.new_empty(())
    _library().total(losses, out, len(losses), threads=32, group_size=32)
    return out


def upload_ids(emb, indices):
    """Enqueue a private int32 snapshot without waiting on each label copy."""
    import torch

    return torch.tensor(indices, dtype=torch.int32, device="cpu").to(
        emb.device, non_blocking=True
    )


def bounds(emb):
    peak, scale = emb.new_empty(()), emb.new_empty(())
    _library().inspect_points(
        emb.detach(), peak, scale, len(emb), threads=32, group_size=32
    )
    return peak, scale


def safe_pair_scale(mode, unit, peak):
    return 1e-12 <= peak <= 1e12 and (
        mode != 0 or (1e-12 <= unit <= 1e12 and 1e-8 <= peak / unit <= 1e8)
    )


def safe_pair_loss(mode, value):
    return (4e-4 if mode == 3 else 4e-6) < value < math.inf


def pair_inputs(target, metric):
    mode = ("stress", "sn_stress", "pr", "kl_div").index(metric)
    if mode == 3:
        return mode, target.p, target.log_p, 1.0
    return mode, target.lengths, target.original_norm, target.unit


def pair_step(emb, mode, u, aux, scale, *, inspection=None):
    """Enqueue the value and derivative. The caller validates both before use."""
    n = len(emb)
    lib = _library()
    points = emb.detach()
    if mode:
        params = emb.new_empty(4)
        rows = emb.new_empty((n, 4))
        lib.moments(points, u, rows, n, mode, scale, threads=n * 32, group_size=32)
        lib.constants(rows, aux, params, n, mode, threads=32, group_size=32)
    else:
        params = points  # Unused by the plain Stress kernel.
    grad = emb.new_empty(emb.shape)
    losses = emb.new_empty(n)
    lib.residual(
        points,
        u,
        aux,
        params,
        losses,
        grad,
        n,
        mode,
        scale,
        threads=n * 32,
        group_size=32,
    )
    return total(losses, inspection), grad


def pairs(emb, target, metric, inspection, reference):
    from ._pair_cpu import attach

    mode, u, aux, unit = pair_inputs(target, metric)
    if mode == 0 and not 1e-12 <= unit <= 1e12:
        inspection.peak()
        return reference(emb)
    scale = bounds(emb)[1] if mode in (1, 2) else 1.0 / unit
    result, grad = pair_step(emb, mode, u, aux, scale, inspection=inspection)
    if not safe_pair_scale(mode, unit, inspection.peak()) or not safe_pair_loss(
        mode, inspection.value
    ):
        return reference(emb)
    return attach(emb, result, grad, reference)
