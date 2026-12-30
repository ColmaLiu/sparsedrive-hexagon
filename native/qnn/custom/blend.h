#pragma once
#include "vector.h"
struct Level {
  const uint8_t *src;
  int w, h, zero;
  float scale;
};
struct alignas(128) Block {
  int offset[32];
  unsigned top[32], bot[32], bias[32];
};
inline V clip_floor(V f, int hi) {
  auto x = Q6_Vw_equals_Vsf(f);
  x = Q6_Vw_vsub_VwVw(
      x, Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vw(x), f), 1));
  return Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vmin_VwVw(Q6_V_vsplat_R(hi), x));
}
inline V hat(V a) {
  return Q6_Vsf_vmax_VsfVsf(Q6_V_vzero(), sub(fill(1), Q6_Vsf_vabs_Vsf(a)));
}
inline void positions(Block &out, V u, V v, int w, int h, int zero) {
  V x = sub(mul(u, fill(w)), fill(.5f)), y = sub(mul(v, fill(h)), fill(.5f));
  V a = Q6_Vsf_equals_Vw(clip_floor(x, w - 2)),
    b = Q6_Vsf_equals_Vw(clip_floor(y, h - 2));
  *(V *)out.offset =
      Q6_Vw_vasl_VwR(Q6_Vw_equals_Vsf(add(a, mul(b, fill(w)))), 8);
  V r = sub(x, a), t = sub(y, b);
  V l = hat(r), rr = hat(sub(r, fill(1)));
  V up = mul(hat(t), fill(4096)), dn = mul(hat(sub(t, fill(1))), fill(4096));
  V full[] = {mul(up, l), mul(up, rr), mul(dn, l), mul(dn, rr)};
  V hi = Q6_V_vzero(), lo = hi, bias = hi;
#pragma unroll
  for (int i = 3; i >= 0; i--) {
    V code = Q6_V_vand_VV(add(full[i], fill(12582912.f)), Q6_V_vsplat_R(8191));
    V u = Q6_Vuw_vlsr_VuwR(code, 5);
    V v = Q6_V_vand_VV(code, Q6_V_vsplat_R(31));
    hi = Q6_V_vor_VV(Q6_Vw_vasl_VwR(hi, 8), u);
    lo = Q6_V_vor_VV(Q6_Vw_vasl_VwR(lo, 8), v);
    bias = Q6_Vw_vadd_VwVw(bias, Q6_V_vor_VV(u, Q6_Vw_vasl_VwR(v, 16)));
  }
  *(V *)out.top = hi;
  *(V *)out.bot = lo;
  *(V *)out.bias = Q6_Vh_vmpyi_VhVh(bias, Q6_Vh_vsplat_R(zero));
}
alignas(128) static const uint32_t laneId[32] = {
    1u,          2u,         4u,        8u,         16u,        32u,
    64u,         128u,       256u,      512u,       1024u,      2048u,
    4096u,       8192u,      16384u,    32768u,     65536u,     131072u,
    262144u,     524288u,    1048576u,  2097152u,   4194304u,   8388608u,
    16777216u,   33554432u,  67108864u, 134217728u, 268435456u, 536870912u,
    1073741824u, 2147483648u};
inline uint32_t bitmap(HVX_VectorPred valid) {
  V bits = Q6_V_vmux_QVV(valid, *(const V *)laneId, Q6_V_vzero());
  for (int k = 64; k >= 4; k >>= 1)
    bits = Q6_V_vor_VV(bits, Q6_V_vror_VR(bits, k));
  return Q6_R_vextract_VR(bits, 0);
}
inline V project(V x, V y, V z, const float *m) {
  return add(
      add(add(mul(x, fill(m[0])), mul(y, fill(m[1]))), mul(z, fill(m[2]))),
      fill(m[3]));
}
struct alignas(128) Taps {
  int offset[32]; // independent prefetch stream
  uint64_t code_scale[32];
};
inline void pair_taps(Taps &out, V u, V v, const Level *img) {
  auto h0 = Q6_Q_vsetq_R(64);
  auto two = [&](int x, int y) {
    return Q6_V_vmux_QVV(h0, Q6_V_vsplat_R(x), Q6_V_vsplat_R(y));
  };
  auto cc = [&](V f, int l, int r) {
    auto z = Q6_Vw_equals_Vsf(f);
    z = Q6_Vw_vsub_VwVw(
        z, Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vw(z), f), 1));
    return Q6_Vsf_equals_Vw(
        Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vmin_VwVw(two(l - 2, r - 2), z)));
  };
  int w = img[0].w, h = img[0].h;
  V ww = Q6_Vsf_equals_Vw(two(w, w / 2)), hh = Q6_Vsf_equals_Vw(two(h, h / 2));
  V x = sub(mul(u, ww), fill(.5f)), y = sub(mul(v, hh), fill(.5f));
  V a = cc(x, w, w / 2), b = cc(y, h, h / 2);
  *(V *)out.offset =
      Q6_Vw_vadd_VwVw(two(uintptr_t(img[0].src), uintptr_t(img[1].src)),
                      Q6_Vw_vasl_VwR(Q6_Vw_equals_Vsf(add(a, mul(b, ww))), 8));
  V r = sub(x, a), t = sub(y, b);
  // Clip to a real 2x2. Pull edge mass out of the byte dot product.
  auto clip = [](V x) {
    return Q6_Vsf_vmax_VsfVsf(Q6_V_vzero(), Q6_Vsf_vmin_VsfVsf(fill(1), x));
  };
  V cx = clip(r), cy = clip(t);
  V edge = mul(hat(sub(r, cx)), hat(sub(t, cy)));
  V gain =
      Q6_V_vmux_QVV(h0, fill(img[0].scale / 127), fill(img[1].scale / 127));
  // Monotone cumulative coefficients. Each byte fits, the four sum to 254.
  auto code = [](V x) {
    return Q6_V_vand_VV(add(x, fill(12582912.f)), Q6_V_vsplat_R(255));
  };
  V up = mul(sub(fill(1), cy), fill(254));
  V i1 = code(up);
  V i0 = Q6_Vw_vmin_VwVw(i1, code(mul(sub(fill(1), cx), up)));
  V i2 = Q6_Vw_vmax_VwVw(i1, code(mul(sub(fill(1), mul(cx, cy)), fill(254))));
  auto diff = [](V b, V a, int n) {
    return Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(b, a), n);
  };
  V taps = Q6_V_vor_VV(
      Q6_V_vor_VV(i0, diff(i1, i0, 8)),
      Q6_V_vor_VV(diff(i2, i1, 16), diff(Q6_V_vsplat_R(254), i2, 24)));
  auto pair = Q6_W_vshuff_VVR(mul(edge, gain), taps, -4);
  ((V *)out.code_scale)[0] = Q6_V_lo_W(pair);
  ((V *)out.code_scale)[1] = Q6_V_hi_W(pair);
}
inline void dual_row(const Level *img, int points, const float *xyz,
                     const float *mat, const float *wt, const float *cam,
                     Half *output) {
  constexpr int cameras = 6, levels = 4;
  Pair acc[4];
  for (int i = 0; i < 4; i++)
    acc[i] = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

  {
    V X = ((const V *)xyz)[0], Y = ((const V *)xyz)[1], Z = ((const V *)xyz)[2];
    constexpr int lim = 13;
    auto choose = [](V a, V b) {
      return Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), a, b);
    };
    auto duplicate = [&](V x) { return choose(x, Q6_V_vror_VR(x, 64)); };
    X = duplicate(X);
    Y = duplicate(Y);
    Z = duplicate(Z);
    for (int cam0 = 0; cam0 < 6; cam0 += 2) {
      const float *a = mat + 12 * cam0;
      auto dot = [&](int base) {
        auto v = [&](int k) {
          return choose(fill(a[base + k]), fill(a[base + k + 12]));
        };
        return add(add(add(mul(X, v(0)), mul(Y, v(1))), mul(Z, v(2))), v(3));
      };
      V d = Q6_Vsf_vmax_VsfVsf(dot(8), fill(1.e-5f));
      V u = dot(0), v = dot(4);
      auto xok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(u, Q6_V_vzero()),
                             Q6_Q_vcmp_gt_VsfVsf(mul(d, fill(704)), u));
      auto yok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(v, Q6_V_vzero()),
                             Q6_Q_vcmp_gt_VsfVsf(mul(d, fill(256)), v));
      unsigned marks = bitmap(Q6_Q_and_QQ(xok, yok)) & 0x1fff1fffu;
      if (!marks)
        continue;
      V r = inv(d), ux = mul(mul(u, r), fill(1.f / 704)),
        uy = mul(mul(v, r), fill(1.f / 256));
      for (int subcam = 0; subcam < 2; subcam++) {
        unsigned mask = (marks >> (16 * subcam)) & 8191;
        if (!mask)
          continue;
        int c = cam0 + subcam;
        V sx = duplicate(Q6_V_vror_VR(ux, 64 * subcam)),
          sy = duplicate(Q6_V_vror_VR(uy, 64 * subcam));
        const float *ca = cam + c * 32 * 13;
        // Consume even and odd channels independently. A single lookup now
        // broadcasts four groups to each of the two output banks.
        auto sel = Q6_Q_vsetq_R(32);
        V lanes = Q6_V_vmux_QVV(
            Q6_Q_vsetq_R(64),
            Q6_V_vmux_QVV(sel, Q6_Vh_vsplat_R(0x0400), Q6_Vh_vsplat_R(0x0501)),
            Q6_V_vmux_QVV(Q6_Q_vsetq_R(96), Q6_Vh_vsplat_R(0x0602),
                          Q6_Vh_vsplat_R(0x0703)));
        for (int l = 0; l < 4; l += 2) {
          auto im = img + c * 4 + l;
          Taps blk;
          pair_taps(blk, sx, sy, im);
          unsigned bits = mask | (mask << 16), pf = bits;
          for (int j = 0; j < 3 && pf; j++, pf &= pf - 1) {
            int t = __builtin_ctz(pf);
            unsigned long long desc =
                (uint64_t(im[t >> 4].w) << 40) | (512 << 16) | 2;
            asm volatile("l2fetch(%0,%1)" ::"r"(blk.offset[t]), "r"(desc));
          }
          for (; bits; bits &= bits - 1) {
            if (pf) {
              int t = __builtin_ctz(pf);
              pf &= pf - 1;
              unsigned long long desc =
                  (uint64_t(im[t >> 4].w) << 40) | (512 << 16) | 2;
              asm volatile("l2fetch(%0,%1)" ::"r"(blk.offset[t]), "r"(desc));
            }
            int slot = __builtin_ctz(bits), sublevel = slot >> 4;
            int p = (l + sublevel) * 13 + (slot & 15),
                stride = im[sublevel].w << 8;
            auto a = (const uint8_t *)blk.offset[slot];
            uint64_t tap = blk.code_scale[slot];
            unsigned r = unsigned(tap);
            V gain = Q6_V_vsplat_R(tap >> 32);
            const uint8_t *base[] = {a, a + 256, a + stride, a + stride + 256};
            V hz = Q6_Vh_vsplat_R(127 * im[sublevel].zero);
            int lane = p & 3;
            V product = mul(
                mul(((const V *)ca)[p >> 2], ((const V *)wt)[p >> 2]), gain);
            V table = Q6_Vhf_vcvt_VsfVsf(product, product);
            V a0 = Q6_Vb_vadd_VbVb(lanes, Q6_Vb_vsplat_R(lane * 8));
            Pair x = Q6_Wh_vlut16_VbVhR_nomatch(a0, table, lane >> 1);
            V group[] = {Q6_V_lo_W(x), Q6_V_lo_W(x), Q6_V_hi_W(x),
                         Q6_V_hi_W(x)};

#pragma unroll
            for (int b = 0; b < 2; b++) {
              Pair ab = Q6_W_vcombine_VV(((const V *)base[1])[b],
                                         ((const V *)base[0])[b]);
              Pair cd = Q6_W_vcombine_VV(((const V *)base[3])[b],
                                         ((const V *)base[2])[b]);
              Pair v = Q6_Wh_vmpaacc_WhWubRub(
                  Q6_Wh_vmpa_WubRub(ab, (r & 65535) * 0x10001), cd,
                  (r >> 16) * 0x10001);
              // Unsigned sum <= 254*255. Round to half before signed centering.
              auto center = [&](V v) {
                V h = Q6_Vuh_vavg_VuhVuh_rnd(v, Q6_V_vzero());
                return Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(h, hz));
              };
              V even = center(Q6_V_lo_W(v)), odd = center(Q6_V_hi_W(v));
              V lo = even, hi = odd;
              acc[2 * b] =
                  Q6_Wsf_vmpyacc_WsfVhfVhf(acc[2 * b], lo, group[2 * b]);
              acc[2 * b + 1] = Q6_Wsf_vmpyacc_WsfVhfVhf(acc[2 * b + 1], hi,
                                                        group[2 * b + 1]);
            }
          }
        }
      }
    }
  }
  for (int b = 0; b < 4; b++)
    ((V *)output)[b] =
        Q6_Vhf_vcvt_VsfVsf(mul(Q6_V_lo_W(acc[b]), fill(1.f / 4096)),
                           mul(Q6_V_hi_W(acc[b]), fill(1.f / 4096)));
  for (int b = 0; b < 4; b += 2) {
    V *ptr = ((V *)output) + b;
    auto values = Q6_W_vshuff_VVR(ptr[1], ptr[0], -2);
    ptr[0] = Q6_V_lo_W(values);
    ptr[1] = Q6_V_hi_W(values);
  }
}
inline void blend_row(const Level *img, int points, const float *xyz,
                      const float *mat, const float *wt, const float *cam,
                      Half *output) {
  constexpr int cameras = 6, levels = 4;
  Pair acc[4];
  for (int i = 0; i < 4; i++)
    acc[i] = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());

  for (int from = 0; from < points; from += 32) {
    V X, Y, Z;
    int lim = points - from > 32 ? 32 : points - from;
    {
      alignas(128) float cols[3][32] = {};

      for (int j = 0; j < lim; j++) {
        cols[0][j] = xyz[3 * (from + j)];
        cols[1][j] = xyz[3 * (from + j) + 1];
        cols[2][j] = xyz[3 * (from + j) + 2];
      }
      X = *(V *)cols[0];
      Y = *(V *)cols[1];
      Z = *(V *)cols[2];
    }
    for (int c = 0; c < cameras; c++) {
      const float *a = mat + 12 * c;
      V d = Q6_Vsf_vmax_VsfVsf(project(X, Y, Z, a + 8), fill(1.e-5f));
      V u = project(X, Y, Z, a), v = project(X, Y, Z, a + 4);
      auto xok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(u, Q6_V_vzero()),
                             Q6_Q_vcmp_gt_VsfVsf(mul(d, fill(704)), u));
      auto yok = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(v, Q6_V_vzero()),
                             Q6_Q_vcmp_gt_VsfVsf(mul(d, fill(256)), v));
      unsigned mask = bitmap(Q6_Q_and_QQ(xok, yok)) & (~0u >> (32 - lim));
      if (!mask)
        continue;
      int count = 0;
      uint8_t idx[32];
      for (; mask; mask &= mask - 1)
        idx[count++] = __builtin_ctz(mask);
      V r = inv(d), sx = mul(mul(u, r), fill(1.f / 704)),
        sy = mul(mul(v, r), fill(1.f / 256));
      const float *ca = cam + c * 32 * points;
      V lanes = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), Q6_Vh_vsplat_R(0x0200),
                              Q6_Vh_vsplat_R(0x0301));
      for (int l = 0; l < 4; l++) {
        auto &im = img[c * 4 + l];
        int stride = im.w * 256;
        unsigned long long desc = ((uint64_t)stride << 32) | (512u << 16) | 2u;
        V gain = fill(im.scale / 128);

        Block blk;
        positions(blk, sx, sy, im.w, im.h, im.zero);

        for (int j = -3; j < count; j++) {
          if (j + 3 < count) {
            auto ptr = im.src + blk.offset[idx[j + 3]];
            asm volatile("l2fetch(%0,%1)" ::"r"(ptr), "r"(desc));
          }
          if (j < 0)
            continue;
          int slot = idx[j], p = l * points + from + slot;
          auto a = im.src + blk.offset[slot];
          const uint8_t *base[] = {a, a + 256, a + stride, a + stride + 256};
          unsigned r = blk.top[slot], d = blk.bot[slot];
          unsigned bias = blk.bias[slot];
          V hz = Q6_Vh_vsplat_R(bias), lz = Q6_Vh_vsplat_R(bias >> 16);
          V low = Q6_Vh_vsplat_R(0x2800); // 1/32

          int lane = p & 3;
          V product =
              mul(mul(((const V *)ca)[p >> 2], ((const V *)wt)[p >> 2]), gain);
          V table = Q6_Vhf_vcvt_VsfVsf(product, product);
          V a0 = Q6_Vb_vadd_VbVb(lanes, Q6_Vb_vsplat_R(lane * 8));
          Pair x = Q6_Wh_vlut16_VbVhR_nomatch(a0, table, lane >> 1);
          Pair y = Q6_Wh_vlut16_VbVhR_nomatch(
              Q6_Vb_vadd_VbVb(a0, Q6_Vb_vsplat_R(4)), table, lane >> 1);
          V group[] = {Q6_V_lo_W(x), Q6_V_hi_W(x), Q6_V_lo_W(y), Q6_V_hi_W(y)};
#pragma unroll
          for (int b = 0; b < 2; b++) {
            Pair ab = Q6_W_vcombine_VV(((const V *)base[1])[b],
                                       ((const V *)base[0])[b]);
            Pair cd = Q6_W_vcombine_VV(((const V *)base[3])[b],
                                       ((const V *)base[2])[b]);
            Pair v = Q6_Wh_vmpaacc_WhWubRub(
                Q6_Wh_vmpa_WubRub(ab, (r & 65535) * 0x10001), cd,
                (r >> 16) * 0x10001);
            Pair w = Q6_Wh_vmpaacc_WhWubRub(
                Q6_Wh_vmpa_WubRub(ab, (d & 65535) * 0x10001), cd,
                (d >> 16) * 0x10001);
            V even = Q6_Vhf_vmpyacc_VhfVhfVhf(
                Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(Q6_V_lo_W(v), hz)),
                Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(Q6_V_lo_W(w), lz)), low);
            V odd = Q6_Vhf_vmpyacc_VhfVhfVhf(
                Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(Q6_V_hi_W(v), hz)),
                Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(Q6_V_hi_W(w), lz)), low);
            Pair values = Q6_W_vshuff_VVR(odd, even, -2);
            V lo = Q6_V_lo_W(values), hi = Q6_V_hi_W(values);
            acc[2 * b] = Q6_Wsf_vmpyacc_WsfVhfVhf(acc[2 * b], lo, group[2 * b]);
            acc[2 * b + 1] =
                Q6_Wsf_vmpyacc_WsfVhfVhf(acc[2 * b + 1], hi, group[2 * b + 1]);
          }
        }
      }
    }
  }
  for (int b = 0; b < 4; b++)
    ((V *)output)[b] =
        Q6_Vhf_vcvt_VsfVsf(mul(Q6_V_lo_W(acc[b]), fill(1.f / 4096)),
                           mul(Q6_V_hi_W(acc[b]), fill(1.f / 4096)));
}
