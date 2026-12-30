#pragma once
#include "blend.h"
// All offsets are 20 x 5 heights x 3 learned x (dx,dy).
inline void map_row(const Level *img, const float *a, const float *offset,
                    const float *m, const float *weight, const float *camera,
                    Half *y) {
  const float z[] = {-1.84023f, -1.34023f, -2.34023f, -.84023f, -2.84023f};
  alignas(128) float xyz[900];
  for (int i = 0; i < 20; i++)
    for (int h = 0; h < 5; h++)
      for (int r = 0; r < 3; r++) {
        int j = i * 15 + h * 3 + r;
        xyz[3 * j] = a[i * 2] + offset[j * 2];
        xyz[3 * j + 1] = a[i * 2 + 1] + offset[j * 2 + 1];
        xyz[3 * j + 2] = z[h];
      }
  blend_row(img, 300, xyz, m, weight, camera, y);
}
inline void map_norm(const Half *q, const float *t, float *dest, int n, int id,
                     int ns) {
  for (int i = id; i < n; i += ns) {
    float *z = dest + 9600 * i;
    const V *inp = (const V *)(q + 9600 * i);
    for (int k = 0; k < 150; k++) {
      Pair h = Q6_Wsf_vcvt_Vhf(inp[k]);
      Pair v = Q6_W_vshuff_VVR(Q6_V_hi_W(h), Q6_V_lo_W(h), -4);
      ((V *)z)[k * 2] = Q6_V_lo_W(v);
      ((V *)z)[k * 2 + 1] = Q6_V_hi_W(v);
    }
    normalize(z, t, z, 1, 300, 0, 1);
  }
}
// The graph may lower a nominal FP32 ElementWiseAdd in half precision.
// Add the half deltas to the unrounded, recurrent anchor positions here.
inline void update(const float *a, const Half *d, float *y, int n, int id,
                   int ns) {
  int m = (40 * n) / 64;
  for (int j = id; j < m; j += ns) {
    auto h = Q6_Wsf_vcvt_Vhf(((const V *)d)[j]);
    auto v = Q6_W_vshuff_VVR(Q6_V_hi_W(h), Q6_V_lo_W(h), -4);
    ((V *)y)[2 * j] = add(((const V *)a)[2 * j], Q6_V_lo_W(v));
    ((V *)y)[2 * j + 1] = add(((const V *)a)[2 * j + 1], Q6_V_hi_W(v));
  }
  int start = m * 64;
  for (int j = start + id; j < n * 40; j += ns)
    y[j] = a[j] + (float)d[j];
}
// Layer 0 selects the 67 highest-scoring current lines after the bank prefix.
// Return the row indices for source tracking.
inline void select_map(const float *a, const Half *x, const Half *cls,
                       const float *prior, const Half *temp, const float *valid,
                       float *ao, Half *xo, float *rows) {
  int idx[100];
  float s[100];
  for (int i = 0; i < 100; i++) {
    idx[i] = i;
    s[i] = (float)cls[i * 3];
    for (int k = 1; k < 3; k++)
      if ((float)cls[i * 3 + k] > s[i])
        s[i] = (float)cls[i * 3 + k];
    int p = i;
    for (; p > 0 && s[idx[p - 1]] < s[i]; p--)
      idx[p] = idx[p - 1];
    idx[p] = i;
  }
  for (int i = 0; i < 100; i++) {
    const bool cached = *valid && i < 33;
    int j = !*valid ? i : cached ? i : idx[i - 33];
    rows[i] = cached ? -1.f - j : float(j);
    __builtin_memcpy(ao + 40 * i, (cached ? prior : a) + 40 * j, 40 * 4);
    __builtin_memcpy(xo + 256 * i, (cached ? temp : x) + 256 * j, 256 * 2);
  }
}
inline void row_mix(const Level *img, const float *a, const float *off,
                    const float *m, const Half *q, const float *t, Half *y,
                    float *scratch) {
  map_norm(q, t, scratch, 1, 0, 1);
  map_row(img, a, off, m, scratch, t, y);
}

inline void box_update(const float *a, const Half *d, const float *info,
                       float *y, int n, int id, int ns) {
  const float scale = 1.f / info[0];
  int start = 0;
  alignas(128) float mask[11][32];
  for (int t = 0; t < 11; t++)
    for (int l = 0; l < 32; l++)
      mask[t][l] = ((32 * t + l) % 11) >= 8 ? scale : 1.f;
  start = n * 11 / 64 * 64;
  for (int j = id; j < start / 64; j += ns) {
    Pair raw = Q6_Wsf_vcvt_Vhf(((const V *)d)[j]);
    Pair z = Q6_W_vshuff_VVR(Q6_V_hi_W(raw), Q6_V_lo_W(raw), -4);
    ((V *)y)[j * 2] =
        add(((const V *)a)[j * 2], mul(Q6_V_lo_W(z), *(V *)mask[(j * 2) % 11]));
    ((V *)y)[j * 2 + 1] = add(((const V *)a)[j * 2 + 1],
                              mul(Q6_V_hi_W(z), *(V *)mask[(j * 2 + 1) % 11]));
  }
  for (int j = start + id; j < n * 11; j += ns)
    y[j] = a[j] + float(d[j]) * (j % 11 < 8 ? 1.f : scale);
}
// Radix rank by the maximum class logit. Include proposal index as stable tie
// order.
inline void select_boxes(const float *a, const Half *x, const Half *score,
                         const float *prior, const Half *temp,
                         const float *info, float *ao, Half *xo, float *idx) {
  uint16_t key[900], p[900], q[900];
  int cnt[256];
  for (int j = 0; j < 900; j++) {
    unsigned best = 0;
    for (int k = 0; k < 10; k++) {
      uint16_t v;
      __builtin_memcpy(&v, score + 10 * j + k, 2);
      unsigned code = (v & 32768) ? 65535u - v : v + 32768u;
      if (code > best)
        best = code;
    }
    key[j] = 65535 - best;
    p[j] = j;
  }
  for (int s = 0; s < 16; s += 8) {
    auto src = s ? q : p;
    auto dst = s ? p : q;
    for (int j = 0; j < 256; j++)
      cnt[j] = 0;
    for (int j = 0; j < 900; j++)
      cnt[(key[j] >> s) & 255]++;
    int z = 0;
    for (int j = 0; j < 256; j++) {
      int prev = cnt[j];
      cnt[j] = z;
      z += prev;
    }
    for (int j = 0; j < 900; j++)
      dst[cnt[(key[src[j]] >> s) & 255]++] = src[j];
  }
  for (int j = 0; j < 900; j++) {
    bool cached = info[1] && j < 600;
    int k = cached || !info[1] ? j : p[j - 600];
    idx[j] = cached ? -1.f - k : float(k);
    __builtin_memcpy(ao + j * 11, (cached ? prior : a) + 11 * k, 44);
    for (int l = 0; l < 4; l++)
      ((V *)xo)[4 * j + l] = ((const V *)(cached ? temp : x))[4 * k + l];
  }
}

alignas(128) static const uint32_t point_offsets[3][32] = {
    {0x0,       0x0,       0x0,        0x0,       0x10101010, 0x0,
     0x8080808, 0x4040404, 0x1c1c1c1c, 0xc0c0c0c, 0x1c1c1c1c, 0x2c2c2c2c,
     0x4040404, 0x8080808, 0x20202020, 0x0,       0x0,        0x0,
     0x0,       0x0,       0x0,        0x0,       0x0,        0x0,
     0x0,       0x0,       0x0,        0x0,       0x0,        0x0,
     0x0,       0x0},
    {0x40404040, 0x0,        0x0,        0x0, 0x0,        0x10101010, 0x0,
     0x8080808,  0x30303030, 0x18181818, 0x0, 0x18181818, 0x30303030, 0x0,
     0x0,        0x20202020, 0x0,        0x0, 0x0,        0x0,        0x0,
     0x0,        0x0,        0x0,        0x0, 0x0,        0x0,        0x0,
     0x0,        0x0,        0x0,        0x0},
    {0x0,        0x40404040, 0x0,       0x0,        0x0,        0x0,
     0x10101010, 0x4040404,  0x4040404, 0x34343434, 0x14141414, 0x4040404,
     0x4040404,  0x30303030, 0x0,       0x0,        0x0,        0x0,
     0x0,        0x0,        0x0,       0x0,        0x0,        0x0,
     0x0,        0x0,        0x0,       0x0,        0x0,        0x0,
     0x0,        0x0},
};

inline V rotate_load(const float *p, int i, int total) {
  int off = i < total - 32 ? i : total - 32;
  auto a = *(const HVX_UVector *)(p + off);
  return Q6_V_vror_VR(a, 4 * (i - off));
}
inline V lane(V x, int lane) {
  return Q6_V_vsplat_R(Q6_R_vextract_VR(x, 4 * lane));
}
inline void prep_pts(const float *a, const float *off, const float *fix,
                     float *out, int n, int id, int ns) {
  for (int i = id; i < n; i += ns) {
    V box = rotate_load(a, 11 * i, 11 * n),
      delta = rotate_load(off, 18 * i, 18 * n);
    auto first = Q6_Q_vsetq_R(72);
    V x = Q6_V_vmux_QVV(first, delta, Q6_V_vror_VR(box, 68));
    V e = expneg(sub(Q6_V_vzero(), Q6_Vsf_vabs_Vsf(x)));
    auto pos = Q6_Q_vcmp_gt_VsfVsf(x, Q6_V_vzero());
    V val = inv(add(fill(1), e));
    V sig = Q6_V_vmux_QVV(pos, sub(val, fill(.5f)), sub(fill(.5f), val));
    V scale = Q6_V_vmux_QVV(pos, inv(e), e);
    V coord[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
      V g = Q6_V_vdelta_VV(sig, *(const V *)point_offsets[k]);
      V v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(28), ((const V *)fix)[k], g);
      coord[k] = mul(v, lane(scale, 18 + k));
    }
    V s = lane(box, 6), c = lane(box, 7);
    auto r = (V *)out + 3 * i;
    r[0] = sub(add(lane(box, 0), mul(c, coord[0])), mul(s, coord[1]));
    r[1] = add(add(lane(box, 1), mul(s, coord[0])), mul(c, coord[1]));
    r[2] = add(lane(box, 2), coord[2]);
  }
}

// Detection only. Use the same exp2 polynomial as TileLang Hexagon
// src/tl_templates/hexagon/hvx_math.h (Apache-2.0).
static inline V splat_half(float f) {
  union {
    Half h;
    short s;
  } u = {Half(f)};
  return Q6_Vh_vsplat_R(u.s);
}
static inline V q10pow(V x) {
  x = Q6_Vhf_vmax_VhfVhf(x, splat_half(-25.f)); // arguments <= 0
  V q = Q6_Vh_equals_Vhf(Q6_Vhf_vmpy_VhfVhf(x, splat_half(1024.f)));
  V t = Q6_Vh_vasl_VhR(Q6_V_vand_VV(q, Q6_Vh_vsplat_R(1023)), 5);
  V s = Q6_Vh_vadd_VhVh(Q6_Vh_vsplat_R(311),
                        Q6_Vh_vmpy_VhVh_s1_rnd_sat(t, Q6_Vh_vsplat_R(81)));
  V v =
      Q6_Vh_vmpy_VhVh_s1_rnd_sat(t, Q6_Vh_vadd_VhVh(t, Q6_Vh_vsplat_R(-32768)));
  V code = Q6_Vh_vadd_VhVh(Q6_Vh_vadd_VhVh(q, Q6_Vh_vsplat_R(15 << 10)),
                           Q6_Vh_vmpy_VhVh_s1_rnd_sat(v, s));
  V tail = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vadd_VhVh(code, Q6_Vh_vsplat_R(10 << 10)),
                              splat_half(1.f / 1024));
  return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(Q6_Vh_vsplat_R(1024), code), tail,
                       code);
}
static inline V sum_levels(V x) {
  x = add(x, Q6_V_vror_VR(x, 64));
  return add(x, Q6_V_vror_VR(x, 32));
}
static inline void prep_norm(const Half *q, const float *cam, float *w, int n,
                             int id, int ns) {
  auto t = (const V *)cam;
  for (int i = id * 2; i < n; i += ns * 2) {
    V *a = (V *)(w + i * 416), *b = a + 13;
    V hi0 = fill(-3.e38f), hi1 = hi0;
    for (int j = 0; j < 13; j++) {
      Pair h = Q6_Wsf_vcvt_Vhf(((const V *)(q + 416 * i))[j]);
      Pair r = Q6_W_vshuff_VVR(Q6_V_hi_W(h), Q6_V_lo_W(h), -4);
      V v0 = add(Q6_V_lo_W(r), t[78 + (2 * j) % 13]);
      V v1 = add(Q6_V_hi_W(r), t[78 + (2 * j + 1) % 13]);
      a[2 * j] = v0;
      a[2 * j + 1] = v1;
      if (j < 7)
        hi0 = Q6_Vsf_vmax_VsfVsf(hi0, v0);
      else
        hi1 = Q6_Vsf_vmax_VsfVsf(hi1, v0);
      if (j < 6)
        hi0 = Q6_Vsf_vmax_VsfVsf(hi0, v1);
      else
        hi1 = Q6_Vsf_vmax_VsfVsf(hi1, v1);
    }
    for (int d = 64; d >= 32; d >>= 1) {
      hi0 = Q6_Vsf_vmax_VsfVsf(hi0, Q6_V_vror_VR(hi0, d));
      hi1 = Q6_Vsf_vmax_VsfVsf(hi1, Q6_V_vror_VR(hi1, d));
    }
    V s0 = Q6_V_vzero(), s1 = s0;
    for (int j = 0; j < 13; j++) {
      V z0 = mul(sub(a[j], hi0), fill(1.44269504f)),
        z1 = mul(sub(b[j], hi1), fill(1.44269504f));
      Pair e = Q6_Wsf_vcvt_Vhf(q10pow(Q6_Vhf_vcvt_VsfVsf(z0, z1)));
      a[j] = Q6_V_lo_W(e);
      b[j] = Q6_V_hi_W(e);
      s0 = add(s0, mul(a[j], t[91 + j]));
      s1 = add(s1, mul(b[j], t[91 + j]));
    }
    V scale0 = mul(inv(sum_levels(s0)), fill(4096)),
      scale1 = mul(inv(sum_levels(s1)), fill(4096));
    for (int j = 0; j < 13; j++) {
      a[j] = mul(a[j], scale0);
      b[j] = mul(b[j], scale1);
    }
  }
}

inline void sample_boxes(const Level *img, const float *xyz, const float *m,
                         const float *norm, const float *cam, Half *y, int n,
                         int id, int ns) {
  for (int j = id; j < n; j += ns)
    dual_row(img, 13, xyz + 96 * j, m, norm + 416 * j, cam, y + j * 256);
}
