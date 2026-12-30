#pragma once
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <math.h>
#include <stdint.h>
using V = HVX_Vector;
using Pair = HVX_VectorPair;
using Half = __fp16;
inline V fill(float x) {
  union {
    float f;
    int i;
  } a = {x};
  return Q6_V_vsplat_R(a.i);
}
inline V add(V a, V b) { return Q6_Vsf_vadd_VsfVsf(a, b); }
inline V mul(V a, V b) { return Q6_Vsf_vmpy_VsfVsf(a, b); }
inline V sub(V a, V b) { return Q6_Vsf_vsub_VsfVsf(a, b); }
inline V inv(V x) {
  V t = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), x);
  for (int i = 0; i < 3; i++)
    t = mul(t, sub(fill(2), mul(x, t)));
  return t;
}
// Only for shifted, nonpositive logits. Split x/log(2) with round-to-nearest.
inline V expneg(V x) {
  x = Q6_Vsf_vmax_VsfVsf(fill(-80), x);
  V bias = fill(12582912.0f);
  V code = add(mul(x, fill(1.44269504f)), bias);
  V f = sub(x, mul(sub(code, bias), fill(.69314718056f)));
  V power = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(code, Q6_V_vsplat_R(127)), 23);
  V y = fill(1.f / 120);
  y = add(fill(1.f / 24), mul(y, f));
  y = add(fill(1.f / 6), mul(y, f));
  y = add(fill(.5f), mul(y, f));
  y = add(fill(1), mul(y, f));
  return mul(power, add(fill(1), mul(f, y)));
}
inline void cam_table(const float *in, float *out, int p, int id, int workers) {
  auto src = (const V *)in;
  auto v = (V *)out;
  for (int b = id; b < p; b += workers) {
    V hi = src[b];
    for (int c = 1; c < 6; c++)
      hi = Q6_Vsf_vmax_VsfVsf(hi, src[b + c * p]);
    V sum = Q6_V_vzero();
    for (int c = 0; c < 6; c++) {
      V t = expneg(sub(src[b + c * p], hi));
      v[c * p + b] = t;
      sum = add(sum, t);
    }
    v[6 * p + b] = hi;
    v[7 * p + b] = sum;
  }
}
inline void normalize(const float *in, const float *cam, float *out, int n,
                      int p, int id, int workers) {
  auto q = (const V *)in;
  auto t = (const V *)cam;
  auto dest = (V *)out;
  for (int i = id; i < n; i += workers) {
    int a = p * i;
    V hi = fill(-3.e38f);
    for (int j = 0; j < p; j++) {
      V z = add(q[a + j], t[j + 6 * p]);
      dest[a + j] = z;
      hi = Q6_Vsf_vmax_VsfVsf(hi, z);
    }
    hi = Q6_Vsf_vmax_VsfVsf(hi, Q6_V_vror_VR(hi, 64));
    hi = Q6_Vsf_vmax_VsfVsf(hi, Q6_V_vror_VR(hi, 32));
    V sum = Q6_V_vzero();
    for (int j = 0; j < p; j++) {
      V e = expneg(sub(dest[a + j], hi));
      dest[a + j] = e;
      sum = add(sum, mul(e, t[7 * p + j]));
    }
    sum = add(sum, Q6_V_vror_VR(sum, 64));
    sum = add(sum, Q6_V_vror_VR(sum, 32));
    V scale = mul(inv(sum), fill(4096));
    for (int j = 0; j < p; j++)
      dest[a + j] = mul(dest[a + j], scale);
  }
}
