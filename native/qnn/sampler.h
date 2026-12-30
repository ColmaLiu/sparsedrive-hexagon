// ARM sampling. Normalize the row and camera logits before visibility tests.
using Lane = float32x4_t;
struct Group {
  Lane lo, hi;
};
using HalfRow = Pixel[4][P][8];
HalfRow *row, *cam;
Group cam_exp[6][4 * P], cam_sum[4 * P];
static Lane exponential(Lane x) {
  // fp32 range reduction, degree five on [-log(2)/2,log(2)/2].
  x = vmaxq_f32(vdupq_n_f32(-80), vminq_f32(vdupq_n_f32(80), x));
  auto k = vrndnq_f32(vmulq_n_f32(x, 1.44269504089f));
  x = vfmsq_n_f32(x, k, .693145751953125f);
  x = vfmsq_n_f32(x, k, 1.42860676533e-6f);
  auto y = vfmaq_n_f32(vdupq_n_f32(1.f / 24), x, 1.f / 120);
  y = vfmaq_f32(vdupq_n_f32(1.f / 6), x, y);
  y = vfmaq_f32(vdupq_n_f32(.5f), x, y);
  y = vfmaq_f32(vdupq_n_f32(1), x, y);
  y = vfmaq_f32(vdupq_n_f32(1), x, y);
  auto bits = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127)), 23);
  return vmulq_f32(vreinterpretq_f32_s32(bits), y);
}
static Group expand(const Pixel *p) {
  auto z = vld1q_f16(p);
  return {vcvt_f32_f16(vget_low_f16(z)), vcvt_f32_f16(vget_high_f16(z))};
}
static Group ex(const Pixel *p) {
  auto r = expand(p);
  return {exponential(r.lo), exponential(r.hi)};
}
void prep() {
  REQUIRE(row && cam);
  // Sum over *all* cameras before visibility. No change in denominator.
  memset(cam_sum, 0, sizeof cam_sum);
  for (int c = 0; c < 6; c++)
    for (int j = 0; j < 4 * P; j++) {
      Group f = cam_exp[c][j] = ex(cam[c][j / P][j % P]);
      auto &s = cam_sum[j];
      s = {s.lo + f.lo, s.hi + f.hi};
    }
}
void integer(float *result, int used, const uint8_t **src, Group *coeff,
             const int *zero) {
  // Signed pixels are bounded by 152. For these four levels scale <= .51.
  // At 2^24, even 1.1 total probability plus 28800 rounding errors
  // fits in int32. NEON intermediate multiplies use modulo 2^32.
  alignas(64) uint32_t acc[256] = {};
  Lane scale = vdupq_n_f32(16777216.f);
  auto z0 = vdupq_n_s32(0), z1 = z0;
  for (int j = 0; j < used; j++) {
    if (j + 5 < used)
      for (int k = 0; k < 256; k += 64)
        __builtin_prefetch(src[j + 5] + k, 0, 1);
    auto v = coeff[j];
    auto a = vcvtnq_s32_f32(v.lo * scale), b = vcvtnq_s32_f32(v.hi * scale);
    z0 = vmlaq_n_s32(z0, a, zero[j]);
    z1 = vmlaq_n_s32(z1, b, zero[j]);
    alignas(16) int32_t w[8];
    vst1q_s32(w, a);
    vst1q_s32(w + 4, b);
    for (int g = 0; g < 8; g++) {
      uint16_t wt = w[g];
      for (int k = g * 32; k < g * 32 + 32; k += 16) {
        auto u = vld1q_u8(src[j] + k);
        auto l = vmovl_u8(vget_low_u8(u)), h = vmovl_high_u8(u);
        vst1q_u32(acc + k,
                  vmlal_n_u16(vld1q_u32(acc + k), vget_low_u16(l), wt));
        vst1q_u32(acc + k + 4, vmlal_high_n_u16(vld1q_u32(acc + k + 4), l, wt));
        vst1q_u32(acc + k + 8,
                  vmlal_n_u16(vld1q_u32(acc + k + 8), vget_low_u16(h), wt));
        vst1q_u32(acc + k + 12,
                  vmlal_high_n_u16(vld1q_u32(acc + k + 12), h, wt));
      }
      if (w[g] >= 65536) {
        for (int k = g * 32; k < g * 32 + 32; k += 8) {
          auto hi = vmulq_n_u16(vmovl_u8(vld1_u8(src[j] + k)), w[g] >> 16);
          vst1q_u32(acc + k, vaddq_u32(vld1q_u32(acc + k),
                                       vshll_n_u16(vget_low_u16(hi), 16)));
          vst1q_u32(acc + k + 4, vaddq_u32(vld1q_u32(acc + k + 4),
                                           vshll_high_n_u16(hi, 16)));
        }
      }
    }
  }
  int32_t bias[8];
  vst1q_s32(bias, z0);
  vst1q_s32(bias + 4, z1);
  auto norm = vdupq_n_f32(1) / scale;
  for (int f = 0; f < 256; f += 4) {
    auto x = vaddq_s32(vreinterpretq_s32_u32(vld1q_u32(acc + f)),
                       vdupq_n_s32(bias[f / 32]));
    vst1q_f32(result + f, vcvtq_f32_s32(x) * norm);
  }
}
void rows(int begin, int stop) {
  constexpr int cap = 6 * 4 * 4 * P;
  alignas(64) const uint8_t *src[cap];
  alignas(64) Group coef[cap], r[4 * P];
  int zeros[cap], active[16 * P];
  int16_t slot[14960] = {};
  for (int i = begin; i < stop; i++) {
    Group den = {};
    for (int j = 0; j < 4 * P; j++) {
      Group g = r[j] = ex(row[i][j / P][j % P]);
      den.lo = vfmaq_f32(den.lo, g.lo, cam_sum[j].lo);
      den.hi = vfmaq_f32(den.hi, g.hi, cam_sum[j].hi);
    }
    Lane one = vdupq_n_f32(1);
    den = {one / den.lo, one / den.hi};
    for (auto &g : r) {
      g.lo *= den.lo;
      g.hi *= den.hi;
    }
    float *b = a[i], *sum = agg[i];
    memset(sum, 0, 256 * sizeof(float));
    float scale[3] = {};
    if (det)
      for (int k = 0; k < 3; k++)
        scale[k] = expf(b[k + 3]);
    float points[P][3];
    for (int p = 0; p < P; p++) {
      auto xyz = points[p];
      if (det) {
        float local[3];
        for (int k = 0; k < 3; k++)
          local[k] =
              scale[k] * (p < 7 ? s->w->fix[stage][p][k]
                                : sigmoid(offset[i][3 * (p - 7) + k]) - .5f);
        xyz[0] = b[0] + b[7] * local[0] - b[6] * local[1];
        xyz[1] = b[1] + b[6] * local[0] + b[7] * local[1];
        xyz[2] = b[2] + local[2];
      } else {
        static const float dz[] = {0, .5f, -.5f, 1, -1};
        xyz[0] = b[2 * (p / 15)] + offset[i][p * 2];
        xyz[1] = b[2 * (p / 15) + 1] + offset[i][p * 2 + 1];
        xyz[2] = -1.84023f + dz[p / 3 % 5];
      }
    }
    int total = 0;
    for (int c = 0; c < 6; c++) {
      int used = 0, nv = 0;
      struct Projection {
        float u, v;
        int p;
      };
      Projection hits[P];
      for (int p = 0; p < P; p++) {
        auto xyz = points[p];
        auto dot = [&](int r) {
          auto m = s->meta->proj[c] + 4 * r;
          return m[0] * xyz[0] + m[1] * xyz[1] + m[2] * xyz[2] + m[3];
        };
        float z = fmaxf(dot(2), 1.e-5f), u = dot(0) / z / 704,
              v = dot(1) / z / 256;
        if (u > 0 && u < 1 && v > 0 && v < 1)
          hits[nv++] = {u, v, p};
      }
      for (int h = 0; h < 4 * nv; h++) {
        int l = h % 4;
        auto proj = hits[h / 4];
        int p = proj.p;
        const int w = 176 >> l, height = 64 >> l;
        float fx = proj.u * w - .5f, fy = proj.v * height - .5f;
        int ix = (int)floorf(fx), iy = (int)floorf(fy);
        fx -= ix;
        fy -= iy;
        Group prob;
        auto u = r[l * P + p], v = cam_exp[c][l * P + p];
        auto z =
            vcombine_f16(vcvt_f16_f32(u.lo * v.lo), vcvt_f16_f32(u.hi * v.hi));
        prob = {vcvt_f32_f16(vget_low_f16(z)), vcvt_f32_f16(vget_high_f16(z))};
        auto scatter = [&](int x, int y, float w0) {
          if ((unsigned)x >= (unsigned)w || (unsigned)y >= (unsigned)height)
            return;
          int index = start[l] + y * w + x;
          int id = slot[index] - 1;
          if (id < 0) {
            active[used++] = index;
            id = total++;
            slot[index] = id + 1;
            coef[id] = Group{};
          }
          auto &v = coef[id];
          v.lo = vfmaq_n_f32(v.lo, prob.lo, w0);
          v.hi = vfmaq_n_f32(v.hi, prob.hi, w0);
        };
        scatter(ix, iy, (1 - fx) * (1 - fy));
        scatter(ix + 1, iy, fx * (1 - fy));
        scatter(ix, iy + 1, (1 - fx) * fy);
        scatter(ix + 1, iy + 1, fx * fy);
      }
      for (int j = 0; j < used; j++) {
        int index = active[j], id = slot[index] - 1;
        slot[index] = 0;
        int l = (index >= start[1]) + (index >= start[2]) + (index >= start[3]);
        auto q = s->fpn->quant[c][l];
        auto value = s->fpn->u[c][l] + 256 * (index - start[l]);
        auto &v = coef[id];
        src[id] = value;
        zeros[id] = q.offset;
        v.lo *= q.scale;
        v.hi *= q.scale;
      }
    }
    integer(sum, total, src, coef, zeros);
  }
}
void sample() {
  prep();
  pool.submit(
      !det, this, [](void *b, int l, int r) { ((Branch *)b)->rows(l, r); }, N);
}
