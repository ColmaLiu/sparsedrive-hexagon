#ifndef TL_SD_RGB8
#define TL_SD_RGB8
#include <tl_templates/hexagon/hvx_lanes.h>

// Four stride-two windows share thirteen RGB pixels of a row. Interleave
// byte pairs at distance twelve, then pairs at distance six.
static inline HVX_Vector sd_rgb4(const uint8_t *rgb, int r, int x,
                                 HVX_Vector fill) {
  HVX_Vector v = fill;
  if (unsigned(r) < 256) {
    const uint8_t *p = rgb + r * 704 * 3;
    if (x < 0) {
      v = Q6_V_vror_VR(tl_hvx_load_bytes(p, 30), 119);
      v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(9), fill, v);
    } else if (x == 693) {
      v = tl_hvx_load_bytes(p + x * 3, 33);
      v = Q6_V_vmux_QVV(Q6_Q_vsetq_R(33), v, fill);
    } else {
      v = tl_hvx_load_bytes(p + x * 3, 39);
    }
  }
  auto pair = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(v, 12), v, -1));
  return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(pair, 12), pair, -1));
}

// Adjacent convolution rows overlap in five of their seven input rows.
// Pack each source row once. The last tile has eight unused groups.
static inline void sd_stem8_rows(uint8_t *storage, const uint8_t *rgb,
                                 int worker, int zero) {
  auto *rows = reinterpret_cast<HVX_Vector *>(storage);
  // All rows start at an RGB triple, including the three-pixel halo.
  alignas(128) uint8_t pad[128] = {};
  for (int i = 0; i < 39; i += 3) {
    pad[i] = zero;
    pad[i + 1] = zero >> 8;
    pad[i + 2] = zero >> 16;
  }
  HVX_Vector fill = *reinterpret_cast<const HVX_Vector *>(pad);
  for (int y = 0; y < 71; ++y) {
    int row = worker * 64 + y - 5;
    for (int group = 0; group < 88; ++group)
      rows[y * 96 + group] = sd_rgb4(rgb, row, group * 8 - 3, fill);
    for (int group = 88; group < 96; ++group)
      rows[y * 96 + group] = Q6_V_vzero();
  }
}

static inline void sd_stem8_pack(uint8_t *a, const uint8_t *storage, int turn,
                                 int tile) {
  auto *src =
      reinterpret_cast<const HVX_Vector *>(storage) + turn * 192 + tile * 16;
  for (int i = 0; i < 16; ++i) {
    auto *dst = reinterpret_cast<HVX_Vector *>(a) + i;
    HVX_Vector r0 = src[i];
    HVX_Vector r1 = Q6_V_vror_VR(src[i + 96], 44);
    HVX_Vector r2 = Q6_V_vror_VR(src[i + 192], 88);
    HVX_Vector r3 = Q6_V_vror_VR(src[i + 288], 4);
    HVX_Vector r4 = Q6_V_vror_VR(src[i + 384], 48);
    HVX_Vector r5 = Q6_V_vror_VR(src[i + 480], 92);
    HVX_Vector r6 = Q6_V_vror_VR(src[i + 576], 8);
    dst[0] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(84), r0, r1);
    dst[16] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(124),
                            Q6_V_vmux_QVV(Q6_Q_vsetq_R(40), r1, r2), r3);
    dst[32] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(80), r3, r4);
    dst[48] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(120),
                            Q6_V_vmux_QVV(Q6_Q_vsetq_R(36), r4, r5), r6);
    dst[64] = Q6_V_vmux_QVV(Q6_Q_vsetq_R(76), r6, Q6_V_vzero());
  }
}
#endif
