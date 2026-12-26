#ifndef TL_SPARSEDRIVE_GEOMETRY
#define TL_SPARSEDRIVE_GEOMETRY

// The short projections start from a 3x4 camera matrix or 20 map points.
// Pack two rows at once, zero extending the reduction axis to the tiled width.
template <int Stride>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_embed_rows(half *dst, float *scales, const float *x, int base, int rows) {
  constexpr int count = Stride == 16 ? 12 : 40;
  for (int i = 0; i < 64; i += 2) {
    auto out =
        reinterpret_cast<HVX_Vector *>(dst) + (i / 32) * 64 + (i % 32) / 2;
    float scale[2] = {1.f, 1.f};
    if constexpr (Stride == 40) {
      for (int t = 0; t < 2; t++) {
        int r = base + i + t;
        if (r < rows)
          scale[t] = sd_position_scale<40>(x + r * Stride);
        tl_hvx_store<true>(scales + (i + t) * 32, tl_hvx_splat_f(scale[t]));
      }
    }
    for (int j = 0; j < 4; j++) {
      auto read = [&](int r) TL_HEXAGON_IEEE_ARITHMETIC -> HVX_Vector {
        int left = count - j * 32;
        if (r >= rows || left <= 0)
          return Q6_V_vzero();
        auto src = x + r * Stride + j * 32;
        auto v = left >= 32 ? tl_hvx_loadu(src)
                            : Q6_V_vmux_QVV(Q6_Q_vsetq_R(left * 4),
                                            tl_hvx_load_bytes(src, left * 4),
                                            Q6_V_vzero());
        if constexpr (Stride == 40) {
          float s = scale[r - base - i];
          if (s > 1.f)
            v = tl_hvx_mul_sf(v, tl_hvx_splat_f(1.f / s));
        }
        return v;
      };
      out[j * 16] = tl_hvx_convert_sf_to_hf(read(base + i), read(base + i + 1));
    }
  }
}

template <int Stride>
TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_embed_layer(half *z, float *out, const half *tile, const float *scales,
               const float *params, int base, int rows, int layer) {
  sd_anchor_layer<256>(z, out, tile, Stride == 40 ? scales : nullptr, params,
                       base, rows, 64, layer, layer);
}
#endif
