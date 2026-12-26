#ifndef TL_SPARSEDRIVE_REFINEMENT
#define TL_SPARSEDRIVE_REFINEMENT

TL_HEXAGON_IEEE_ARITHMETIC static inline void
sd_prediction(float *out, const half *src, const float *bias, int base,
              int rows, int width) {
  for (int i = 0; i < 64 && base + i < rows; i += 2) {
    for (int j = 0; j < width; j += 32) {
      auto pair = tl_hvx_convert_hf_to_sf(reinterpret_cast<const HVX_Vector *>(
          src)[(i >> 5) * 32 + (i & 31) / 2 + j / 2]);
      auto b = tl_hvx_load<true>(bias + j);
      auto store = [&](HVX_Vector x, int r) TL_HEXAGON_IEEE_ARITHMETIC -> void {
        tl_hvx_store_bytes(out + r * width + j, tl_hvx_add_sf(x, b),
                           4 * (width - j < 32 ? width - j : 32));
      };
      store(Q6_V_lo_W(pair), base + i);
      if (base + i + 1 < rows)
        store(Q6_V_hi_W(pair), base + i + 1);
    }
  }
}
#endif
