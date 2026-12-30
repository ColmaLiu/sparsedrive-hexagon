#include "provider.h"
#ifdef __hexagon__
#include "kernels.h"
static bool shape(const QHPI_Tensor *t, unsigned r, unsigned w, unsigned d) {
  auto x = qhpi_tensor_shape(t);
  return x.dims[0] == 1 && x.dims[1] == r && x.dims[2] == w && x.dims[3] == d;
}
static uint32_t compute(QHPI_RuntimeHandle *rt, uint32_t no, QHPI_Tensor **out,
                        uint32_t ni, const QHPI_Tensor *const *in) {
  if ((no != 1 && no != 2 && no != 3) ||
      (ni != 1 && ni != 2 && ni != 29 && ni != 6))
    return QHPI_Unsupported;
  unsigned id = qhpi_slice_number(rt), ns = qhpi_num_slices(rt);
  if (!ns || id >= ns)
    return QHPI_Unsupported;
  if (ns > 4)
    ns = 4;
  if (id >= ns)
    return QHPI_Success;
  unsigned n = qhpi_tensor_shape(in[0]).dims[1];
  if (n == 0 || n > 100)
    return QHPI_Unsupported;
  const float *a[6] = {};
  for (int i = 0; i < 6 && i < ni; i++) {
    a[i] = (const float *)qhpi_tensor_raw_data(in[i]);
    if (!a[i] || (uintptr_t(a[i]) & 127))
      return QHPI_Unsupported;
  }
  void *dst = qhpi_tensor_raw_data(out[0]);
  if (!dst || (uintptr_t(dst) & 127))
    return QHPI_Unsupported;
  if (ni == 6) {
    if (no != 3 || n != 100 || !shape(in[0], 100, 1, 40) ||
        !shape(in[1], 100, 1, 256) || !shape(in[2], 100, 1, 3) ||
        !shape(in[3], 33, 1, 40) || !shape(in[4], 33, 1, 256) ||
        !shape(in[5], 1, 1, 1) || !shape(out[0], 100, 1, 40) ||
        !shape(out[1], 100, 1, 256) || !shape(out[2], 100, 1, 1))
      return QHPI_Unsupported;
    if (id == 0)
      select_map(a[0], (const Half *)a[1], (const Half *)a[2], a[3],
                 (const Half *)a[4], a[5], (float *)dst,
                 (Half *)qhpi_tensor_raw_data(out[1]),
                 (float *)qhpi_tensor_raw_data(out[2]));
  } else if (ni == 2) {
    if (!shape(in[0], n, 1, 40) || !shape(in[1], n, 1, 40) ||
        !shape(out[0], n, 1, 40))
      return QHPI_Unsupported;
    update(a[0], (const Half *)a[1], (float *)dst, n, id, ns);
  } else if (ni == 1) {
    if (!shape(in[0], 6, 300, 32) || !shape(out[0], 8, 300, 32))
      return QHPI_Unsupported;
    cam_table(a[0], (float *)dst, 300, id, ns);
  } else {
    if (!shape(in[0], n, 1, 40) || !shape(in[1], n, 1, 600) ||
        !shape(in[2], 6, 3, 4) || !shape(in[3], n, 300, 32) ||
        !shape(in[4], 8, 300, 32) || !shape(out[0], n, 1, 256))
      return QHPI_Unsupported;
    Level img[24];
    for (int i = 0; i < 24; i++) {
      auto x = in[i + 5];
      int l = i % 4;
      auto src = (const uint8_t *)qhpi_tensor_raw_data(x);
      auto q = qhpi_tensor_quant_parameters(x);
      if (!src || (uintptr_t(src) & 127) || !shape(x, 64 >> l, 176 >> l, 256))
        return QHPI_Unsupported;
      img[i] = {src, 176 >> l, 64 >> l, q.zero_offset, q.stepsize};
    }
    if (no == 2) {
      if (!shape(out[1], 4, 300, 32))
        return QHPI_Unsupported;
      auto tmp = (float *)qhpi_tensor_raw_data(out[1]);
      if (!tmp || (uintptr_t(tmp) & 127))
        return QHPI_Unsupported;
      for (unsigned j = id; j < n; j += ns)
        row_mix(img, a[0] + 40 * j, a[1] + 600 * j, a[2],
                (const Half *)a[3] + 9600 * j, a[4], (Half *)dst + 256 * j,
                tmp + 9600 * id);
    } else
      return QHPI_Unsupported;
  }
  return QHPI_Success;
}

static uint32_t detect(QHPI_RuntimeHandle *rt, uint32_t no, QHPI_Tensor **out,
                       uint32_t ni, const QHPI_Tensor *const *in) {
  if ((ni != 1 && ni != 3 && ni != 6 && ni != 28 && ni != 2) ||
      no != (ni == 6 ? 3 : 1))
    return QHPI_Unsupported;
  unsigned id = ni == 6 ? 0 : qhpi_slice_number(rt),
           ns = ni == 6 ? 1 : qhpi_num_slices(rt);
  if (!ns || ns > 6 || id >= ns)
    return QHPI_Unsupported;
  const float *p[6] = {};
  float *y[3] = {};
  for (int i = 0; i < 6 && i < ni; i++) {
    p[i] = (const float *)qhpi_tensor_raw_data(in[i]);
    if (!p[i] || uintptr_t(p[i]) % 128)
      return QHPI_Unsupported;
  }
  for (int j = 0; j < no; j++) {
    y[j] = (float *)qhpi_tensor_raw_data(out[j]);
    if (!y[j] || uintptr_t(y[j]) % 128)
      return QHPI_Unsupported;
  }
  unsigned n = qhpi_tensor_shape(in[0]).dims[1];
  if (!n || n > 900)
    return QHPI_Unsupported;
  if (ni == 1) {
    if (!shape(in[0], 6, 13, 32) || !shape(out[0], 8, 13, 32))
      return QHPI_Unsupported;
    cam_table(p[0], y[0], 13, id, ns);
  } else if (ni == 2) {
    if (n % 2 || !shape(in[0], n, 13, 32) || !shape(in[1], 8, 13, 32) ||
        !shape(out[0], n, 13, 32))
      return QHPI_Unsupported;
    prep_norm((const Half *)p[0], p[1], y[0], n, id, ns);
  } else if (ni == 3 && shape(in[1], n, 1, 18)) {
    if (!shape(in[0], n, 1, 11) || !shape(in[2], 3, 1, 32) ||
        !shape(out[0], n, 3, 32))
      return QHPI_Unsupported;
    prep_pts(p[0], p[1], p[2], y[0], n, id, ns);
  } else if (ni == 3) {
    if (!shape(in[0], n, 1, 11) || !shape(in[1], n, 1, 11) ||
        !shape(in[2], 1, 1, 2) || !shape(out[0], n, 1, 11))
      return QHPI_Unsupported;
    box_update(p[0], (const Half *)p[1], p[2], y[0], n, id, ns);
  } else if (ni == 6) {
    if (n != 900 || !shape(in[0], n, 1, 11) || !shape(in[1], n, 1, 256) ||
        !shape(in[2], n, 1, 10) || !shape(in[3], 600, 1, 11) ||
        !shape(in[4], 600, 1, 256) || !shape(in[5], 1, 1, 2) ||
        !shape(out[0], n, 1, 11) || !shape(out[1], n, 1, 256) ||
        !shape(out[2], n, 1, 1))
      return QHPI_Unsupported;
    select_boxes(p[0], (const Half *)p[1], (const Half *)p[2], p[3],
                 (const Half *)p[4], p[5], y[0], (Half *)y[1], y[2]);
  } else {
    if (!shape(in[0], n, 3, 32) || !shape(in[1], 6, 3, 4) ||
        !shape(in[2], n, 13, 32) || !shape(in[3], 8, 13, 32) ||
        !shape(out[0], n, 1, 256))
      return QHPI_Unsupported;
    Level imgs[24];
    for (int j = 0; j < 24; j++) {
      int l = j % 4;
      auto src = (const uint8_t *)qhpi_tensor_raw_data(in[4 + j]);
      auto q = qhpi_tensor_quant_parameters(in[4 + j]);
      if (!src || uintptr_t(src) % 128 ||
          !shape(in[4 + j], 64 >> l, 176 >> l, 256))
        return QHPI_Unsupported;
      imgs[j] = {src, 176 >> l, 64 >> l, q.zero_offset, q.stepsize};
    }
    sample_boxes(imgs, p[0], p[1], p[2], p[3], (Half *)y[0], n, id, ns);
  }
  return QHPI_Success;
}

#else
// Host preparation needs matching contracts and rewrites, no HVX execution.
static uint32_t unavailable(QHPI_RuntimeHandle *, uint32_t, QHPI_Tensor **,
                            uint32_t, const QHPI_Tensor *const *) {
  return QHPI_Unsupported;
}
static constexpr auto compute = unavailable, detect = unavailable;
#endif

// Make per-worker scratch an internal graph edge so it resides in VTCM.
static const QHPI_Op *scratch(const QHPI_Op *op) {
  if (qhpi_op_num_outputs(op) != 1)
    return op;
  QHPI_OutputDef ys[2] = {qhpi_op_output(op, 0), {}};
  ys[1].type = QHPI_Float32;
  ys[1].shape = {4, {1, 4, 300, 32}};
  QHPI_OpRef xs[29];
  for (int j = 0; j < 29; j++)
    xs[j] = qhpi_op_input(op, j);
  return qhpi_op_create(op, qhpi_op_name(op), 29, xs, 2, ys);
}

extern "C" const char *qhpi_init() {
  static QHPI_Tensor_Signature_v1 inputs[count][29], outputs[count][3];
  static QHPI_Kernel_v1 kernels[count];
  static QHPI_OpInfo_v1 types[count];
  auto signature = [](char type) -> QHPI_Tensor_Signature_v1 {
    return {type == 'h'   ? QHPI_Float16
            : type == 'b' ? QHPI_QUInt8
                          : QHPI_Float32,
            QHPI_Layout_Flat4, QHPI_Storage_Direct,
            (unsigned char)(type == 'b' ? QHPI_MemLoc_DDR_Only
                                        : QHPI_MemLoc_TCM_Only)};
  };
  for (int i = 0; i < count; i++) {
    auto &op = ops[i];
    auto &k = kernels[i];
    k.function_name = op.function;
    k.function = i < 4 ? compute : detect;
    k.resources = QHPI_RESOURCE_HVX;
    k.multithreaded = strlen(op.arguments) != 6;
    int j = 0;
    for (auto p = op.arguments; *p; p++)
      inputs[i][j++] = signature(*p);
    for (int f = 0; f < op.features; f++)
      inputs[i][j++] = signature('b');
    k.min_inputs = j;
    k.input_signature = inputs[i];
    j = 0;
    for (auto p = op.results; *p; p++)
      outputs[i][j++] = signature(*p);
    if (!strcmp(op.name, "RowMix")) {
      types[i].late_rewrite = scratch;
      outputs[i][j++] = signature('f');
    }
    k.min_outputs = j;
    k.output_signature = outputs[i];
    types[i].name = op.qualified;
    types[i].num_kernels = 1;
    types[i].kernels = &k;
  }
  qhpi_register_ops_v1(count, types, "MapQ");
  return "MapQ";
}
