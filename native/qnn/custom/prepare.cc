#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpGraph.h"
#include "QnnInterface.h"
#include "QnnOpDef.h"
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>
using namespace std;
#define Q(x)                                                                   \
  do {                                                                         \
    auto rc = (x);                                                             \
    if (rc) {                                                                  \
      fprintf(stderr, "line %d: %s = %llu, code %u\n", __LINE__, #x,           \
              (unsigned long long)rc, unsigned(rc & 65535));                   \
      _Exit(3);                                                                \
    }                                                                          \
  } while (0)
#define NEED(x)                                                                \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "line %d: %s\n", __LINE__, #x);                          \
      exit(4);                                                                 \
    }                                                                          \
  } while (0)
static QNN_INTERFACE_VER_TYPE q;
static Qnn_GraphHandle_t graph;
using Tensor = Qnn_Tensor_t;
static deque<string> names;
static deque<vector<uint32_t>> dims;
static float scales[4];
static int offsets[4];
#include <map>
using Shape = vector<unsigned>;
using Param = Qnn_Param_t;
constexpr auto F = QNN_DATATYPE_FLOAT_32, H = QNN_DATATYPE_FLOAT_16,
               U = QNN_DATATYPE_UINT_32;
constexpr auto A = QNN_TENSOR_TYPE_APP_WRITE, B = QNN_TENSOR_TYPE_APP_READ,
               C = QNN_TENSOR_TYPE_STATIC, N = QNN_TENSOR_TYPE_NATIVE;
static deque<vector<unsigned char>> storage;
static map<string, Tensor> constants;
static int counter;
static string scope = "m";
static vector<Tensor> features;
static Tensor make(string name, Shape sh, Qnn_DataType_t dt = H,
                   Qnn_TensorType_t type = N, const void *data = nullptr,
                   int l = -1) {
  Tensor t = QNN_TENSOR_INIT;
  names.push_back(name.empty() ? scope + "_" + to_string(++counter) : name);
  dims.push_back(sh);
  auto &v = t.v1;
  v.name = names.back().c_str();
  v.type = type;
  v.rank = sh.size();
  v.dimensions = dims.back().data();
  v.dataType = dt;
  if (l >= 0) {
    v.dataType = QNN_DATATYPE_UFIXED_POINT_8;
    v.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
    v.quantizeParams.quantizationEncoding =
        QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
    v.quantizeParams.scaleOffsetEncoding = {scales[l], offsets[l]};
  }
  v.memType = (type == A || type == B) ? QNN_TENSORMEMTYPE_MEMHANDLE
                                       : QNN_TENSORMEMTYPE_RAW;
  if (type == C) {
    unsigned n = dt == H ? 2 : 4;
    for (auto d : sh)
      n *= d;
    storage.emplace_back(n);
    auto p = storage.back().data();
    memcpy(p, data, n);
    v.clientBuf = {p, n};
  }
  Q(q.tensorCreateGraphTensor(graph, &t));

  return t;
}
static Shape shape(const Tensor &t) {
  return Shape(t.v1.dimensions, t.v1.dimensions + t.v1.rank);
}
static Tensor wt(string key, Shape s) {
  if (constants.count(key)) {
    auto w = constants.at(key);
    NEED(shape(w) == s);
    return w;
  }
  size_t count = 1;
  for (auto d : s)
    count *= d;
  vector<uint16_t> data(count);
  auto f = fopen(("weights/" + key).c_str(), "rb");
  if (!f)
    fprintf(stderr, "missing %s\n", key.c_str());
  NEED(f && fread(data.data(), 2, count, f) == count && fgetc(f) == EOF);
  fclose(f);
  return constants[key] = make("", s, H, C, data.data());
}
static Param scalar(const char *key, unsigned value, Qnn_DataType_t type = U) {
  Param p = QNN_PARAM_INIT;
  p.paramType = QNN_PARAMTYPE_SCALAR;
  p.name = key;
  p.scalarParam.dataType = type;
  p.scalarParam.uint32Value = value;
  return p;
}
static Param real(const char *key, float x) {
  auto p = scalar(key, 0, F);
  p.scalarParam.floatValue = x;
  return p;
}
static Param arrayp(const char *key, Shape values, Shape dims = {},
                    Qnn_DataType_t dt = U) {
  if (dims.empty())
    dims = {unsigned(values.size())};
  Param p = QNN_PARAM_INIT;
  p.paramType = QNN_PARAMTYPE_TENSOR;
  p.name = key;
  p.tensorParam = make("", dims, dt, C, values.data());
  return p;
}
static void emit(const char *type, vector<Tensor> xs, vector<Tensor> ys,
                 vector<Param> ps = {}, const char *pkg = "qti.aisw") {
  Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
  auto name = ys[0].v1.name;
  op.v1 = {name,
           pkg,
           type,
           unsigned(ps.size()),
           ps.empty() ? nullptr : ps.data(),
           unsigned(xs.size()),
           xs.data(),
           unsigned(ys.size()),
           ys.data()};
  auto rc = q.graphAddNode(graph, op);
  if (rc) {
    fprintf(stderr, "%s %s failed %u\n", name, type, unsigned(rc & 65535));
    exit(3);
  }
}
static Tensor op(const char *type, vector<Tensor> xs, Shape s,
                 vector<Param> ps = {}, Qnn_DataType_t dt = H, string name = "",
                 Qnn_TensorType_t kind = N) {
  auto r = make(name, s, dt, kind);
  emit(type, xs, {r}, ps);
  return r;
}
static Tensor cast(Tensor x, Qnn_DataType_t dt) {
  return op("Cast", {x}, shape(x), {}, dt);
}
static Tensor rs(Tensor x, Shape s, string name = "",
                 Qnn_TensorType_t kind = N) {
  return op("Reshape", {x}, s, {}, x.v1.dataType, name, kind);
}
static Tensor add(Tensor x, Tensor y, string name = "",
                  Qnn_TensorType_t kind = N) {
  return op("ElementWiseAdd", {x, y}, shape(x), {}, x.v1.dataType, name, kind);
}
static Tensor mul(Tensor x, Tensor y) {
  return op("ElementWiseMultiply", {x, y}, shape(x));
}
static Tensor relu(Tensor x) { return op("Relu", {x}, shape(x)); }
static Tensor prefix(Tensor, unsigned);
static Tensor fc(Tensor x, string key, unsigned out = 256, bool bias = true,
                 string name = "", Qnn_TensorType_t kind = N) {
  auto s = shape(x);
  NEED(s.size() == 2);
  vector<Tensor> z = {x, wt(key + ".weight", {out, s.back()})};
  if (bias)
    z.push_back(wt(key + ".bias", {out}));
  return op("FullyConnected", z, {s[0], out}, {}, H, name, kind);
}
static Tensor norm(Tensor x, string key) {
  auto s = shape(x);
  return op(
      "LayerNorm",
      {x, wt(key + ".weight", {s.back()}), wt(key + ".bias", {s.back()})}, s,
      {arrayp("axes", {unsigned(s.size() - 1)}), real("epsilon", 1.e-5f)});
}
static Tensor mlp(Tensor x, string key) {
  for (int i : {0, 3})
    x = norm(relu(fc(x, key + "." + to_string(i))),
             key + "." + to_string(i + 2));
  return x;
}
static Tensor trans(Tensor x, Shape perm) {
  Shape s;
  for (auto j : perm)
    s.push_back(shape(x)[j]);
  return op("Transpose", {x}, s, {arrayp("perm", perm)});
}
static Tensor prefix(Tensor x, unsigned n) {
  auto d = shape(x)[1];
  return op(
      "StridedSlice", {x}, {n, d},
      {arrayp("ranges", {0, n, 1, 0, d, 1}, {2, 3}, QNN_DATATYPE_INT_32)});
}
static Tensor cat(Tensor a, Tensor b) {
  return op("Concat", {a, b}, {shape(a)[0], shape(a)[1] + shape(b)[1]},
            {scalar("axis", 1)});
}
static Tensor attention(Tensor x, Tensor e, Tensor t, Tensor p, string key) {
  unsigned n = shape(x)[0], m = shape(t)[0];
  auto qe = add(x, e), ke = !strcmp(x.v1.name, t.v1.name) ? qe : add(t, p);
  auto Q = trans(rs(fc(qe, key + ".q"), {n, 8, 32}), {1, 0, 2}),
       K = trans(rs(fc(ke, key + ".k"), {m, 8, 32}), {1, 2, 0});
  auto V = trans(rs(fc(t, key + ".v"), {m, 8, 32}), {1, 0, 2});
  auto scale = static_cast<_Float16>(1.f / sqrtf(32.f));
  Q = mul(Q, make("", {1}, H, C, &scale));
  auto score = op("MatMul", {Q, K}, {8, n, m});
  auto prob =
      op("Softmax", {score}, {8, n, m}, {real("beta", 1.f), scalar("axis", 2)});
  auto result = op("MatMul", {prob, V}, {8, n, 32});
  return add(x, fc(rs(trans(result, {1, 0, 2}), {n, 256}), key + ".out_proj"));
}
static Tensor custom(string tag, vector<Tensor> xs, Shape dims,
                     Qnn_DataType_t dt, string desc) {
  auto r = make(scope + desc, dims, dt);
  emit(tag.c_str(), xs, {r}, {}, "MapQ");
  return r;
}
static void build_map(unsigned first, unsigned last, unsigned n, bool cold) {
  auto x = make("x" + to_string(first), {n, 256}, H, A),
       a = make("a" + to_string(first), {1, n, 1, 40}, F, A);
  auto M = make("proj0", {1, 6, 3, 4}, F, A);
  auto proj = rs(cast(M, H), {6, 12});
  Tensor t = {}, prior = {};
  bool warm = !cold;
  if (warm) {
    t = make("temp0", {33, 256}, H, A);
    if (first <= 1)
      prior = make("prior0", {1, 33, 1, 40}, F, A);
  }
  for (int i = 0; i < 24; i++) {
    int l = i % 4;
    features.push_back(make("f" + to_string(i), {1, 64u >> l, 176u >> l, 256},
                            H, A, nullptr, l));
  }
  string root = "head.map_head.";
  auto layer = [&](int j) { return root + "layers." + to_string(j); };
  auto enc = [&](Tensor a) {
    return mlp(rs(cast(a, H), {shape(a)[1], 40}),
               root + "anchor_encoder.pos_fc");
  };
  for (int i = first; i <= last; i++) {
    scope = "m" + to_string(i);
    int j = 7 * i + 2;
    auto path = layer(j);
    Tensor e = enc(a);
    if (i > 0) {
      Tensor tp = cold ? e : i == 1 ? enc(prior) : prefix(e, 33);
      x = attention(x, e, cold ? x : t, tp, layer(j - 3) + ".attn");
    }
    x = norm(attention(x, e, x, e, layer(j - 2) + ".attn"), layer(j - 1));
    auto camera = fc(mlp(proj, path + ".camera_encoder"), path + ".weights_fc",
                     9600, false);
    auto xe = add(x, e);
    auto offset = fc(x, path + ".kps_generator.learnable_fc", 600);
    auto cam = custom("Cameras", {rs(cast(camera, F), {1, 6, 300, 32})},
                      {1, 8, 300, 32}, F, "_cam");
    // Pad only the 100-row weight projection to a multiple of 32.
    vector<uint16_t> zero(28 * 256);
    auto pad = make("", {28, 256}, H, C, zero.data());
    auto padded = op("Concat", {xe, pad}, {128, 256}, {scalar("axis", 0)});
    auto row = prefix(fc(padded, path + ".weights_fc", 9600), n);
    auto weights = rs(row, {1, n, 300, 32});
    vector<Tensor> z = {a, rs(cast(offset, F), {1, n, 1, 600}), M, weights,
                        cam};
    z.insert(z.end(), features.begin(), features.end());
    auto agg = rs(custom("RowMix", z, {1, n, 1, 256}, H, "_mix0"), {n, 256});
    string ff = layer(j + 1), r = layer(j + 3);
    auto v = norm(cat(fc(agg, path + ".output_proj"), x), ff + ".pre_norm");
    auto y = fc(relu(fc(v, ff + ".layers.0.0", 1024)), ff + ".layers.1");
    x = norm(add(y, fc(v, ff + ".identity_fc")), layer(j + 2));
    y = add(x, e);
    for (int k : {0, 5})
      y = norm(relu(fc(relu(fc(y, r + ".layers." + to_string(k))),
                       r + ".layers." + to_string(k + 2))),
               r + ".layers." + to_string(k + 4));
    auto delta =
        mul(fc(y, r + ".layers.10", 40), wt(r + ".layers.11.scale", {40}));
    bool lastout = i == last && (i != 0 || cold);
    auto next = make(lastout ? "ao" : scope + "_upd", {1, n, 1, 40}, F,
                     lastout ? B : N);
    emit("Update", {a, rs(delta, {1, n, 1, 40})}, {next}, {}, "MapQ");
    if (i == 0 && !cold) {
      NEED(n == 100);
      auto score = fc(mlp(x, r + ".cls_layers"), r + ".cls_layers.6", 3);
      auto ao = make(i == last ? "ao" : "selectedA", {1, n, 1, 40}, F,
                     i == last ? B : N),
           xo = make("selectedX", {1, n, 1, 256});
      auto ids = make("indices", {1, n, 1, 1}, F, B);
      auto valid = make("valid0", {1, 1, 1, 1}, F, A);
      emit("Bank",
           {next, rs(x, {1, n, 1, 256}), rs(score, {1, n, 1, 3}), prior,
            rs(t, {1, 33, 1, 256}), valid},
           {ao, xo, ids}, {}, "MapQ");
      next = ao;
      x = rs(xo, {n, 256});
    }
    a = next;
    if (i == 5)
      fc(mlp(x, r + ".cls_layers"), r + ".cls_layers.6", 3, true, "cls", B);
  }
  rs(x, {n, 256}, "xo", B);
}
static Tensor core_graph(Tensor q, Tensor k, Tensor v, unsigned h,
                         unsigned chunk) {
  auto n = shape(q)[0], m = shape(k)[0];
  unsigned d = h * 64;
  vector<Tensor> parts;
  auto qh = trans(rs(q, {n, h, 64}), {1, 0, 2}),
       kh = trans(rs(k, {m, h, 64}), {1, 2, 0}),
       vh = trans(rs(v, {m, h, 64}), {1, 0, 2});
  auto alpha = static_cast<_Float16>(.125f);
  auto scale = make("", {1}, H, C, &alpha);
  for (unsigned i = 0; i < n; i += chunk) {
    unsigned rows = min(chunk, n - i);
    auto slice = op("StridedSlice", {qh}, {h, rows, 64},
                    {arrayp("ranges", {0, h, 1, i, i + rows, 1, 0, 64, 1},
                            {3, 3}, QNN_DATATYPE_INT_32)});
    auto z = op("MatMul", {mul(slice, scale), kh}, {h, rows, m});
    auto p = op("Softmax", {z}, {h, rows, m},
                {real("beta", 1.f), scalar("axis", 2)});
    parts.push_back(op("MatMul", {p, vh}, {h, rows, 64}));
  }
  auto y = parts.size() == 1
               ? parts[0]
               : op("Concat", parts, {h, n, 64}, {scalar("axis", 1)});
  return rs(trans(y, {1, 0, 2}), {n, d});
}
static Tensor position(Tensor anchors) {
  unsigned n = shape(anchors)[1];
  auto a = rs(cast(anchors, H), {n, 11});
  vector<Tensor> parts;
  unsigned start = 0;
  for (string title : {"pos", "size", "yaw", "vel"}) {
    unsigned stop = start + (title == "yaw" ? 2 : 3),
             width = title == "pos"   ? 128
                     : title == "vel" ? 64
                                      : 32;
    auto u = op("StridedSlice", {a}, {n, stop - start},
                {arrayp("ranges", {0, n, 1, start, stop, 1}, {2, 3},
                        QNN_DATATYPE_INT_32)});
    string key = "head.det_head.anchor_encoder." + title + "_fc.";
    for (unsigned j : {0, 3, 6, 9})
      u = norm(relu(fc(u, key + to_string(j), width)), key + to_string(j + 2));
    parts.push_back(u);
    start = stop;
  }
  return op("Concat", parts, {n, 256}, {scalar("axis", 1)});
}
static Tensor detection_attention(Tensor x, Tensor e, Tensor t, Tensor tp,
                                  string key, bool temporal, bool cold) {
  auto q = cat(x, e), kv = temporal && !cold ? cat(t, tp) : q;
  auto src = temporal && !cold ? t : x;
  auto v =
      temporal && cold ? kv : fc(src, "head.det_head.fc_before", 512, false);
  auto qq = fc(q, key + ".q", 512), kk = fc(kv, key + ".k", 512),
       vv = fc(v, key + ".v", 512);
  scope += temporal ? 'T' : 'S';
  auto z = core_graph(qq, kk, vv, 8, 160);
  return fc(add(fc(z, key + ".out_proj", 512), q), "head.det_head.fc_after",
            256, false);
}
static void detection(unsigned first, unsigned last, unsigned n, bool cold) {
  NEED(first <= last && last < 6 && !(n % 2) && n <= 900);
  auto x = make("dx" + to_string(first), {n, 256}, H, A);
  auto a = make("da" + to_string(first), {1, n, 1, 11}, F, A);
  auto M = make("proj0", {1, 6, 3, 4}, F, A), proj = rs(cast(M, H), {6, 12});
  auto info = make("info0", {1, 1, 1, 2}, F, A);
  Tensor t = {}, prior = {};
  if (!cold) {
    t = make("dt0", {600, 256}, H, A);
    if (first <= 1)
      prior = make("prior0", {1, 600, 1, 11}, F, A);
  }
  for (int j = 0; j < 24; j++) {
    unsigned l = j % 4;
    features.push_back(make("f" + to_string(j), {1, 64u >> l, 176u >> l, 256},
                            H, A, nullptr, l));
  }
  auto layer = [](int k) { return "head.det_head.layers." + to_string(k); };

  for (int i = first; i <= last; i++) {
    scope = "d" + to_string(i);
    int j = 7 * i;
    auto e = position(a);
    if (i) {
      auto tp = cold ? e : i == 1 ? position(prior) : prefix(e, 600);
      x = detection_attention(x, e, t, tp, layer(j - 3) + ".attn", true, cold);
      x = norm(
          detection_attention(x, e, x, e, layer(j - 2) + ".attn", false, false),
          layer(j - 1));
    }
    string path = layer(j), ff = layer(j + 1), r = layer(j + 3);
    auto camera = fc(mlp(proj, path + ".camera_encoder"), path + ".weights_fc",
                     416, false);
    auto cam = custom("BoxCam", {rs(cast(camera, F), {1, 6, 13, 32})},
                      {1, 8, 13, 32}, F, "_boxcam");
    auto offset = fc(x, path + ".kps_generator.learnable_fc", 18);
    auto w = fc(add(x, e), path + ".weights_fc", 416);
    float table[21];
    FILE *f =
        fopen(("weights/" + path + ".kps_generator.fix_scale").c_str(), "rb");
    NEED(f && fread(table, 4, 21, f) == 21);
    fclose(f);
    float axis[96] = {};
    for (int k = 0; k < 21; k++)
      axis[k % 3 * 32 + k / 3] = table[k];
    auto fix = make("", {1, 3, 1, 32}, F, C, axis);
    auto xyz = custom("Pts", {a, rs(cast(offset, F), {1, n, 1, 18}), fix},
                      {1, n, 3, 32}, F, "_pts");
    auto probs = custom("BoxNorm", {rs(w, {1, n, 13, 32}), cam}, {1, n, 13, 32},
                        F, "_norm");
    vector<Tensor> z = {xyz, M, probs, cam};
    z.insert(z.end(), features.begin(), features.end());
    auto agg = rs(custom("BoxMix", z, {1, n, 1, 256}, H, "_boxmix"), {n, 256});
    auto v = norm(cat(fc(agg, path + ".output_proj"), x), ff + ".pre_norm");
    auto y = fc(relu(fc(v, ff + ".layers.0.0", 1024)), ff + ".layers.1");
    x = norm(add(y, fc(v, ff + ".identity_fc")), layer(j + 2));
    auto plus = add(x, e);
    y = plus;
    for (int k : {0, 5})
      y = norm(relu(fc(relu(fc(y, r + ".layers." + to_string(k))),
                       r + ".layers." + to_string(k + 2))),
               r + ".layers." + to_string(k + 4));
    auto delta =
        mul(fc(y, r + ".layers.10", 11), wt(r + ".layers.11.scale", {11}));
    bool select = !i && !cold;
    bool final = i == last && !select;
    auto next =
        make(final ? "ao" : scope + "_boxupd", {1, n, 1, 11}, F, final ? B : N);
    emit("BoxUpd", {a, rs(delta, {1, n, 1, 11}), info}, {next}, {}, "MapQ");
    if (select) {
      NEED(n == 900);
      auto cls = fc(mlp(x, r + ".cls_layers"), r + ".cls_layers.6", 10);
      auto ao = make(i == last ? "ao" : "ba", {1, n, 1, 11}, F,
                     i == last ? B : N),
           xo = make("bx", {1, n, 1, 256});
      auto ids = make("indices", {1, n, 1, 1}, F, B);
      emit("Pick",
           {next, rs(x, {1, n, 1, 256}), rs(cls, {1, n, 1, 10}), prior,
            rs(t, {1, 600, 1, 256}), info},
           {ao, xo, ids}, {}, "MapQ");
      next = ao;
      x = rs(xo, {n, 256});
    }
    a = next;
    if (i == 5) {
      fc(mlp(x, r + ".cls_layers"), r + ".cls_layers.6", 10, true, "cls", B);
      fc(mlp(plus, r + ".quality_layers"), r + ".quality_layers.6", 2, true,
         "qual", B);
    }
  }
  rs(x, {n, 256}, "xo", B);
}
static void msg(const char *fmt, QnnLog_Level_t lev, uint64_t stamp,
                va_list a) {
  vfprintf(stderr, fmt, a);
  fprintf(stderr, "\n");
}
int main(int argc, char **argv) {
  NEED(argc == 2);
  string mode = argv[1];
  FILE *grids = fopen("levels.bin", "rb");
  NEED(grids && fread(scales, sizeof scales, 1, grids) == 1 &&
       fread(offsets, sizeof offsets, 1, grids) == 1 && fgetc(grids) == EOF);
  fclose(grids);
  const QnnInterface_t **api;
  uint32_t count = 0;
  Q(QnnInterface_getProviders(&api, &count));
  NEED(count);
  q = api[0]->QNN_INTERFACE_VER_NAME;
  Qnn_LogHandle_t log;
  Q(q.logCreate(msg, QNN_LOG_LEVEL_WARN, &log));
  Qnn_BackendHandle_t be;
  Q(q.backendCreate(log, nullptr, &be));
  Q(q.backendRegisterOpPackage(be, "./libMapHost.so", "mapProvider", nullptr));
  QnnHtpDevice_CustomConfig_t devs[2] = {};
  devs[0].option = QNN_HTP_DEVICE_CONFIG_OPTION_SOC;
  devs[0].socModel = 52;
  devs[1].option = QNN_HTP_DEVICE_CONFIG_OPTION_ARCH;
  devs[1].arch = {0, QNN_HTP_DEVICE_ARCH_V73};
  QnnDevice_Config_t cfg[2] = {};
  for (int i = 0; i < 2; i++) {
    cfg[i].option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
    cfg[i].customConfig = devs + i;
  }
  const QnnDevice_Config_t *dc[] = {cfg, cfg + 1, nullptr};
  Qnn_DeviceHandle_t dev;
  Q(q.deviceCreate(log, dc, &dev));
  Qnn_ContextHandle_t ctx;
  Q(q.contextCreate(be, dev, nullptr, &ctx));
  QnnHtpGraph_CustomConfig_t opts[3] = {};
  opts[0].option = QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE_IN_MB;
  opts[0].vtcmSizeInMB = 8;
  opts[1].option = QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS;
  opts[1].numHvxThreads = 4;
  opts[2].option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
  opts[2].optimizationOption = {
      QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG, 3.f};
  QnnGraph_Config_t gc[3] = {};
  for (int i = 0; i < 3; i++) {
    gc[i].option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
    gc[i].customConfig = opts + i;
  }
  const QnnGraph_Config_t *gcfg[] = {gc, gc + 1, gc + 2, nullptr};
  Q(q.graphCreate(ctx, mode.c_str(), gcfg, &graph));
  if (mode == "check") {
    auto a = make("anchors", {1, 8, 1, 40}, F, A);
    auto d = make("delta", {1, 8, 1, 40}, H, A);
    auto y = make("updated", {1, 8, 1, 40}, F, B);
    emit("Update", {a, d}, {y}, {}, "MapQ");
  } else {
    unsigned first = mode.back() == '0' ? 0 : 3;
    bool reset = mode.find("reset") != string::npos;
    if (mode.find("map") == 0)
      build_map(first, first + 2, 100, reset);
    else
      detection(first, first + 2, 900, reset);
  }
  Q(q.graphFinalize(graph, nullptr, nullptr));
  uint64_t bytes = 0, actual = 0;
  Q(q.contextGetBinarySize(ctx, &bytes));
  NEED(bytes < 160 * 1024 * 1024);
  vector<char> blob(bytes);
  Q(q.contextGetBinary(ctx, blob.data(), bytes, &actual));
  auto f = fopen(("bins/" + mode + ".bin").c_str(), "wb");
  NEED(f && fwrite(blob.data(), 1, actual, f) == actual);
  fclose(f);
  printf("wrote %s %llu\n", mode.c_str(), (unsigned long long)actual);
  Q(q.contextFree(ctx, nullptr));
  Q(q.deviceFree(dev));
  Q(q.backendFree(be));
  Q(q.logFree(log));
}
