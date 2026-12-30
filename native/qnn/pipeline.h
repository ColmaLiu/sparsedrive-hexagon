#pragma once
#include "engine.h"
#include <arm_neon.h>
static sd::Engine engine;
static sd::Pyramids pyramid;
static Worker camera[2];
#include "HTP/QnnHtpMem.h"
#ifdef CUSTOM
constexpr int batch = 3;
#else
constexpr int batch = 1;
#endif
// Map the three views per lane directly into the custom head inputs.
struct Region {
  void *base;
  uint64_t total, offset;
};
static Region regions[24];
struct View {
  Qnn_Tensor_t in, out[4];
  void *input, *outputs[4];
  int c, group;
  uint32_t dims[5][4];
  void *tensor(Worker &w, Qnn_Tensor_t &t, int k) {
    REQUIRE(t.v1.rank == 4 && t.v1.dimensions[0] == 1);
    memcpy(dims[k], t.v1.dimensions, 16);
    dims[k][0] = group;
    t.v1.dimensions = dims[k];
    return bindmem(w.ctx, t);
  }
  void init(int i, View *all) {
    c = i;
    int first = batch == 3 ? i % 2 : i;
    group = i == first ? batch : 0;
    View &owner = all[first];
    int index = (i - first) / 2;
    Worker &w = camera[i % 2];
    auto &info = graph->graphInfoV1;
    in = info.graphInputs[0];
    int n = count(in);
    REQUIRE(n == 710 * 262 * 3 &&
            in.v1.dataType == QNN_DATATYPE_UFIXED_POINT_8);
    input = group ? tensor(w, in, 0) : (uint8_t *)owner.input + n * index;
    for (int j = 0; j < 4; j++) {
      out[j] = info.graphOutputs[j];
      int l = out[j].v1.name[1] - '2';
      REQUIRE(l >= 0 && l < 4);
      int bytes = count(out[j]);
      REQUIRE(bytes == 256 * (176 >> l) * (64 >> l) &&
              out[j].v1.dataType == QNN_DATATYPE_UFIXED_POINT_8);
      outputs[j] = group ? tensor(w, out[j], j + 1)
                         : (uint8_t *)owner.outputs[j] + bytes * index;
      regions[4 * i + l] = {owner.outputs[j], uint64_t(bytes) * owner.group,
                            uint64_t(bytes) * index};
      auto enc = out[j].v1.quantizeParams.scaleOffsetEncoding;
      REQUIRE(enc.scale > 0 && enc.scale <= .51f && enc.offset >= -152 &&
              enc.offset <= -103);
      pyramid.quant[c][l] = {enc.scale, enc.offset};
      pyramid.u[c][l] = (uint8_t *)outputs[j];
    }
  }
  static void *convert(void *arg) {
    auto &v = *(View *)arg;
    pack((uint8_t *)v.input, images[v.c]);
    return nullptr;
  }
};
static View views[6];
static void *lookup(const sd::Arg *list, const char *name) {
  while (list->key) {
    if (strcmp(list->key, name) == 0)
      return list->data;
    list++;
  }
  fprintf(stderr, "Unexpected tensor %s\n", name);
  abort_run(20);
}
static inline void half_copy(__fp16 *__restrict__ dst,
                             const float *__restrict__ src, int n) {
  int j = 0;
  for (; j + 7 < n; j += 8) {
    float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + j)),
                hi = vcvt_f16_f32(vld1q_f32(src + j + 4));
    vst1q_f16(dst + j, vcombine_f16(lo, hi));
  }
  for (; j < n; j++)
    dst[j] = src[j];
}
static inline void float_copy(float *__restrict__ dst,
                              const __fp16 *__restrict__ src, int n) {
  int j = 0;
  for (; j + 7 < n; j += 8) {
    auto v = vld1q_f16(src + j);
    vst1q_f32(dst + j, vcvt_f32_f16(vget_low_f16(v)));
    vst1q_f32(dst + j + 4, vcvt_f32_f16(vget_high_f16(v)));
  }
  for (; j < n; j++)
    dst[j] = src[j];
}
struct Block {
  char name[32];
  Qnn_ContextHandle_t ctx;
  Qnn_GraphHandle_t executable;
  QnnSystemContext_Handle_t system;
  void *area;
  size_t size;
  unsigned ni, no;
  int id;
  Qnn_Tensor_t in[32], out[8];
  void *src[32], *dst[8];
  void load(const char *root, const char *tag, int side) {
    REQUIRE(strlen(tag) < sizeof name);
    strcpy(name, tag);
    id = side;
    char path[180];
    snprintf(path, sizeof path, "%s/%s.bin", root, name);
    int fd = open(path, O_RDONLY);
    REQUIRE(fd >= 0);
    size = lseek(fd, 0, SEEK_END);
    area = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    REQUIRE(area != MAP_FAILED);
    Q(s.systemContextCreate(&system));
    const QnnSystemContext_BinaryInfo_t *info;
    Qnn_ContextBinarySize_t len;
    Q(s.systemContextGetBinaryInfo(system, area, size, &info, &len));
    REQUIRE(info->version == 3 && info->contextBinaryInfoV3.numGraphs == 1);
    auto &gi = info->contextBinaryInfoV3.graphs[0].graphInfoV3;
    REQUIRE(!strcmp(gi.graphName, name));
    Q(q.contextCreateFromBinary(backend, camera[id].dev, nullptr, area, size,
                                &ctx, nullptr));
    Q(q.graphRetrieve(ctx, gi.graphName, &executable));
    ni = gi.numGraphInputs;
    no = gi.numGraphOutputs;
    REQUIRE(ni <= 32 && no <= 8);
    for (unsigned j = 0; j < ni; j++)
      in[j] = gi.graphInputs[j];
    for (unsigned j = 0; j < no; j++) {
      out[j] = gi.graphOutputs[j];
      dst[j] = bindmem(ctx, out[j]);
    }
  }
  static void *launch(void *ptr) {
    auto &b = *(Block *)ptr;
    execute(b.id, b.executable, b.in, b.ni, b.out, b.no);
    return nullptr;
  }
  void call(const sd::Arg *from, const sd::Arg *to) {
    for (unsigned i = 0; i < ni; i++) {
      if (!src[i])
        continue; // bound directly to another graph's output
      auto key = in[i].v1.name;
      void *a = lookup(from, key);
      int n = count(in[i]);
      auto dt = in[i].v1.dataType;
      REQUIRE(dt == QNN_DATATYPE_FLOAT_16 || dt == QNN_DATATYPE_FLOAT_32);
      if (!strcmp(key, "front")) {
        if (dt == QNN_DATATYPE_FLOAT_16)
          memcpy(src[i], a, n * 2);
        else
          float_copy((float *)src[i], (__fp16 *)a, n);
      } else if (dt == QNN_DATATYPE_FLOAT_16)
        half_copy((__fp16 *)src[i], (float *)a, n);
      else
        memcpy(src[i], a, n * 4);
    }
    launch(this);
    for (unsigned i = 0; i < no; i++) {
      auto key = out[i].v1.name;
      void *b = lookup(to, key);
      int n = count(out[i]);
      auto dt = out[i].v1.dataType;
      REQUIRE(dt == QNN_DATATYPE_FLOAT_16 || dt == QNN_DATATYPE_FLOAT_32);
      if (!strcmp(key, "row") || !strcmp(key, "cam")) {
        REQUIRE(dt == QNN_DATATYPE_FLOAT_16);
        memcpy(b, &dst[i], sizeof(void *));
      } else if (dt == QNN_DATATYPE_FLOAT_16)
        float_copy((float *)b, (__fp16 *)dst[i], n);
      else
        memcpy(b, dst[i], 4 * n);
    }
  }
};
static Block blocks[128];
static int nblocks;
static Block *load(const char *name, int device, const char *root = ".") {
  REQUIRE(nblocks < 128);
  Block *b = blocks + nblocks++;
  b->load(root, name, device);
  for (unsigned i = 0; i < b->ni; i++)
    b->src[i] = bindmem(b->ctx, b->in[i]);
  return b;
}
#ifdef CUSTOM
#include "custom/branches.h"
#else
#include "split.h"
#endif
#include "teardown.h"
// 451 rows on each cDSP. Row 450 occurs twice and only the second copy
// is retained. All 51 object keys and 10 map keys are shared, read-only.
struct Part {
  Block *block;
  sd::Arg in[10], out[3];
  void init(Block *b, const sd::Arg *from, float *x, float *ego, int start) {
    block = b;
    int width[] = {256, 11, 1024, 44, 4, 0, 0, 0, 0};
    for (int j = 0; j < 9; j++)
      in[j] = {from[j].key, (float *)from[j].data + start * width[j]};
    in[9] = {};
    out[0] = {"combined", x};
    out[1] = {"ego", ego};
    out[2] = {};
  }
  static void *launch(void *u) {
    auto &p = *(Part *)u;
    p.block->call(p.in, p.out);
    return nullptr;
  }
};
static Block *left, *right;
static void split_joint(const sd::Arg *in, const sd::Arg *out) {
  Part a, b;
  static float first[451][256], unused[256];
  float *x = (float *)lookup(out, "combined");
  a.init(left, in, *first, unused, 0);
  b.init(right, in, x + 450 * 256, (float *)lookup(out, "ego"), 450);
  partner.run(Part::launch, &b);
  Part::launch(&a);
  partner.join();
  memcpy(x, first, 450 * 256 * sizeof(float));
}
#include "motion.h"
static void dispatch(int id, const char *name, const sd::Arg *in,
                     const sd::Arg *out) {
#ifndef CUSTOM
  if (name[0] == 'd' && name[1] >= '3') {
    if (name[2] == 'a') {
      split_attention(name[1] - '0', in);
      return;
    }
    if (name[2] == 'b') {
      split_post(name[1] - '0', in, out);
      return;
    }
  }
#endif
  if (!strcmp(name, "joint")) {
    if (engine.packed)
      motion.run(in, out);
    else
      split_joint(in, out);
    return;
  }
  if (!strcmp(name, "trajectory") && engine.packed) {
    motion.scatter();
    return;
  }
  if (name[0] == 'd' || name[0] == 'm')
    id = 1 - id;
  for (int i = 0; i < nblocks; i++)
    if (!strcmp(blocks[i].name, name) && blocks[i].id == id) {
      blocks[i].call(in, out);
      return;
    }
  fprintf(stderr, "no block %s\n", name);
  abort_run(8);
}
static void pixels(__fp16 *__restrict__ y, const void *__restrict__ data,
                   Qnn_Tensor_t &tensor) {
  int n = count(tensor);
  auto &t = tensor.v1;
  auto so = t.quantizeParams.scaleOffsetEncoding;
  REQUIRE(t.quantizeParams.quantizationEncoding ==
          QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  for (int i = 0; i < n; i += 8) {
    uint16x8_t x = vmovl_u8(vld1_u8((const uint8_t *)data + i));
    auto convert = [&](uint16x4_t a) {
      auto v = vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(a)),
                         vdupq_n_s32(so.offset));
      return vcvt_f16_f32(vmulq_n_f32(vcvtq_f32_s32(v), so.scale));
    };
    vst1q_f16(y + i, vcombine_f16(convert(vget_low_u16(x)),
                                  convert(vget_high_u16(x))));
  }
}
static void *image_work(void *arg) {
  Worker &w = *(Worker *)arg;
  for (int c = w.id; c < 6; c += 2 * batch) {
    auto &v = views[c];
    for (int u = c; u < c + 2 * batch; u += 2) {
      if (u < 2)
        View::convert(views + u);
      else
        samplers[u - 2].join();
    }
    execute(w.id, w.g, &v.in, 1, v.out, 4);
    if (!c)
      for (int j = 0; j < 4; j++)
        if (v.out[j].v1.name[1] == '5')
          pixels(pyramid.front[0], v.outputs[j],
                 graph->graphInfoV1.graphOutputs[j]);
  }
  samplers[5 - w.id].join();
#ifndef CUSTOM
  if (!w.id)
    engine.map.project_queries(1, "m0a");
  else
    engine.det.project_queries(0, "d0a");
#endif
  return nullptr;
}
static void open_encoder() {
  const char *imagepath = "../common/encoder.bin";
  int fd = open(imagepath, O_RDONLY);
  REQUIRE(fd >= 0);
  bytes = lseek(fd, 0, SEEK_END);
  binary = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  REQUIRE(binary != MAP_FAILED);
  auto &sh = cam_system;
  Q(s.systemContextCreate(&sh));
  const QnnSystemContext_BinaryInfo_t *meta;
  Qnn_ContextBinarySize_t msize;
  Q(s.systemContextGetBinaryInfo(sh, binary, bytes, &meta, &msize));
  REQUIRE(meta->version == 3);
  graph = meta->contextBinaryInfoV3.graphs;
}
static double cpu_time() {
  timespec t;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return t.tv_sec * 1000. + t.tv_nsec * 1e-6;
}
static int evaluate() {
  double init = now();
  if (niter)
    open_encoder();
  for (int i = 0; i < ndev; i++)
    camera[i].init(i);
#ifdef CUSTOM
  register_ops();
  if (!niter) {
    check_package();
    shutdown_graphs();
    free_graph_memory();
    return 0;
  }
#endif
  for (int i = 0; i < 6; i++) {
    images[i] = (float *)malloc(pix * 4);
    REQUIRE(images[i]);
    views[i].init(i, views);
  }
  load_branches();
  load("ego", 0, "../common");
  load("trajectory", 0, "../common");
  left = load("history", 0, "../common");
  right = load("history", 1, "../common");
  for (int i = 0; i < 2; i++)
    motion.side[i] = load("motion", i, "../common");
  engine.init("../common/static.bin", dispatch);
  partner.start();
  allocate_pool();
  printf("setup_ms %.6f\n", now() - init);
  FILE *f = fopen("outputs.raw", "wb");
  REQUIRE(f);
  sd::Output result;
  sd::Meta m;
  for (int r = 0; r < niter; r++) {
    char path[90];
    snprintf(path, sizeof path, "../../inputs/frame%03d.bin", r);
    FILE *file = fopen(path, "rb");
    REQUIRE(file && fread(&m, sizeof m, 1, file) == 1);
    for (int i = 0; i < 6; i++)
      REQUIRE(fread(images[i], 4, pix, file) == pix);
    REQUIRE(fgetc(file) == EOF);
    fclose(file);
    longest[0] = longest[1] = 0;
    double cpu = cpu_time();
    double start = now();
    engine.begin(m, pyramid);
    samplers[4].run(sd::Detection::prepare, &engine.det);
    samplers[5].run(sd::Lines::prepare, &engine.map);
    for (int c = 2; c < 6; c++)
      samplers[c - 2].run(View::convert, &views[c]);
    partner.run(image_work, &camera[1]);
    image_work(&camera[0]);
    partner.join();
#ifndef CUSTOM
    sd::pool.begin();
#endif
    engine.perceive();
#ifndef CUSTOM
    sd::pool.end();
#endif
    engine.predict();
    engine.finish(result);
    double latency = now() - start;
    cpu = cpu_time() - cpu;
    printf("cpu %d %.6f\n", r, cpu);
    printf("e2e %d %.6f %.6f %.6f\n", r, latency, longest[0], longest[1]);
    REQUIRE(fwrite(&result, sizeof result, 1, f) == 1);
  }
  REQUIRE(!fclose(f));
#ifndef CUSTOM
  buddy.stop();
#endif
  partner.stop();
  release_pool();
  shutdown_graphs();
  free_graph_memory();
  for (auto p : images)
    free(p);
  return 0;
}
