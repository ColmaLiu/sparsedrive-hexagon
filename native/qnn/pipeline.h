#pragma once
#include "engine.h"
#include <arm_neon.h>
static sd::Engine engine;
static sd::Pyramids pyramid;
static Worker camera[2];

// Detection and map sampling overlap. Serialize graph calls on a shared DSP.
static pthread_mutex_t graph_mutex = PTHREAD_MUTEX_INITIALIZER;
static void *lookup(const sd::Arg *list, const char *name) {
  while (list->key) {
    if (strcmp(list->key, name) == 0)
      return list->data;
    list++;
  }
  fprintf(stderr, "Unexpected tensor %s\n", name);
  exit(20);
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
  Qnn_Tensor_t in[16], out[16];
  void *src[16], *dst[16];
  void load(const char *tag, int side = 0) {
    REQUIRE(strlen(tag) < sizeof name);
    strcpy(name, tag);
    id = (ndev == 2 && (tag[0] == 'm' || side));
    char path[180];
    snprintf(path, sizeof path, "contexts/%s.bin", name);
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
    REQUIRE(ni <= 16 && no <= 16);
    for (unsigned j = 0; j < ni; j++) {
      in[j] = gi.graphInputs[j];
      REQUIRE(in[j].v1.dataType == QNN_DATATYPE_FLOAT_16);
      src[j] = bindmem(ctx, in[j]);
    }
    for (unsigned j = 0; j < no; j++) {
      out[j] = gi.graphOutputs[j];
      REQUIRE(out[j].v1.dataType == QNN_DATATYPE_FLOAT_16);
      dst[j] = bindmem(ctx, out[j]);
    }
  }
  void release() {
    for (unsigned i = 0; i < ni; i++) {
      Q(q.memDeRegister(&in[i].v1.memHandle, 1));
      free_rpc(src[i]);
    }
    for (unsigned i = 0; i < no; i++) {
      Q(q.memDeRegister(&out[i].v1.memHandle, 1));
      free_rpc(dst[i]);
    }
    Q(q.contextFree(ctx, nullptr));
    Q(s.systemContextFree(system));
    munmap(area, size);
  }
  void call(const sd::Arg *from, const sd::Arg *to) {
    for (unsigned i = 0; i < ni; i++) {
      auto key = in[i].v1.name;
      void *a = lookup(from, key);
      int n = count(in[i]);
      if (!strcmp(key, "front"))
        memcpy(src[i], a, n * 2);
      else
        half_copy((__fp16 *)src[i], (float *)a, n);
    }
    if (ndev == 1)
      pthread_mutex_lock(&graph_mutex);
    double t = now();
    Q(q.graphExecute(executable, in, ni, out, no, nullptr, nullptr));
    double ms = now() - t;
    if (ms >= 40) {
      fprintf(stderr, "slow block %s %.3f\n", name, ms);
      exit(7);
    }
    if (ndev == 1)
      pthread_mutex_unlock(&graph_mutex);
    for (unsigned i = 0; i < no; i++) {
      auto key = out[i].v1.name;
      void *b = lookup(to, key);
      int n = count(out[i]);
      if (!strcmp(key, "weights"))
        memcpy(b, &dst[i], sizeof(void *));
      else
        float_copy((float *)b, (__fp16 *)dst[i], n);
    }
  }
};
static Block blocks[40];
static int nblocks;
#ifdef BOARD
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
#endif
static void dispatch(int id, const char *name, const sd::Arg *in,
                     const sd::Arg *out) {
#ifdef BOARD
  if (!strcmp(name, "joint")) {
    split_joint(in, out);
    return;
  }
#endif
  for (int i = 0; i < nblocks; i++)
    if (strcmp(blocks[i].name, name) == 0) {
      REQUIRE(blocks[i].id == id);
      blocks[i].call(in, out);
      return;
    }
  fprintf(stderr, "no block %s\n", name);
  exit(8);
}
static void pixels(__fp16 *__restrict__ y, const void *__restrict__ data,
                   Qnn_Tensor_t &tensor) {
  int n = count(tensor);
  auto &t = tensor.v1;
  auto so = t.quantizeParams.scaleOffsetEncoding;
  if (t.dataType == QNN_DATATYPE_FLOAT_16) {
    memcpy(y, data, n * 2);
    return;
  }
  REQUIRE(t.quantizeParams.quantizationEncoding ==
          QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
  for (int i = 0; i < n; i += 8) {
    uint16x8_t x = t.dataType == QNN_DATATYPE_UFIXED_POINT_8
                       ? vmovl_u8(vld1_u8((const uint8_t *)data + i))
                       : vld1q_u16((const uint16_t *)data + i);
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
  for (int c = w.id; c < 6; c += ndev) {
    encode(w.input, w.in, images[c]);
    double t = now();
    Q(q.graphExecute(w.g, &w.in, 1, w.out, 4, nullptr, nullptr));
    double ms = now() - t;
    if (ms >= 40) {
      fprintf(stderr, "slow image %.3f\n", ms);
      exit(7);
    }
    for (int j = 0; j < 4; j++) {
      int l = w.out[j].v1.name[1] - '2';
      REQUIRE(l >= 0 && l < 4);
      pixels(pyramid.p[c][sd::start[l]], w.outputs[j], w.out[j]);
    }
  }
  return nullptr;
}
static int evaluate(const char *imagepath, const char *output) {
  for (int c = 0; c < 6; c++) {
    images[c] = (float *)malloc(pix * 4);
    REQUIRE(images[c]);
  }
  int fd = open(imagepath, O_RDONLY);
  REQUIRE(fd >= 0);
  bytes = lseek(fd, 0, SEEK_END);
  binary = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  REQUIRE(binary != MAP_FAILED);
  QnnSystemContext_Handle_t sh;
  Q(s.systemContextCreate(&sh));
  const QnnSystemContext_BinaryInfo_t *meta;
  Qnn_ContextBinarySize_t msize;
  Q(s.systemContextGetBinaryInfo(sh, binary, bytes, &meta, &msize));
  REQUIRE(meta->version == 3);
  graph = meta->contextBinaryInfoV3.graphs;
  for (int i = 0; i < ndev; i++) {
    camera[i].init(i);
  }
  for (char kind : {'d', 'm'})
    for (int i = 0; i < 6; i++)
      for (char suffix : {'a', 'b', 'c'}) {
        if (!i && suffix == 'c')
          continue;
        char name[] = {kind, char('0' + i), suffix, 0};
        blocks[nblocks++].load(name);
      }
#ifdef BOARD
  for (auto name : {"ego", "trajectory"})
    blocks[nblocks++].load(name);
  left = blocks + nblocks++;
  right = blocks + nblocks++;
  left->load("joint451");
  right->load("joint451", 1);
#else
  blocks[nblocks++].load("trajectory");
  blocks[nblocks++].load("together");
#endif
  engine.init("models/static.bin", dispatch, ndev);
  partner.start();
  allocate_pool();
  FILE *f = fopen(output, "wb");
  REQUIRE(f);
  sd::Output result;
  sd::Meta m;
  for (int r = 0; r < niter; r++) {
    char path[80];
    snprintf(path, sizeof(path), "inputs/frame%03d.bin", r);
    FILE *file = fopen(path, "rb");
    REQUIRE(file && fread(&m, sizeof m, 1, file) == 1);
    for (int i = 0; i < 6; i++)
      REQUIRE(fread(images[i], 4, pix, file) == pix);
    REQUIRE(fgetc(file) == EOF);
    fclose(file);
    double start = now();
    if (ndev == 2) {
      partner.run(image_work, &camera[1]);
      image_work(&camera[0]);
      partner.join();
    } else
      image_work(&camera[0]);
    engine.perceive(m, pyramid);
    engine.predict();
    engine.finish(result);
    double latency = now() - start;

    printf("e2e %d %.6f\n", r, latency);
    REQUIRE(fwrite(&result, sizeof result, 1, f) == 1);
  }
  REQUIRE(!fclose(f));
  for (auto image : images)
    free(image);
  partner.stop();
  release_pool();
  for (int j = nblocks - 1; j >= 0; j--)
    blocks[j].release();
  for (int i = ndev - 1; i >= 0; i--) {
    camera[i].release();
  }
  Q(s.systemContextFree(sh));
  Q(q.deviceFreePlatformInfo(nullptr, plat));
  Q(q.backendFree(backend));
  munmap(binary, bytes);
  return 0;
}
