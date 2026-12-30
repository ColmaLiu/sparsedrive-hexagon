#pragma once
#include "preload.h"
static remote_handle64 package[2];
static int loaded;
static void register_ops() {
  for (int id = 0; id < 2; id++) {
    REQUIRE(
        preload_open(id ? preload_URI CDSP1_DOMAIN : preload_URI CDSP_DOMAIN,
                     &package[id]) == 0);
    ++loaded;
    REQUIRE(preload_bind(package[id]) == 0);
  }
  Q(q.backendRegisterOpPackage(backend, "libSparseDrive.so", "mapProvider",
                               "HTP"));
}

static void check_package() {
  float a[320], d[320], y[320];
  sd::Arg in[] = {{"anchors", a}, {"delta", d}, {}},
          out[] = {{"updated", y}, {}};
  for (int i = 0; i < 320; i++) {
    a[i] = i - 160;
    d[i] = 0.25f;
  }
  for (int id = 0; id < 2; id++) {
    auto *b = load("check", id);
    b->call(in, out);
    for (int i = 0; i < 320; i++)
      REQUIRE(y[i] == a[i] + d[i]);
    printf("check cDSP%d 320 values matched, %.6f ms\n", id, longest[id]);
  }
}

// Stage 3 reads stage 2 outputs and the same feature regions and history.
struct Segment {
  Block *block;
  void *input[32];
  void *find(const char *key) {
    for (unsigned j = 0; j < block->no; j++)
      if (!strcmp(block->out[j].v1.name, key))
        return block->dst[j];
    REQUIRE(false);
    return nullptr;
  }
  void open(int side, const char *name, bool det, Segment *prev) {
    REQUIRE(nblocks < 128);
    block = blocks + nblocks++;
    block->load(".", name, side);
    auto &ctx = block->ctx;
    auto in = block->in;
    for (unsigned i = 0; i < block->ni; i++) {
      auto &v = in[i].v1;
      const char *k = v.name;
      void *p = nullptr;
      int feature = -1;
      if (*k == 'f') {
        int j = 0;
        for (auto s = k + 1; *s; s++) {
          REQUIRE(*s >= '0' && *s <= '9');
          j = 10 * j + *s - 48;
        }
        REQUIRE(j < 24 && count(in[i]) == (2883584 >> (j % 4 * 2)));
        feature = j;
        p = pyramid.u[j / 4][j % 4];
        auto q = pyramid.quant[j / 4][j % 4];
        auto e = v.quantizeParams.scaleOffsetEncoding;
        REQUIRE(v.dataType == QNN_DATATYPE_UFIXED_POINT_8 &&
                e.offset == q.offset && e.scale == q.scale);
      } else if (prev) {
        const char *c = k + det;
        if (*c == 'a' || *c == 'x')
          p = prev->find(*c == 'a' ? "ao" : "xo");
        else
          for (int j = 0; j < prev->block->ni; j++)
            if (!strcmp(k, prev->block->in[j].v1.name)) {
              p = prev->input[j];
              REQUIRE(count(in[i]) == count(prev->block->in[j]));
              break;
            }
        REQUIRE(p);
      }

      if (!p)
        p = block->src[i] = bindmem(ctx, in[i]);
      else {
        Qnn_MemDescriptor_t d = QNN_MEM_DESCRIPTOR_INIT;
        d.memShape = {v.rank, v.dimensions, nullptr};
        d.dataType = v.dataType;
        QnnMemHtp_Descriptor_t custom = {};
        if (feature >= 0) {
          auto &s = regions[feature];
          REQUIRE(s.offset + count(in[i]) <= s.total &&
                  p == (uint8_t *)s.base + s.offset);
          custom.type = QNN_HTP_MEM_SHARED_BUFFER;
          custom.size = s.total;
          custom.sharedBufferConfig = {to_fd(s.base), s.offset};
          REQUIRE(custom.sharedBufferConfig.fd >= 0);
          d.memType = QNN_MEM_TYPE_CUSTOM;
          d.customInfo = &custom;
        } else {
          d.memType = QNN_MEM_TYPE_ION;
          d.ionInfo.fd = to_fd(p);
          REQUIRE(d.ionInfo.fd >= 0);
        }

        v.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
        Q(q.memRegister(ctx, &d, 1, &v.memHandle));
      }
      input[i] = p;
    }
  }
};
struct Chain {
  Segment part[2][2];
  void init(bool det, int id) {
    for (int w = 0; w < 2; w++)
      for (int j = 0; j < 2; j++) {
        char key[32];
        snprintf(key, sizeof key, "%s_%s_%d", det ? "detect" : "map",
                 w ? "recurrent" : "reset", j);
        part[w][j].open(id, key, det, j ? &part[w][0] : nullptr);
      }
  }
  template <bool det, typename Branch> void compute(Branch &b) {
    auto s = b.s;
    auto p = part[s->warm];
    float info[] = {s->valid && s->dt != 0 ? s->dt : .5f, float(s->valid)};
    for (unsigned i = 0; i < p->block->ni; i++)
      if (p->block->src[i]) {
        auto k = p->block->in[i].v1.name;
        auto v = p->input[i];
        if (!strcmp(k, "proj0"))
          memcpy(v, s->meta->proj, 288);
        else if (!strcmp(k, "info0"))
          memcpy(v, info, 8);
        else if (!strcmp(k, "valid0"))
          memcpy(v, info + 1, 4);
        else if (!strcmp(k, "prior0"))
          memcpy(v, b.prior, sizeof b.prior);
        else if (!strcmp(k, "dt0") || !strcmp(k, "temp0"))
          half_copy((__fp16 *)v, b.temp[0], sizeof b.temp / 4);
        else if (!strcmp(k, "da0") || !strcmp(k, "a0"))
          memcpy(v, b.a, sizeof b.a);
        else if (!strcmp(k, "dx0") || !strcmp(k, "x0"))
          half_copy((__fp16 *)v, b.x[0], sizeof b.x / 4);
        else
          REQUIRE(false);
      }
    for (int j = 0; j < 2; j++)
      Block::launch(p[j].block);
    auto &last = p[1];
    float_copy(b.x[0], (__fp16 *)last.find("xo"), sizeof b.x / 4);
    memcpy(b.a, last.find("ao"), sizeof b.a);

    float_copy(b.cls[0], (__fp16 *)last.find("cls"), sizeof b.cls / 4);
    if (det)
      float_copy(b.quality[0], (__fp16 *)last.find("qual"),
                 sizeof b.quality / 4);
    if (s->valid) {
      auto idx = (const float *)p[0].find("indices");
      int n = det ? 900 : 100;
      for (int j = 0; j < n; j++) {
        int k = int(idx[j]);
        REQUIRE(k >= -(det ? 600 : 33) && k < n);
        b.source[j] = k < 0 ? b.bank[-1 - k] : n + k;
      }
    }
  }
};
static Chain boxes, lines;
static void load_branches() {
  boxes.init(true, 1);
  lines.init(false, 0);
  sd::perception_graphs[0] = [](void *p) {
    boxes.compute<true>(*(sd::Detection *)p);
  };
  sd::perception_graphs[1] = [](void *p) {
    lines.compute<false>(*(sd::Lines *)p);
  };
}
