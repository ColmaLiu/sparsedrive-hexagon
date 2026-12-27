// Sampling, temporal feedback and decoding on ARM. The dense blocks run on HTP.
#pragma once
#include "resident.h"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <time.h>
namespace sd {
using Pixel = __fp16;
inline void check(bool b, const char *msg) {
  if (!b) {
    fprintf(stderr, "failed: %s\n", msg);
    exit(11);
  }
}
inline float sigmoid(float a) { return 1.f / (1.f + expf(-a)); }
inline int argmax(const float *a, int n) {
  return int(std::max_element(a, a + n) - a);
}
inline void top(const float *a, int n, int k, int *idx) {
  // Same nth-element then sort convention as at::native::topk_impl_loop for
  // these K.
  for (int i = 0; i < n; i++)
    idx[i] = i;
  auto cmp = [=](int u, int v) { return a[u] > a[v]; };
  std::nth_element(idx, idx + k - 1, idx + n, cmp);
  std::sort(idx, idx + k - 1, cmp);
}
struct Arg {
  const char *key;
  void *data;
};
using Run = void (*)(int, const char *, const Arg *, const Arg *);
struct Meta {
  double stamp, pose[16], inv[16];
  float proj[6][12], command[3], pad;
};
struct Static {
  float dx[900][256], da[900][11], mx[100][256], ma[100][40];
  float ego[11], motion[10][6][12][2], plan[18][6][2], fix[6][7][3];
};
struct Pyramids {
  Pixel p[6][14960][256];
};
constexpr int start[4] = {0, 11264, 14080, 14784};
struct Engine;
struct Step {
  const Meta *meta;
  const Static *w;
  Pyramids *fpn;
  Run run;
  float transform[16], dt;
  bool warm, valid;
  int threads;
};
inline void project(float *a, const float *t, float dt, bool box) {
  if (!box) {
    for (int i = 0; i < 40; i += 2) {
      float x = a[i], y = a[i + 1];
      a[i] = t[0] * x + t[1] * y + t[3];
      a[i + 1] = t[4] * x + t[5] * y + t[7];
    }
    return;
  }
  float b[11];
  memcpy(b, a, sizeof b);
  for (int i = 0; i < 3; i++)
    b[i] += dt * b[i + 8];
  for (int i = 0; i < 3; i++) {
    const float *r = t + i * 4;
    a[i] = r[0] * b[0] + r[1] * b[1] + r[2] * b[2] + r[3];
    a[i + 8] = r[0] * b[8] + r[1] * b[9] + r[2] * b[10];
  }
  a[6] = t[4] * b[7] + t[5] * b[6];
  a[7] = t[0] * b[7] + t[1] * b[6];
}
template <int N, int A, int K, int C, int P> struct Branch {
  static constexpr bool det = N == 900;
  float x[N][256], a[N][A], prior[K][A], temp[K][256], conf[K];
  float score[N], cls[N][C], quality[N][2], delta[N][A], emb[N][256],
      query[N][256], agg[N][256];
  float offset[N][det ? 18 : 600];
  using WeightRow = Pixel[6][4][P][8];
  WeightRow *weights;
  float initial[N][256], anchors[N][A];
  int prev_id, ids[N], oldids[K], label[N];
  Step *s;
  int stage;
  void sample(int begin, int stop) {
    // Each visible corner contributes a scalar per group. Coalesce repeated
    // feature reads inside an anchor, then load each unique 256-vector once.
    int slot[14960] = {}, active[P * 16];
    alignas(64) float coeff[P * 16 + 1][8];
    for (int i = begin; i < stop; i++) {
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
      for (int c = 0; c < 6; c++) {
        int used = 0;
        for (int p = 0; p < P; p++) {
          auto xyz = points[p];
          auto dot = [&](int r) {
            auto m = s->meta->proj[c] + 4 * r;
            return m[0] * xyz[0] + m[1] * xyz[1] + m[2] * xyz[2] + m[3];
          };
          float z = fmaxf(dot(2), 1.e-5f), u = dot(0) / z / 704,
                v = dot(1) / z / 256;
          if (!(u > 0 && u < 1 && v > 0 && v < 1))
            continue;
          for (int l = 0; l < 4; l++) {
            const int w = 176 >> l, h = 64 >> l;
            float fx = u * w - .5f, fy = v * h - .5f;
            int ix = (int)floorf(fx), iy = (int)floorf(fy);
            fx -= ix;
            fy -= iy;
            const auto &prob = weights[i][c][l][p];
            auto scatter = [&](int x, int y, float w0) {
              if ((unsigned)x >= (unsigned)w || (unsigned)y >= (unsigned)h)
                return;
              int index = start[l] + y * w + x;
              int &id = slot[index];
              if (!id) {
                active[used] = index;
                id = ++used;
                memset(coeff[id], 0, 8 * sizeof(float));
              }
              auto z = vld1q_f16(prob);
              vst1q_f32(coeff[id],
                        vfmaq_n_f32(vld1q_f32(coeff[id]),
                                    vcvt_f32_f16(vget_low_f16(z)), w0));
              vst1q_f32(coeff[id] + 4,
                        vfmaq_n_f32(vld1q_f32(coeff[id] + 4),
                                    vcvt_f32_f16(vget_high_f16(z)), w0));
            };
            scatter(ix, iy, (1 - fx) * (1 - fy));
            scatter(ix + 1, iy, fx * (1 - fy));
            scatter(ix, iy + 1, (1 - fx) * fy);
            scatter(ix + 1, iy + 1, fx * fy);
          }
        }
        for (int j = 0; j < used; j++) {
          int index = active[j];
          slot[index] = 0;
          const Pixel *value = s->fpn->p[c][index];
          if (j + 3 < used) {
            auto v = s->fpn->p[c][active[j + 3]];
            for (int k = 0; k < 256; k += 32)
              __builtin_prefetch(v + k, 0, 1);
          }
          for (int group = 0; group < 8; group++) {
            float weight = coeff[j + 1][group];
            for (int f = group * 32; f < group * 32 + 32; f += 8) {
              auto z = vld1q_f16(value + f);
              vst1q_f32(sum + f,
                        vfmaq_n_f32(vld1q_f32(sum + f),
                                    vcvt_f32_f16(vget_low_f16(z)), weight));
              vst1q_f32(sum + f + 4,
                        vfmaq_n_f32(vld1q_f32(sum + f + 4),
                                    vcvt_f32_f16(vget_high_f16(z)), weight));
            }
          }
        }
      }
    }
  }
  struct Slice {
    Branch *b;
    int first, last;
  };
  static void *second(void *p) {
    auto &x = *(Slice *)p;
    x.b->sample(x.first, x.last);
    return nullptr;
  }
  void compute() {
    memcpy(x, initial, sizeof x);
    memcpy(a, anchors, sizeof a);
    if (s->warm)
      for (int i = 0; i < K; i++)
        project(prior[i], s->transform, s->dt, det);
    float interval = s->valid && s->dt != 0 ? s->dt : .5f;
    int device = !det && s->threads == 2;
    for (stage = 0; stage < 6; stage++) {
      char name[] = {det ? 'd' : 'm', char('0' + stage),
                     stage && !s->warm ? 'c' : 'a', 0};
      Arg in[] = {{"x", x},
                  {"a", a},
                  {"temp", temp},
                  {"prior", prior},
                  {"proj", (void *)s->meta->proj},
                  {nullptr, nullptr}};
      Arg out[] = {{"pos", emb},
                   {"query", query},
                   {"weights", &weights},
                   {"offset", offset},
                   {nullptr, nullptr}};
      s->run(device, name, in, out);
      int n = det ? 3 : 5;
      Slice work[5];
      for (int j = 1; j < n; j++) {
        work[j] = {this, N * j / n, N * (j + 1) / n};
        samplers[(det ? 0 : 2) + j - 1].run(second, &work[j]);
      }
      sample(0, N / n);
      for (int j = 1; j < n; j++)
        samplers[(det ? 0 : 2) + j - 1].join();
      float (*q)[256] = (stage == 0 && det) ? x : query;
      name[2] = 'b';
      Arg pin[] = {{"x", q}, {"emb", emb}, {"agg", agg}, {nullptr, nullptr}};
      Arg pout[] = {{"newx", x},
                    {"delta", delta},
                    {"cls", cls},
                    {"quality", quality},
                    {nullptr, nullptr}};
      s->run(device, name, pin, pout);
      for (int i = 0; i < N; i++) {
        for (int j = 0; j < A; j++)
          a[i][j] += det && j >= 8 ? delta[i][j] / interval : delta[i][j];
        if (stage == 0 || stage == 5) {
          label[i] = argmax(cls[i], C);
          score[i] = cls[i][label[i]];
        }
      }
      if (stage == 0 && s->valid) {
        int idx[N];
        top(score, N, N - K, idx);
        float selected[N - K][256], boxes[N - K][A];
        for (int i = 0; i < N - K; i++) {
          memcpy(selected[i], x[idx[i]], sizeof x[0]);
          memcpy(boxes[i], a[idx[i]], sizeof a[0]);
        }
        memcpy(x, temp, sizeof temp);
        memcpy(x + K, selected, sizeof selected);
        memcpy(a, prior, sizeof prior);
        memcpy(a + K, boxes, sizeof boxes);
      }
    }
    float rank[N];
    for (int i = 0; i < N; i++) {
      score[i] = sigmoid(score[i]);
      rank[i] = s->valid && i < K ? fmaxf(score[i], .6f * conf[i]) : score[i];
      if (det)
        ids[i] = s->valid && i < K ? oldids[i] : prev_id++;
    }
    int idx[N];
    top(rank, N, K, idx);
    for (int j = 0; j < K; j++) {
      int i = idx[j];
      memcpy(temp[j], x[i], sizeof x[i]);
      memcpy(prior[j], a[i], sizeof a[i]);
      conf[j] = rank[i];
      if (det)
        oldids[j] = ids[i];
    }
  }
  static void *launch(void *ptr) {
    ((Branch *)ptr)->compute();
    return nullptr;
  }
};
using Detection = Branch<900, 11, 600, 10, 13>;
using Lines = Branch<100, 40, 33, 3, 300>;
struct Output {
  float boxes[300][10], scores[300], labels[300], cls[300], ids[300];
  float lines[100][40], mapscore[100], maplabel[100];
  float traj[300][6][12][2], tscores[300][6], plan[18][6][2], pscores[18],
      final[6][2];
  float history[300][4][10], period[300], ego_history[4][10], ego_period;
};
inline void decode_box(const float *src, float *out) {
  for (int i = 0; i < 3; i++) {
    out[i] = src[i];
    out[i + 3] = expf(src[i + 3]);
    out[i + 7] = src[i + 8];
  }
  out[6] = atan2f(src[6], src[7]);
}
struct Rectangle {
  float x, y, z, w, l, h, angle;
  bool contains_corner(const Rectangle &b) const {
    float c = cosf(angle), s = sinf(angle);
    float u = c * (b.x - x) + s * (b.y - y), v = -s * (b.x - x) + c * (b.y - y);
    if (fabsf(u) > w + b.w + b.l || fabsf(v) > l + b.w + b.l)
      return false;
    c = cosf(b.angle - angle);
    s = sinf(b.angle - angle);
    for (int a : {-1, 1})
      for (int d : {-1, 1}) {
        float dx = .5f * a * b.w, dy = .5f * d * b.l;
        if (fabsf(u + c * dx - s * dy) <= .5f * w &&
            fabsf(v + s * dx + c * dy) <= .5f * l)
          return true;
      }
    return false;
  }
};
inline void orient(Rectangle *b, float theta) {
  bool still = hypotf(b[6].x - b[0].x, b[6].y - b[0].y) < .5f;
  for (int i = 1; i <= 6; i++) {
    int j = std::min(i + 1, 6);
    b[i].angle =
        still ? theta : atan2f(b[j].y - b[i - 1].y, b[j].x - b[i - 1].x);
  }
}
struct Queue {
  float feat[901][4][256], box[901][4][11];
  int period[901];
};
struct Engine {
  Static w;
  Detection det;
  Lines map;
  Step step;
  double pose[16], time;
  int index;
  Queue history[2];
  float old_conf[900];
  int old_ids[900];
  float ego[256], eb[11], joint_x[901][256], joint_a[901][11],
      combined[901][256];
  float sel[51][256], sa[51][11], lsel[10][256], la[10][40];
  float mask[901][4], modes[900][6][256], plans[18][256], freq[64];
  float mc[900][6], mr[900][6][12][2], pc[18], pr[18][6][2], status[10];
  void init(const char *file, Run fn, int threads) {
    FILE *f = fopen(file, "rb");
    check(f && fread(&w, sizeof w, 1, f) == 1 && fgetc(f) == EOF,
          "static parameters");
    fclose(f);
    memcpy(det.initial, w.dx, sizeof w.dx);
    memcpy(det.anchors, w.da, sizeof w.da);
    memcpy(map.initial, w.mx, sizeof w.mx);
    memcpy(map.anchors, w.ma, sizeof w.ma);
    step.w = &w;
    step.run = fn;
    step.threads = threads;
    det.s = map.s = &step;
    for (int j = 0; j < 64; j++)
      freq[j] = float(2 * M_PI) / powf(10000.f, j / 64.f);
    for (int j = 0; j < 18; j++)
      sine(w.plan[j][5][0], w.plan[j][5][1], plans[j]);
  }
  void sine(float x, float y, float *dest) {
    for (int j = 0; j < 64; j++) {
      dest[j * 2] = sinf(y * freq[j]);
      dest[j * 2 + 1] = cosf(y * freq[j]);
      dest[j * 2 + 128] = sinf(x * freq[j]);
      dest[j * 2 + 129] = cosf(x * freq[j]);
    }
  }
  void perceive(Meta &meta, Pyramids &p) {
    step.meta = &meta;
    step.fpn = &p;
    step.warm = index > 0;
    step.dt = step.warm ? float(meta.stamp - time) : .5f;
    step.valid = step.warm && fabsf(step.dt) <= 2;
    if (step.warm) {
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
          double v = 0;
          for (int z = 0; z < 4; z++)
            v += meta.inv[i * 4 + z] * pose[4 * z + j];
          step.transform[i * 4 + j] = v;
        }
    }
    memcpy(pose, meta.pose, sizeof pose);
    time = meta.stamp;
    partner.run(Lines::launch, &map);
    det.compute();
    partner.join();
  }
  void positions() {
    for (int i = 0; i < 900; i++) {
      float theta = atan2f(det.a[i][6], det.a[i][7]), c = cosf(theta),
            s = sinf(theta);
      for (int j = 0; j < 6; j++) {
        const float *end = w.motion[det.label[i]][j][11];
        sine(c * end[0] - s * end[1], s * end[0] + c * end[1], modes[i][j]);
      }
    }
  }
  static void *make_positions(void *ptr) {
    ((Engine *)ptr)->positions();
    return nullptr;
  }
  void predict() {
    modeworker.run(make_positions, this);
#ifdef BOARD
    Arg ei[] = {{"front", step.fpn->p[0][start[3]]}, {nullptr, nullptr}};
    Arg eo[] = {{"ego", ego}, {nullptr, nullptr}};
    step.run(0, "ego", ei, eo);
#endif
    memcpy(eb, w.ego, sizeof eb);
    if (step.warm)
      eb[9] = step.valid ? status[6] : 0;
    memcpy(joint_x, det.x, sizeof det.x);
    memcpy(joint_x[900], ego, sizeof ego);
    memcpy(joint_a, det.a, sizeof det.a);
    memcpy(joint_a[900], eb, sizeof eb);
    int idx[900];
    top(det.score, 900, 50, idx);
    idx[50] = 900;
    for (int j = 0; j < 51; j++) {
      memcpy(sel[j], joint_x[idx[j]], sizeof sel[j]);
      memcpy(sa[j], joint_a[idx[j]], sizeof sa[j]);
    }
    top(map.score, 100, 10, idx);
    for (int j = 0; j < 10; j++) {
      memcpy(lsel[j], map.x[idx[j]], sizeof lsel[j]);
      memcpy(la[j], map.a[idx[j]], sizeof la[j]);
    }
    Queue &cur = history[index % 2], &prev = history[1 - index % 2];
    for (int i = 0; i <= 900; i++) {
      int from = -1;
      if (index) {
        if (i == 900)
          from = i;
        else
          for (int j = 0; j < 900; j++)
            if (det.ids[i] == old_ids[j] && old_conf[j] > .2f) {
              from = j;
              break;
            }
      }
      cur.period[i] = (from < 0 || (i == 900 && !step.valid))
                          ? 1
                          : std::min(4, prev.period[from] + 1);
      for (int j = 0; j < 3; j++) {
        auto x = cur.feat[i][j], a = cur.box[i][j];
        if (from < 0 || j < 3 - index) {
          memset(x, 0, 256 * 4);
          memset(a, 0, 11 * 4);
        } else {
          memcpy(x, prev.feat[from][j + 1], 256 * 4);
          memcpy(a, prev.box[from][j + 1], 11 * 4);
          project(a, step.transform, 0, true);
          // The reference associates object histories by a masked sum. A
          // zero orientation is +0 in that reduction, even after rotation.
          if (i < 900) {
            a[6] += 0.f;
            a[7] += 0.f;
          }
        }
      }
      memcpy(cur.feat[i][3], joint_x[i], 256 * 4);
      memcpy(cur.box[i][3], joint_a[i], 11 * 4);
      for (int j = 0; j < 4; j++)
        mask[i][j] = 4 - j > cur.period[i] ? -10000.f : 0;
    }
    memcpy(old_ids, det.ids, sizeof old_ids);
    memcpy(old_conf, det.score, sizeof old_conf);
    Arg in[] = {{"x", joint_x},     {"a", joint_a},
                {"temp", cur.feat}, {"ta", cur.box},
                {"mask", mask},     {"det", sel},
                {"da", sa},         {"lines", lsel},
                {"la", la},         {"front", step.fpn->p[0][start[3]]},
                {nullptr, nullptr}};
    Arg out[] = {
        {"combined", combined}, {"ego", cur.feat[900][3]}, {nullptr, nullptr}};
#ifdef BOARD
    step.run(0, "joint", in, out);
#else
    step.run(0, "together", in, out);
#endif
    modeworker.join();
    Arg ti[] = {{"x", combined},
                {"modes", modes},
                {"plans", plans},
                {nullptr, nullptr}};
    Arg to[] = {{"motioncls", mc}, {"motionreg", mr},  {"plancls", pc},
                {"planreg", pr},   {"status", status}, {nullptr, nullptr}};
    step.run(0, "trajectory", ti, to);
  }
  void plan(Output &o) {
    int cmd = argmax(step.meta->command, 3);
    for (int j = 0; j < 18; j++)
      for (int d = 0; d < 2; d++) {
        double acc = 0;
        for (int k = 0; k < 6; k++) {
          acc += pr[j][k][d];
          o.plan[j][k][d] = float(acc);
        }
      }
    Rectangle e[6][7] = {};
    for (int j = 0; j < 6; j++) {
      for (int k = 1; k <= 6; k++) {
        float *p = o.plan[cmd * 6 + j][k - 1];
        e[j][k] = {p[0], p[1], 0, 4.08f * 1.1f, 1.73f * 1.1f, 1.56f * 1.1f, 0};
      }
      orient(e[j], float(M_PI / 2));
    }
    bool coll[6] = {};
    for (int i = 0; i < 900; i++) {
      if (det.score[i] < .5f)
        continue;
      auto a = det.a[i];
      int mode = argmax(mc[i], 6);
      Rectangle b[7] = {};
      b[0].x = a[0];
      b[0].y = a[1];
      double dx = 0, dy = 0;
      for (int k = 1; k <= 6; k++) {
        dx += mr[i][mode][k - 1][0];
        dy += mr[i][mode][k - 1][1];
        b[k] = {a[0] + float(dx), a[1] + float(dy), 0, expf(a[3]),
                expf(a[4]),       expf(a[5]),       0};
      }
      orient(b, atan2f(a[6], a[7]));
      for (int j = 0; j < 6; j++)
        for (int k = 1; !coll[j] && k <= 6; k++) {
          Rectangle r = e[j][k];
          // Preserve the released decoder's indexing of 2 flattened rows.
          if (i == 0 && j == 0 && k <= 2) {
            float orig[7], ref[7];
            memcpy(orig, &r, sizeof r);
            memcpy(ref, &e[1][1], sizeof r);
            for (int l = 0; l < 7; l++)
              orig[l] += .5f * (k == 1 ? cosf(ref[l]) : sinf(ref[l]));
            memcpy(&r, orig, sizeof r);
          }
          coll[j] = r.contains_corner(b[k]) || b[k].contains_corner(r);
        }
    }
    if (!std::all_of(coll, coll + 6, [](bool u) { return u; }))
      for (int j = 0; j < 6; j++)
        if (coll[j])
          pc[cmd * 6 + j] -= 999.f;
    for (int j = 0; j < 18; j++)
      o.pscores[j] = sigmoid(pc[j]);
    memcpy(o.final, o.plan[cmd * 6 + argmax(pc + cmd * 6, 6)], sizeof o.final);
  }
  void finish(Output &o) {
    Queue &q = history[index % 2];
    int idx[900];
    top(det.score, 900, 300, idx);
    float adjusted[900];
    for (int i = 0; i < 300; i++) {
      int j = idx[i];
      o.cls[i] = det.score[j];
      adjusted[j] = det.score[j] * sigmoid(det.quality[j][0]);
    }
    std::sort(idx, idx + 300,
              [&](int l, int r) { return adjusted[l] > adjusted[r]; });
    for (int i = 0; i < 300; i++) {
      int j = idx[i];
      decode_box(det.a[j], o.boxes[i]);
      o.scores[i] = adjusted[j];
      o.ids[i] = det.ids[j];
      o.labels[i] = det.label[j];
      for (int m = 0; m < 6; m++) {
        o.tscores[i][m] = sigmoid(mc[j][m]);
        for (int d = 0; d < 2; d++) {
          double acc = 0;
          for (int k = 0; k < 12; k++) {
            acc += mr[j][m][k][d];
            o.traj[i][m][k][d] = float(acc) + det.a[j][d];
          }
        }
      }
      o.period[i] = q.period[j];
      for (int k = 0; k < 4; k++)
        decode_box(q.box[j][k], o.history[i][k]);
    }
    o.ego_period = q.period[900];
    for (int k = 0; k < 4; k++)
      decode_box(q.box[900][k], o.ego_history[k]);
    float scores[300];
    for (int j = 0; j < 300; j++)
      scores[j] = sigmoid(map.cls[j / 3][j % 3]);
    top(scores, 300, 100, idx);
    for (int i = 0; i < 100; i++) {
      o.maplabel[i] = idx[i] % 3;
      o.mapscore[i] = scores[idx[i]];
      memcpy(o.lines[i], map.a[idx[i] / 3], 40 * 4);
    }
    plan(o);
    index++;
  }
};
} // namespace sd
