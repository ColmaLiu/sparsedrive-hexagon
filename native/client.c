// Same input and result layouts as the native QNN client. Images are RGB
// float32 NHWC and the public arrays occupy one padded, fixed-size record.
#include "session_client.h"
#include <arm_neon.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define SD_REQUIRE(x)                                                          \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "sd-arm failed at %d (%s)\n", __LINE__, #x);             \
      return 1;                                                                \
    }                                                                          \
  } while (0)
enum { SD_VALUES = 6 * 256 * 704 * 3 };
struct sd_meta {
  double stamp, pose[16], inv[16];
  float proj[6][12], command[3], pad;
};
struct sd_output {
  float boxes[300][10], scores[300], labels[300], cls[300];
  int32_t ids[300];
  float lines[100][40], mapscore[100], maplabel[100];
  float traj[300][6][12][2], tscores[300][6], plan[18][6][2], pscores[18],
      final[6][2];
  float history[300][4][10], period[300], ego_history[4][10], ego_period;
};
static struct sd_meta sd_prev;
static struct sd_output sd_result;
static float sd_image[SD_VALUES] __attribute__((aligned(128)));
static uint8_t *rgb;
static int64_t now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

// Invert RGB normalization in channel order. All stripe boundaries are
// multiples of 48 floats, hence every stripe begins on red.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static void sd_range(uint8_t *dst, const float *src, int n) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
  const float32x4_t std0 = {58.395f, 57.12f, 57.375f, 58.395f};
  const float32x4_t std1 = {57.12f, 57.375f, 58.395f, 57.12f};
  const float32x4_t std2 = {57.375f, 58.395f, 57.12f, 57.375f};
  const float32x4_t mean0 = {123.675f, 116.28f, 103.53f, 123.675f};
  const float32x4_t mean1 = {116.28f, 103.53f, 123.675f, 116.28f};
  const float32x4_t mean2 = {103.53f, 123.675f, 116.28f, 103.53f};
#define SD_BYTE(i, j, c)                                                       \
  vqmovn_u32(vcvtnq_u32_f32(                                                   \
      vaddq_f32(vmulq_f32(vld1q_f32(src + (i) + 4 * (j)), std##c), mean##c)))
#define SD_PIXELS(i, j, a, b, c, d)                                            \
  vcombine_u8(                                                                 \
      vqmovn_u16(vcombine_u16(SD_BYTE(i, j, a), SD_BYTE(i, j + 1, b))),        \
      vqmovn_u16(vcombine_u16(SD_BYTE(i, j + 2, c), SD_BYTE(i, j + 3, d))))
  for (int i = 0; i < n; i += 48) {
    vst1q_u8(dst + i, SD_PIXELS(i, 0, 0, 1, 2, 0));
    vst1q_u8(dst + i + 16, SD_PIXELS(i, 4, 1, 2, 0, 1));
    vst1q_u8(dst + i + 32, SD_PIXELS(i, 8, 2, 0, 1, 2));
  }
#undef SD_PIXELS
#undef SD_BYTE
}
// With a DMA-only RGB view we already own every output line, so each
// worker narrows directly into the destination. With ordinary views the
// two workers narrow in place while the agent synchronizes the DSP caches.
#include <semaphore.h>
enum { ORDINARY = 2, DIRECT = 3 };
_Static_assert(SD_VALUES % (ORDINARY * 384) == 0 &&
                   SD_VALUES % (DIRECT * 384) == 0,
               "incomplete RGB stripe");
static int stripes, width;
struct worker {
  sem_t go;
  pthread_t thread;
  int offset;
};
static struct worker workers[DIRECT];
static sem_t done;
static _Atomic int stop;

static void sd_wait(sem_t *s) {
  while (sem_wait(s))
    if (errno != EINTR)
      abort();
}

static void *sd_helper(void *arg) {
  struct worker *w = arg;
  for (;;) {
    sd_wait(&w->go);
    if (stop)
      return NULL;
    float *src = sd_image + w->offset;
    if (stripes == DIRECT) {
      sd_range(rgb + w->offset, src, width);
    } else {
      // Each store follows the loads it overlaps and stays behind future loads.
      sd_range((uint8_t *)src, src, width);
      sd_wait(&w->go);
      if (stop)
        return NULL;
      memcpy(rgb + w->offset, src, width);
    }
    if (sem_post(&done))
      abort();
  }
}

struct sd_input {
  float pose[32], camera[6][16];
};

static void pack(void *dst, size_t bytes, void *user) {
  rgb = dst;
  if (user)
    memcpy(rgb + SD_VALUES, user, sizeof(struct sd_input));
  for (int i = 0; i < stripes; ++i)
    if (sem_post(&workers[i].go))
      abort();
  for (int i = 0; i < stripes; ++i)
    sd_wait(&done);
  rgb = NULL;
}

static int sd_prepare(tl_session *s, const struct sd_meta *m, int step) {
  struct sd_input input = {0};
  float *pose = input.pose;
  pose[17] = .5f;
  if (step) {
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) {
        double t = 0;
        for (int z = 0; z < 4; z++)
          t += m->inv[i * 4 + z] * sd_prev.pose[4 * z + j];
        pose[i * 4 + j] = (float)t;
      }
    float dt = (float)(m->stamp - sd_prev.stamp);
    pose[16] = dt;
    pose[18] = fabsf(dt) <= 2.f;
    if (pose[18] && dt != 0.f)
      pose[17] = dt;
    pose[19] = 1.f;
  }
  memcpy(pose + 20, m->command, sizeof(m->command));
  for (int i = 0; i < 6; i++) {
    memcpy(input.camera[i], m->proj[i], sizeof(m->proj[i]));
    input.camera[i][15] = 1.f;
  }
  if (stripes == DIRECT) {
    SD_REQUIRE(!tl_view_fill(s, "rgb", SD_VALUES + sizeof input, pack, &input));
  } else {
    SD_REQUIRE(!tl_view_fill(s, "rgb", SD_VALUES, pack, NULL));
    SD_REQUIRE(!tl_view_write(s, "meta", 0, &input, sizeof input));
  }
  return 0;
}

static int sd_unpack(tl_session *s, struct sd_output *out) {
  static struct {
    _Alignas(128) float rank[300][5];
    _Alignas(128) float obj[301][51];
    _Alignas(128) float traj[300][150];
    _Alignas(128) float lines[100][42];
    _Alignas(128) float plan[18][6][2];
    _Alignas(128) float chosen[30];
  } decoded;
  SD_REQUIRE(!tl_view_read(s, "decoded", 0, &decoded, sizeof decoded));
  memcpy(out->plan, decoded.plan, sizeof out->plan);
  for (int i = 0; i < 300; i++) {
    memcpy(out->boxes[i], decoded.obj[i], sizeof out->boxes[i]);
    out->scores[i] = decoded.rank[i][1];
    out->labels[i] = decoded.rank[i][2];
    memcpy(&out->ids[i], &decoded.rank[i][3], sizeof(int32_t));
    out->cls[i] = decoded.rank[i][4];
    memcpy(out->history[i], decoded.obj[i] + 11, sizeof out->history[i]);
    out->period[i] = decoded.obj[i][10];
    memcpy(out->traj[i], decoded.traj[i], sizeof out->traj[i]);
    memcpy(out->tscores[i], decoded.traj[i] + 144, sizeof out->tscores[i]);
  }
  memcpy(out->ego_history, decoded.obj[300] + 11, sizeof out->ego_history);
  out->ego_period = decoded.obj[300][10];
  for (int i = 0; i < 100; i++) {
    memcpy(out->lines[i], decoded.lines[i], sizeof out->lines[i]);
    out->mapscore[i] = decoded.lines[i][40];
    out->maplabel[i] = decoded.lines[i][41];
  }
  memcpy(out->pscores, decoded.chosen, sizeof out->pscores);
  memcpy(out->final, decoded.chosen + 18, sizeof out->final);
  return 0;
}
static int sd_run(tl_session *s, int n) {
  SD_REQUIRE(n >= 1 && n <= 81 && sizeof(struct sd_meta) == 568);
  FILE *f = fopen("outputs.raw", "wb");
  SD_REQUIRE(f);
  for (int r = 0; r < n; r++) {
    struct sd_meta meta;
    char path[32];
    snprintf(path, sizeof path, "inputs/frame%03d.bin", r);
    FILE *input = fopen(path, "rb");
    SD_REQUIRE(input && fread(&meta, 1, sizeof meta, input) == sizeof meta);
    SD_REQUIRE(fread(sd_image, 1, sizeof sd_image, input) == sizeof sd_image &&
               fgetc(input) == EOF);
    fclose(input);
    int64_t start = now();
    if (stripes == ORDINARY)
      for (int i = 0; i < stripes; ++i)
        SD_REQUIRE(!sem_post(&workers[i].go));
    SD_REQUIRE(!sd_prepare(s, &meta, r));
    const char *program = !r ? "first" : (r & 1) ? "odd" : "even";
    tl_program_result result;
    SD_REQUIRE(!tl_program_run(s, program, NULL, 0, NULL, NULL, &result));
    SD_REQUIRE(!sd_unpack(s, &sd_result));
    sd_prev = meta;
    int64_t end = now();
    printf("native %d %.6f", r, (end - start) * 1.e-6);
    for (size_t i = 0; i < result.items; i++) {
      SD_REQUIRE(result.item_ns[i] > 0 && result.item_ns[i] < 40000000);
      printf(" %.6f", result.item_ns[i] * 1.e-6);
    }
    printf("\n");
    fflush(stdout);
    SD_REQUIRE(fwrite(&sd_result, sizeof(sd_result), 1, f) == 1);
  }
  SD_REQUIRE(!fclose(f));
  return 0;
}

int main(int argc, char **argv) {
  SD_REQUIRE(argc == 2);
  char error[1024];
  int64_t start = now();
  tl_session *s = tl_session_open("model", NULL, error, sizeof error);
  if (!s) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  stripes = tl_view_size(s, "rgb") == SD_VALUES + sizeof(struct sd_input)
                ? DIRECT
                : ORDINARY;
  width = SD_VALUES / stripes;
  int status = 1, started = 0;
  if (sem_init(&done, 0, 0))
    goto close;
  for (; started < stripes; ++started) {
    struct worker *w = &workers[started];
    w->offset = started * width;
    if (sem_init(&w->go, 0, 0))
      goto shutdown;
    if (pthread_create(&w->thread, NULL, sd_helper, w)) {
      sem_destroy(&w->go);
      goto shutdown;
    }
  }
  printf("open_ms %.6f\n", (now() - start) * 1.e-6);
  status = sd_run(s, atoi(argv[1]));
  if (status)
    fprintf(stderr, "%s\n", tl_session_error(s));
shutdown:
  stop = 1;
  for (int i = 0; i < started; ++i) {
    struct worker *w = &workers[i];
    if (sem_post(&w->go) || pthread_join(w->thread, NULL))
      abort();
    sem_destroy(&w->go);
  }
  sem_destroy(&done);
close:
  if (tl_session_close(s, error, sizeof error)) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  return status;
}
