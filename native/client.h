// Same input and result layouts as the native QNN client. Images are RGB
// float32 NHWC and the public arrays occupy one padded, fixed-size record.
#include <arm_neon.h>
#include <math.h>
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
struct sd_view {
  int id;
  uint32_t offset, size;
};
#include "layout.h"
static struct sd_meta sd_prev;
static struct sd_output sd_result;
static float sd_image[SD_VALUES] __attribute__((aligned(128)));
static uint8_t sd_requests[4][262144];
static size_t sd_lengths[4];
static int sd_step;
static int sd_valid(struct sd_view x, uint32_t bytes) {
  if (x.id < 0 || x.id >= MAX_BUFFERS || x.size != bytes)
    return 0;
  const struct session_buffer *b = &g_buffers[x.id];
  return b->ptr && !b->streamed && x.offset <= b->size &&
         x.size <= b->size - x.offset;
}
static uint8_t *sd_addr(struct sd_view x) {
  return g_buffers[x.id].ptr + x.offset;
}
static int sd_sync(struct sd_view x, int writeback) {
  return sync_buffer(x.id, x.offset, x.size, writeback);
}
// Invert RGB normalization in channel order. Both stripe boundaries are
// multiples of 48 floats, hence every stripe begins on red.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static void sd_range(uint8_t *restrict dst, const float *restrict src, int n) {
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
// The caller packs the first half. A persistent thread packs the other three
// views.
#include <semaphore.h>
static sem_t go, done;
static pthread_t helper;
static int stop;
static void sd_wait(sem_t *s) {
  while (sem_wait(s))
    if (errno != EINTR)
      abort();
}
static void *sd_helper(void *unused) {
  for (;;) {
    sd_wait(&go);
    if (stop)
      return NULL;
    sd_range(sd_addr(sd_rgb) + SD_VALUES / 2, sd_image + SD_VALUES / 2,
             SD_VALUES / 2);
    if (sem_post(&done))
      abort();
  }
}

static int sd_prepare(const struct sd_meta *m) {
  float pose[32] = {0}, camera[6][16] = {{0}};
  pose[17] = .5f;
  if (sd_step) {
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
    memcpy(camera[i], m->proj[i], sizeof(m->proj[i]));
    camera[i][15] = 1.f;
  }
  SD_REQUIRE(sd_valid(sd_pose, sizeof(pose)) &&
             sd_valid(sd_camera, sizeof(camera)));
  SD_REQUIRE(sd_pose.id == sd_camera.id &&
             sd_pose.offset + sd_pose.size == sd_camera.offset);
  SD_REQUIRE(!sync_buffer(sd_pose.id, sd_pose.offset,
                          sizeof(pose) + sizeof(camera), 0));
  memcpy(sd_addr(sd_pose), pose, sizeof pose);
  memcpy(sd_addr(sd_camera), camera, sizeof camera);
  return 0;
}
static int sd_dispatch(int which) {
  sd_cursor = sd_requests[which];
  sd_left = sd_lengths[which];
  sd_results = 0;
  uint8_t op;
  SD_REQUIRE(!sd_read(&op, 1) && op == 20);
  int running = 1;
  int rc = serve(SD_LOCAL, op, &running);
  if (rc || !sd_results || sd_reply[0]) {
    fprintf(stderr, "batch frame %d rc %d status %lld item %lld\n", sd_step, rc,
            (long long)sd_reply[0], (long long)sd_reply[1]);
    return 1;
  }
  SD_REQUIRE(!sd_left && running);
  return 0;
}
static int sd_read_view(void *out, size_t size, struct sd_view x) {
  SD_REQUIRE(sd_valid(x, size));
  SD_REQUIRE(x.id == sd_rank.id && x.offset >= sd_rank.offset &&
             x.offset + x.size <= sd_chosen.offset + sd_chosen.size);
  memcpy(out, sd_addr(x), size);
  return 0;
}
static int sd_unpack(struct sd_output *out) {
  static float rank[300][5], obj[301][51], traj[300][150], lines[100][42],
      chosen[30];
  // All six result views lie in one contiguous portion of the output arena.
  SD_REQUIRE(sd_rank.id == sd_chosen.id && sd_rank.offset < sd_chosen.offset);
  SD_REQUIRE(!sync_buffer(sd_rank.id, sd_rank.offset,
                          sd_chosen.offset + sd_chosen.size - sd_rank.offset,
                          1));
  SD_REQUIRE(!sd_read_view(rank, sizeof rank, sd_rank));
  SD_REQUIRE(!sd_read_view(obj, sizeof obj, sd_objects));
  SD_REQUIRE(!sd_read_view(traj, sizeof traj, sd_traj));
  SD_REQUIRE(!sd_read_view(lines, sizeof lines, sd_lines));
  SD_REQUIRE(!sd_read_view(out->plan, sizeof out->plan, sd_paths));
  SD_REQUIRE(!sd_read_view(chosen, sizeof chosen, sd_chosen));
  for (int i = 0; i < 300; i++) {
    memcpy(out->boxes[i], obj[i], sizeof out->boxes[i]);
    out->scores[i] = rank[i][1];
    out->labels[i] = rank[i][2];
    memcpy(&out->ids[i], &rank[i][3], sizeof(int32_t));
    out->cls[i] = rank[i][4];
    memcpy(out->history[i], obj[i] + 11, sizeof out->history[i]);
    out->period[i] = obj[i][10];
    memcpy(out->traj[i], traj[i], sizeof out->traj[i]);
    memcpy(out->tscores[i], traj[i] + 144, sizeof out->tscores[i]);
  }
  memcpy(out->ego_history, obj[300] + 11, sizeof out->ego_history);
  out->ego_period = obj[300][10];
  for (int i = 0; i < 100; i++) {
    memcpy(out->lines[i], lines[i], sizeof out->lines[i]);
    out->mapscore[i] = lines[i][40];
    out->maplabel[i] = lines[i][41];
  }
  memcpy(out->pscores, chosen, sizeof out->pscores);
  memcpy(out->final, chosen + 18, sizeof out->final);
  return 0;
}
static int sd_run(void) {
  const char *count = getenv("SD_FRAMES");
  int n = count ? atoi(count) : 0;
  SD_REQUIRE(n >= 1 && n <= 81 && sizeof(struct sd_meta) == 568);
  sd_init = fopen("init.bin", "rb");
  SD_REQUIRE(sd_init);
  int running = 1, op;
  while ((op = fgetc(sd_init)) != EOF) {
    SD_REQUIRE(op == 3 || op == 5);
    SD_REQUIRE(!serve(SD_LOCAL, (unsigned char)op, &running));
  }
  SD_REQUIRE(!ferror(sd_init) && sd_allocated == SD_BUFFERS);
  fclose(sd_init);
  sd_init = NULL;
  SD_REQUIRE(sd_valid(sd_rgb, SD_VALUES));
  for (int k = 0; k < 4; k++) {
    char path[32];
    snprintf(path, sizeof path, "batch%d.bin", k);
    FILE *f = fopen(path, "rb");
    SD_REQUIRE(f);
    sd_lengths[k] = fread(sd_requests[k], 1, sizeof sd_requests[k], f);
    SD_REQUIRE(sd_lengths[k] > 13 && feof(f) && sd_requests[k][0] == 20);
    uint32_t limit;
    memcpy(&limit, sd_requests[k] + 9, 4);
    SD_REQUIRE(limit == 40);
    fclose(f);
  }
  SD_REQUIRE(!sem_init(&go, 0, 0) && !sem_init(&done, 0, 0));
  SD_REQUIRE(!pthread_create(&helper, NULL, sd_helper, NULL));
  SD_REQUIRE(!sd_dispatch(3));
  printf("fixed_queries_ms %.6f\n", sd_reply[2] * 1e-6);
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
    int64_t start = tl_seq_now();
    SD_REQUIRE(!sd_sync(sd_rgb, 0));
    SD_REQUIRE(!sem_post(&go));
    sd_range(sd_addr(sd_rgb), sd_image, SD_VALUES / 2);
    sd_wait(&done);
    SD_REQUIRE(!sd_prepare(&meta));
    SD_REQUIRE(!sd_dispatch(sd_step ? ((sd_step & 1) ? 1 : 2) : 0));
    SD_REQUIRE(!sd_unpack(&sd_result));
    sd_prev = meta;
    ++sd_step;
    int64_t end = tl_seq_now();
    printf("native %d %.6f", r, (end - start) * 1.e-6);
    for (size_t i = 0; i < sd_results; i++) {
      SD_REQUIRE(sd_reply[i + 3] > 0 && sd_reply[i + 3] < 40000000);
      printf(" %.6f", sd_reply[i + 3] * 1.e-6);
    }
    printf("\n");
    fflush(stdout);
    SD_REQUIRE(fwrite(&sd_result, sizeof(sd_result), 1, f) == 1);
  }
  stop = 1;
  SD_REQUIRE(!sem_post(&go) && !pthread_join(helper, NULL));
  SD_REQUIRE(!sem_destroy(&go) && !sem_destroy(&done));
  SD_REQUIRE(!fclose(f));
  return 0;
}
