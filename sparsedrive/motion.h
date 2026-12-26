#ifndef TL_SPARSEDRIVE_MOTION
#define TL_SPARSEDRIVE_MOTION

struct SdTrack {
  int32_t id;
  float score;
  int32_t length, source;
};

static inline int sd_argmax(const float *a, int n) {
  int j = 0;
  for (int i = 1; i < n; i++)
    if (a[i] > a[j])
      j = i;
  return j;
}
#endif
