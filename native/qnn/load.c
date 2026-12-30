// Four normal-priority ARM workers for one comparison. Join them when the child
// exits.
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static atomic_int active, stop;
static double clock_s(clockid_t clk) {
  struct timespec t;
  if (clock_gettime(clk, &t))
    abort();
  return t.tv_sec + t.tv_nsec * 1.e-9;
}
struct work {
  uint64_t sum, blocks;
  double busy, start, elapsed;
  int nice;
};
static void *worker(void *arg) {
  struct work *w = arg;
  errno = 0;
  w->nice = getpriority(PRIO_PROCESS, 0);
  if (w->nice != 0 || errno)
    abort();
  uint64_t x = w->sum + 101, y = x + 7, z = x + 1;
  w->start = clock_s(CLOCK_MONOTONIC);
  double t0 = clock_s(CLOCK_THREAD_CPUTIME_ID);
  atomic_fetch_add(&active, 1);
  do {
    for (int i = 0; i < 32768; i++) {
      x = x * 1103515245u + 12345u;
      y = 1664525u * y + 1013904223u;
      z += y ^ (x >> 12);
    }
    w->blocks++;
  } while (!atomic_load(&stop) && clock_s(CLOCK_MONOTONIC) - w->start < 380.);
  w->busy = clock_s(CLOCK_THREAD_CPUTIME_ID) - t0;
  w->elapsed = clock_s(CLOCK_MONOTONIC) - w->start;
  w->sum = z;
  return NULL;
}
int main(int argc, char **argv) {
  if (argc < 2)
    return 3;
  pthread_t t[4];
  struct work w[4] = {0};
  for (int i = 0; i < 4; i++) {
    w[i].sum = i + 1;
    if (pthread_create(t + i, NULL, worker, w + i))
      return 4;
  }
  while (atomic_load(&active) != 4)
    usleep(1000);
  usleep(250000);
  pid_t pid;
  if (posix_spawnp(&pid, argv[1], NULL, NULL, argv + 1, environ))
    return 5;
  int status;
  while (waitpid(pid, &status, 0) < 0)
    if (errno != EINTR)
      return 6;
  atomic_store(&stop, 1);
  int timeout = 0;
  for (int i = 0; i < 4; i++) {
    pthread_join(t[i], NULL);
    struct work *p = w + i;
    printf("load %d nice %d cpu %.6f wall %.6f blocks %lu sum %lu\n", i,
           p->nice, p->busy, p->elapsed, p->blocks, p->sum);
    if (p->elapsed >= 379.)
      timeout++;
  }
  return (WIFEXITED(status) && !timeout) ? WEXITSTATUS(status) : 7;
}
