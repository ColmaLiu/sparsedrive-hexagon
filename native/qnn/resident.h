#pragma once
#include <pthread.h>
// Reuse ARM workers for graph dispatch, sampling and trajectory modes.
struct Resident {
  pthread_t tid;
  pthread_mutex_t mu;
  pthread_cond_t ready, done;
  bool quit, running;
  void *(*fn)(void *);
  void *arg;
  static void *serve(void *ctx) {
    auto &w = *(Resident *)ctx;
    pthread_mutex_lock(&w.mu);
    for (;;) {
      while (!w.running && !w.quit)
        pthread_cond_wait(&w.ready, &w.mu);
      if (w.quit)
        break;
      pthread_mutex_unlock(&w.mu);
      w.fn(w.arg);
      pthread_mutex_lock(&w.mu);
      w.running = false;
      pthread_cond_signal(&w.done);
    }
    pthread_mutex_unlock(&w.mu);
    return nullptr;
  }
  void start() {
    REQUIRE(!pthread_mutex_init(&mu, nullptr));
    REQUIRE(!pthread_cond_init(&ready, nullptr));
    REQUIRE(!pthread_cond_init(&done, nullptr));
    running = false;
    quit = false;
    REQUIRE(!pthread_create(&tid, nullptr, serve, this));
  }
  void run(void *(*f)(void *), void *a) {
    pthread_mutex_lock(&mu);
    REQUIRE(!running);
    fn = f;
    arg = a;
    running = true;
    pthread_cond_signal(&ready);
    pthread_mutex_unlock(&mu);
  }
  void join() {
    pthread_mutex_lock(&mu);
    while (running)
      pthread_cond_wait(&done, &mu);
    pthread_mutex_unlock(&mu);
  }
  void stop() {
    pthread_mutex_lock(&mu);
    quit = true;
    pthread_cond_signal(&ready);
    pthread_mutex_unlock(&mu);
    pthread_join(tid, nullptr);
    pthread_mutex_destroy(&mu);
    pthread_cond_destroy(&ready);
    pthread_cond_destroy(&done);
  }
};
static Resident partner;
static Resident samplers[6], modeworker;
static void allocate_pool() {
  for (auto &s : samplers)
    s.start();
  modeworker.start();
}
static void release_pool() {
  for (auto &s : samplers)
    s.stop();
  modeworker.stop();
}
