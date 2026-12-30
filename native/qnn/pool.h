// A job owns separate rows of one branch. Six persistent helpers plus the
// two RPC threads, with idle helpers available to either branch.
struct Pool {
  struct Job {
    void *owner;
    void (*run)(void *, int, int);
    int end, next, chunk, active;
    bool more() { return next < end; }
  } jobs[2];
  pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
  pthread_cond_t ready = PTHREAD_COND_INITIALIZER,
                 complete = PTHREAD_COND_INITIALIZER;
  bool stopping = false;
  void take(Job &j) {
    int b = j.next, e = std::min(j.end, b + j.chunk);
    j.next = e;
    j.active++;
    pthread_mutex_unlock(&mu);
    j.run(j.owner, b, e);
    pthread_mutex_lock(&mu);
    if (!--j.active && !j.more())
      pthread_cond_broadcast(&complete);
  }
  static void *help(void *ptr) {
    extern Pool pool;
    int first = (long)ptr < 3;
    pthread_mutex_lock(&pool.mu);
    while (!pool.stopping) {
      if (pool.jobs[first].more())
        pool.take(pool.jobs[first]);
      else if (pool.jobs[1 - first].more())
        pool.take(pool.jobs[1 - first]);
      else
        pthread_cond_wait(&pool.ready, &pool.mu);
    }
    pthread_mutex_unlock(&pool.mu);
    return nullptr;
  }
  void begin() {
    stopping = false;
    for (long i = 0; i < 6; i++)
      samplers[i].run(help, (void *)i);
  }
  void submit(int side, void *p, void (*run)(void *, int, int), int n) {
    pthread_mutex_lock(&mu);
    auto &j = jobs[side];
    j = {p, run, n, 0, side ? 2 : 12, 0};
    pthread_cond_broadcast(&ready);
    while (j.more())
      take(j);
    while (j.active)
      pthread_cond_wait(&complete, &mu);
    pthread_mutex_unlock(&mu);
  }
  void end() {
    pthread_mutex_lock(&mu);
    stopping = true;
    pthread_cond_broadcast(&ready);
    pthread_mutex_unlock(&mu);
    for (auto &s : samplers)
      s.join();
  }
};
inline Pool pool;
