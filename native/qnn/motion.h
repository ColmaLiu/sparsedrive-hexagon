// Two 151-row inputs overlap at the cut. Only the right graph emits
// the ego token used by the next frame and the final plan.
struct Motion {
  Block *side[2];
#ifndef CUSTOM
  float x[301][256], a[301][11], t[301][1024], ta[301][44], mask[301][4],
      modes[300][1536];
#endif
  float mr[300][144], mc[300][6];
  struct Job {
    sd::Arg in[12], out[7];
    Block *b;
    static void *run(void *ptr) {
      auto &v = *(Job *)ptr;
      v.b->call(v.in, v.out);
      return nullptr;
    }
  };
  void run_all(const sd::Arg *args, const sd::Arg *out) {
    modeworker.join();
#ifdef CUSTOM
    auto modes = engine.modes;
#else
    for (int j = 0; j < 300; j++)
      memcpy(modes[j], engine.modes[engine.ranking[j]], sizeof modes[j]);
#endif
    Job jobs[2] = {};
    float unused[256], cls[18], reg[216], st[10];
    for (int s = 0; s < 2; s++) {
      int l = s * 150;
      auto &v = jobs[s];
      v.b = side[s];
      int w[] = {256, 11, 1024, 44, 4, 0, 0, 0, 0};
      for (int j = 0; j < 9; j++)
        v.in[j] = {args[j].key, (float *)args[j].data + l * w[j]};
      v.in[9] = {"modes", modes[l]};
      v.in[10] = {"plans", engine.plans};
      v.out[0] = {"motionreg", mr[l]};
      v.out[1] = {"motioncls", mc[l]};
      v.out[2] = {"ego", s ? lookup(out, "ego") : unused};
      v.out[3] = {"plancls", s ? engine.pc : cls};
      v.out[4] = {"planreg", s ? &engine.pr[0][0][0] : reg};
      v.out[5] = {"status", s ? engine.status : st};
    }
    partner.run(Job::run, jobs + 1);
    Job::run(jobs);
    partner.join();
  }
  void run(const sd::Arg *in, const sd::Arg *out) {
#ifdef CUSTOM
    run_all(in, out);
#else
    sd::Arg args[10];
    int widths[] = {256, 11, 1024, 44, 4};
    void *p[] = {x, a, t, ta, mask};
    for (int k = 0; k < 5; k++) {
      for (int j = 0; j < 301; j++)
        memcpy((float *)p[k] + j * widths[k],
               (float *)in[k].data +
                   (j == 300 ? 900 : engine.ranking[j]) * widths[k],
               4 * widths[k]);
      args[k] = {in[k].key, p[k]};
    }
    for (int k = 5; k < 9; k++)
      args[k] = in[k];
    args[9] = {};
    run_all(args, out);
#endif
  }
  void scatter() {
    for (int j = 0; j < 300; j++) {
      memcpy(engine.mc[engine.ranking[j]], mc[j], sizeof mc[j]);
      memcpy(engine.mr[engine.ranking[j]], mr[j], sizeof mr[j]);
    }
  }
};
static Motion motion;
