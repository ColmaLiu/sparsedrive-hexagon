// Each half has all 600 historical keys, 450 queries and 900 self keys.
// Exchange projected temporal features once. No dequantization or ARM copy.
static void bind_from(Block &b, unsigned i, Block &producer, unsigned j) {
  auto &v = b.in[i].v1;
  void *p = producer.dst[j];
  REQUIRE(count(b.in[i]) == count(producer.out[j]) &&
          producer.out[j].v1.dataType == v.dataType);
  Q(q.memDeRegister(&v.memHandle, 1));
  free_rpc(b.src[i]);
  b.src[i] = nullptr;
  v.memHandle = nullptr;
  Qnn_MemDescriptor_t desc = QNN_MEM_DESCRIPTOR_INIT;
  desc.memShape = {v.rank, v.dimensions, nullptr};
  desc.dataType = v.dataType;
  desc.memType = QNN_MEM_TYPE_ION;
  desc.ionInfo.fd = to_fd(p);
  REQUIRE(desc.ionInfo.fd >= 0);
  Q(q.memRegister(b.ctx, &desc, 1, &v.memHandle));
}
struct Two {
  Block *temporal, *self;
  int id, rows, start;
  void setup(int side, int layer) {
    id = side;
    rows = 450;
    start = id * rows;
    char name[32];
    snprintf(name, sizeof name, "d%d_temporal", layer);
    temporal = load(name, 1 - id);
    snprintf(name, sizeof name, "d%d_self%d", layer, side);
    self = load(name, 1 - id);
  }
  void link(Two *halves) {
    for (unsigned i = 0; i < self->ni; i++) {
      const char *key = self->in[i].v1.name;
      if (!strcmp(key, "proj"))
        continue;
      int source = key[3] - '0';
      REQUIRE(source == 0 || source == 1);
      auto &b = *halves[source].temporal;
      unsigned j = 0;
      while (j < b.no && strncmp(key, b.out[j].v1.name, 3))
        j++;
      REQUIRE(j < b.no);
      bind_from(*self, i, b, j);
    }
  }
  void fill(const sd::Arg *in) {
    if (!id)
      for (unsigned i = 0; i < self->ni; i++)
        if (!strcmp(self->in[i].v1.name, "proj"))
          half_copy((__fp16 *)self->src[i], (float *)lookup(in, "proj"), 72);
    for (unsigned i = 0; i < temporal->ni; i++) {
      if (!temporal->src[i])
        continue;
      auto k = temporal->in[i].v1.name;
      bool history = !strcmp(k, "prior") || !strcmp(k, "temp");
      const char *field = !strcmp(k, "prior") ? "a" : k;
      int n = count(temporal->in[i]);
      int offset = history ? 0 : start * (n / rows);
      half_copy((__fp16 *)temporal->src[i], (float *)lookup(in, field) + offset,
                n);
    }
  }
};
static Two pairing[6][2];

static Resident buddy;
static void split_attention(int i, const sd::Arg *in) {
  auto pair = pairing[i];
  for (int side = 0; side < 2; side++)
    pair[side].fill(in);

  buddy.run(Block::launch, pair[1].temporal);
  Block::launch(pair[0].temporal);
  buddy.join();
  buddy.run(Block::launch, pair[1].self);
  Block::launch(pair[0].self);
  buddy.join();

  for (int side = 0; side < 2; side++)
    for (auto b : {pair[side].temporal, pair[side].self}) {
      int start = pair[side].start, rows = pair[side].rows;
      for (unsigned j = 0; j < b->no; j++) {
        auto k = b->out[j].v1.name;
        if (!strcmp(k, "row")) {
          static sd::Detection::HalfRow halves[900];
          REQUIRE(count(b->out[j]) == rows * 416);
          memcpy(halves + start, b->dst[j], rows * sizeof(halves[0]));
          engine.det.row = halves;
        } else if (!strcmp(k, "cam")) {
          REQUIRE(!side && count(b->out[j]) == 6 * 416);
          engine.det.cam = (sd::Detection::HalfRow *)b->dst[j];
        } else if (!strcmp(k, "offset")) {
          REQUIRE(count(b->out[j]) == rows * 18);
          float_copy(engine.det.offset[start], (__fp16 *)b->dst[j], rows * 18);
        }
      }
    }
}
static Block *post[6][2], *linked[6][2];
static void connect(Block *dst, const char *key, Block *src,
                    const char *output) {
  for (unsigned i = 0; i < dst->ni; i++)
    if (!strcmp(dst->in[i].v1.name, key))
      for (unsigned j = 0; j < src->no; j++)
        if (!strcmp(src->out[j].v1.name, output)) {
          bind_from(*dst, i, *src, j);
          return;
        }
  REQUIRE(false);
}
static void link_blocks() {
  for (int i = 3; i < 6; i++)
    for (int j = 0; j < 2; j++) {
      auto &p = pairing[i][j];
      char name[] = {'d', char('0' + i), 'b', 0};
      auto b = linked[i][j] = load(name, 1 - j);
      connect(b, "emb", p.temporal, "pos");
      connect(b, "x", p.self, "query");
      if (i > 3)
        connect(p.temporal, "x", linked[i - 1][j], "newx");
    }
}

struct Post {
  Block *block;
  sd::Arg src[4], dst[5];
  void init(Block *b, int half, const sd::Arg *in, const sd::Arg *out) {
    block = b;
    for (int j = 0; j < 3; j++)
      src[j] = {in[j].key, (float *)in[j].data + 450 * 256 * half};
    int width[] = {256, 11, 10, 2};
    for (int j = 0; j < 4; j++)
      dst[j] = {out[j].key, (float *)out[j].data + 450 * width[j] * half};
  }
  static void *launch(void *ptr) {
    auto p = (Post *)ptr;
    p->block->call(p->src, p->dst);
    return nullptr;
  }
};
static void split_post(int i, const sd::Arg *in, const sd::Arg *out) {
  Post halves[2] = {};
  auto blocks = engine.step.warm ? linked[i] : post[i];
  for (int s = 0; s < 2; s++)
    halves[s].init(blocks[s], s, in, out);
  buddy.run(Post::launch, halves + 1);
  Post::launch(halves);
  buddy.join();
}

static void load_branches() {
  for (char kind : {'d', 'm'})
    for (int i = 0; i < 6; i++)
      for (char suffix : {'a', 'b', 'c'}) {
        if (!i && suffix == 'c')
          continue;
        char name[] = {kind, char('0' + i), suffix, 0};
        if (kind == 'd' && i >= 3 && suffix != 'c') {
          if (suffix == 'b')
            for (int j = 0; j < 2; j++)
              post[i][j] = load(name, 1 - j);
          continue;
        }
        load(name, kind == 'd');
      }
  for (int i = 3; i <= 5; i++) {
    for (int side = 0; side < 2; side++)
      pairing[i][side].setup(side, i);
    for (auto &p : pairing[i])
      p.link(pairing[i]);
  }
  link_blocks();
  buddy.start();
}
