// Stop new submissions and drain any synchronous call before freeing graph
// state. All arrays/handles are zero initialized. This also works on a
// partially loaded block.
static void shutdown_graphs() {
  auto unbind = [](Qnn_Tensor_t &t) {
    if (t.v1.memType == QNN_TENSORMEMTYPE_MEMHANDLE && t.v1.memHandle) {
      auto rc = q.memDeRegister(&t.v1.memHandle, 1);
      if (rc)
        fprintf(stderr, "deregister error %llu\n", (unsigned long long)rc);
      t.v1.memHandle = nullptr;
    }
  };
  for (auto &view : views)
    if (view.group) {
      unbind(view.in);
      for (auto &v : view.out)
        unbind(v);
    }
  for (int j = nblocks - 1; j >= 0; j--) {
    auto &b = blocks[j];
    for (auto &v : b.in)
      unbind(v);
    for (auto &v : b.out)
      unbind(v);
  }
  for (int j = nblocks - 1; j >= 0; j--) {
    auto &b = blocks[j];
    if (b.ctx)
      q.contextFree(b.ctx, nullptr);
    if (b.system)
      s.systemContextFree(b.system);
    if (b.area && b.area != MAP_FAILED)
      munmap(b.area, b.size);
  }
#ifdef CUSTOM
  while (loaded)
    preload_close(package[--loaded]);
#endif
  for (int i = ndev - 1; i >= 0; i--) {
    auto &w = camera[i];

    if (w.ctx) {
      q.contextFree(w.ctx, nullptr);
    }
    if (w.dev) {
      perf.destroyPowerConfigId(w.vote);
      q.deviceFree(w.dev);
    }
  }
  if (cam_system)
    s.systemContextFree(cam_system);
  if (plat)
    q.deviceFreePlatformInfo(nullptr, plat);
  if (backend)
    q.backendFree(backend);
  if (binary && binary != MAP_FAILED)
    munmap(binary, bytes);
}
static void free_graph_memory() {
  for (int j = 0; j < nblocks; j++) {
    for (auto p : blocks[j].src)
      if (p)
        free_rpc(p);
    for (auto p : blocks[j].dst)
      if (p)
        free_rpc(p);
  }
  for (auto &v : views)
    if (v.group) {
      if (v.input)
        free_rpc(v.input);
      for (auto p : v.outputs)
        if (p)
          free_rpc(p);
    }
}
[[noreturn]] static void abort_run(int status) {
  pthread_rwlock_wrlock(&submit_lock);
  shutdown_graphs();
  // On failure a packing thread might still access host buffers. Let the
  // OS reclaim private mappings after all QNN resources have been released.
  fflush(nullptr);
  _Exit(status);
}
