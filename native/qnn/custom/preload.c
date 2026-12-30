// On this unsigned PD the backend's lazy load fails on a cold package.
// Resolve QHPI eagerly after loading the backend, once per cDSP.
#include "preload.h"
#include "AEEStdErr.h"
#include <dlfcn.h>
#include <stdint.h>

int preload_open(const char *uri, remote_handle64 *handle) {
  void *module = dlopen("libSparseDrive.so", RTLD_NOW | RTLD_GLOBAL);
  if (!module)
    return AEE_EFAILED;
  *handle = (remote_handle64)(uintptr_t)module;
  return AEE_SUCCESS;
}
AEEResult preload_bind(remote_handle64 handle) {
  return dlsym((void *)(uintptr_t)handle, "mapProvider") ? AEE_SUCCESS
                                                         : AEE_EFAILED;
}
int preload_close(remote_handle64 handle) {
  return dlclose((void *)(uintptr_t)handle) ? AEE_EFAILED : AEE_SUCCESS;
}
