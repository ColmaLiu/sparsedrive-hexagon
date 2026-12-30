// Board client. Each cDSP has its own unsigned domain, contexts and vote.
#include "HTP/QnnHtpDevice.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include <arm_neon.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

[[noreturn]] static void abort_run(int);
#define REQUIRE(x)                                                             \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "failed at %d: %s\n", __LINE__, #x);                     \
      abort_run(2);                                                            \
    }                                                                          \
  } while (0)
#define Q(x)                                                                   \
  do {                                                                         \
    auto rc = (x);                                                             \
    if (rc) {                                                                  \
      fprintf(stderr, "QNN line %d %s = %llu (code %u)\n", __LINE__, #x,       \
              (unsigned long long)rc, (unsigned)(rc & 0xffff));                \
      abort_run(3);                                                            \
    }                                                                          \
  } while (0)
static double now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1000. + t.tv_nsec * 1e-6;
}
static void *lib(const char *p) {
  void *h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    fprintf(stderr, "%s: %s\n", p, dlerror());
    abort_run(4);
  }
  return h;
}
static void *(*alloc_rpc)(int, unsigned, int);
static int (*to_fd)(void *);
static void (*free_rpc)(void *);
static QNN_INTERFACE_VER_TYPE q;
static QNN_SYSTEM_INTERFACE_VER_TYPE s;
static Qnn_BackendHandle_t backend;
static QnnHtpDevice_PerfInfrastructure_t perf;
static const QnnDevice_PlatformInfo_t *plat;
static void *binary;
static size_t bytes;
static QnnSystemContext_GraphInfo_t *graph;
static constexpr int ndev = 2;
static int niter;
static float *images[6];
static const int pix = 256 * 704 * 3;
static int count(Qnn_Tensor_t &t) {
  REQUIRE(t.version == 1 || t.version == 2);
  int n = 1;
  for (unsigned i = 0; i < t.v1.rank; i++)
    n *= t.v1.dimensions[i];
  return n;
}
static int width(Qnn_DataType_t t) {
  switch (t) {
  case QNN_DATATYPE_FLOAT_32:
    return 4;
  case QNN_DATATYPE_FLOAT_16:
  case QNN_DATATYPE_UFIXED_POINT_16:
    return 2;
  case QNN_DATATYPE_UFIXED_POINT_8:
    return 1;
  default:
    fprintf(stderr, "dtype %x\n", (int)t);
    abort_run(5);
  }
}
static void *bindmem(Qnn_ContextHandle_t ctx, Qnn_Tensor_t &t) {
  int n = count(t);
  auto &v = t.v1;
  void *p = alloc_rpc(25, 1, n * width(v.dataType));
  REQUIRE(p);
  Qnn_MemDescriptor_t desc = QNN_MEM_DESCRIPTOR_INIT;
  desc.memShape = {v.rank, v.dimensions, nullptr};
  desc.dataType = v.dataType;
  desc.memType = QNN_MEM_TYPE_ION;
  desc.ionInfo.fd = to_fd(p);
  REQUIRE(desc.ionInfo.fd >= 0);
  v.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
  Q(q.memRegister(ctx, &desc, 1, &v.memHandle));
  return p;
}
static void pack(uint8_t *dst, const float *src) {
  constexpr int row = 710 * 3;
  static const float mean[] = {123.675f, 116.28f, 103.53f};
  static const float sd[] = {58.395f, 57.12f, 57.375f};
  auto edge = [](uint8_t *p, int n) {
    for (int j = 0; j < n; ++j) {
      *p++ = 124;
      *p++ = 116;
      *p++ = 104;
    }
  };
  edge(dst, 710 * 3 + 3);
  dst += 3 * row + 9;
  for (int r = 0; r < 256; r++) {
    for (int j = 0; j < 704; j += 8) {
      float32x4x3_t a = vld3q_f32(src), b = vld3q_f32(src + 12);
      uint8x8x3_t z;
      for (int k = 0; k < 3; k++) {
        auto q = [&](float32x4_t x) {
          return vqmovn_u32(vcvtnq_u32_f32(
              vaddq_f32(vmulq_n_f32(x, sd[k]), vdupq_n_f32(mean[k]))));
        };
        z.val[k] = vqmovn_u16(vcombine_u16(q(a.val[k]), q(b.val[k])));
      }
      vst3_u8(dst + j * 3, z);
      src += 24;
    }
    edge(dst + 704 * 3, 6);
    dst += row;
  }
  edge(dst, 710 * 3 - 3);
}
struct Worker {
  int id;
  uint32_t vote;
  Qnn_DeviceHandle_t dev;
  Qnn_ContextHandle_t ctx;
  Qnn_GraphHandle_t g;
  void power() {
    Q(perf.createPowerConfigId(id, 0, &vote));
    QnnHtpPerfInfrastructure_PowerConfig_t p = {}, poll = {};
    p.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    auto &d = p.dcvsV3Config;
    d.contextId = vote;
    d.setDcvsEnable = 1;
    d.dcvsEnable = 0;
    d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    d.setSleepLatency = 1;
    d.sleepLatency = 40;
    d.setBusParams = d.setCoreParams = 1;
    d.busVoltageCornerMin = d.busVoltageCornerTarget = d.busVoltageCornerMax =
        d.coreVoltageCornerMin = d.coreVoltageCornerTarget =
            d.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    poll.option =
        QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    poll.rpcControlLatencyConfig = 100;
    const QnnHtpPerfInfrastructure_PowerConfig_t *arr[] = {&p, &poll, nullptr};
    Q(perf.setPowerConfig(vote, arr));
  }
  void init(int i) {
    id = i;
    QnnDevice_PlatformInfo_t one = QNN_DEVICE_PLATFORM_INFO_INIT;
    for (unsigned j = 0; j < plat->v1.numHwDevices; j++)
      if (plat->v1.hwDevices[j].v1.deviceId == (unsigned)i)
        one.v1 = {1, plat->v1.hwDevices + j};
    REQUIRE(one.v1.numHwDevices == 1);
    QnnDevice_Config_t sel = {}, pd = {};
    sel.option = QNN_DEVICE_CONFIG_OPTION_PLATFORM_INFO;
    sel.hardwareInfo = &one;
    QnnHtpDevice_CustomConfig_t config = {};
    config.option = QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD;
    config.useSignedProcessDomain = {(uint32_t)i, false};
    pd.option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
    pd.customConfig = &config;
    const QnnDevice_Config_t *arr[] = {&sel, &pd, nullptr};
    Q(q.deviceCreate(nullptr, arr, &dev));
    power();
    if (!niter)
      return;
    Q(q.contextCreateFromBinary(backend, dev, nullptr, binary, bytes, &ctx,
                                nullptr));
    REQUIRE(graph->version >= 1 && graph->version <= 3);
    auto &info = graph->graphInfoV1;
    REQUIRE(info.numGraphInputs == 1 && info.numGraphOutputs == 4);
    Q(q.graphRetrieve(ctx, info.graphName, &g));
  }
};
static QnnSystemContext_Handle_t cam_system;
static pthread_rwlock_t submit_lock = PTHREAD_RWLOCK_INITIALIZER;
static pthread_mutex_t lane[2] = {PTHREAD_MUTEX_INITIALIZER,
                                  PTHREAD_MUTEX_INITIALIZER};
static double longest[2];
static void execute(int device, Qnn_GraphHandle_t graph, Qnn_Tensor_t *in,
                    unsigned ni, Qnn_Tensor_t *out, unsigned no) {
  pthread_mutex_lock(&lane[device]);
  pthread_rwlock_rdlock(&submit_lock);
  double begin = now();
  auto status = q.graphExecute(graph, in, ni, out, no, nullptr, nullptr);
  double elapsed = now() - begin;
  pthread_rwlock_unlock(&submit_lock);
  if (elapsed > longest[device])
    longest[device] = elapsed;
  pthread_mutex_unlock(&lane[device]);
  Q(status);
  if (elapsed >= 40) {
    fprintf(stderr, "cDSP%d graph took %.3f ms\n", device, elapsed);
    abort_run(7);
  }
}
#include "pipeline.h"
int main(int argc, char **argv) {
  setbuf(stdout, nullptr);
  auto get = (decltype(&QnnInterface_getProviders))dlsym(
      lib("libQnnHtp.so"), "QnnInterface_getProviders");
  auto getsys = (decltype(&QnnSystemInterface_getProviders))dlsym(
      lib("libQnnSystem.so"), "QnnSystemInterface_getProviders");
  REQUIRE(get && getsys);
  uint32_t n;
  const QnnInterface_t **api;
  Q(get(&api, &n));
  REQUIRE(n);
  q = api[0]->QNN_INTERFACE_VER_NAME;
  const QnnSystemInterface_t **sys;
  Q(getsys(&sys, &n));
  REQUIRE(n);
  s = sys[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  Q(q.backendCreate(nullptr, nullptr, &backend));
  Q(q.deviceGetPlatformInfo(nullptr, &plat));
  REQUIRE(plat);
  for (unsigned i = 0; i < plat->v1.numHwDevices; i++) {
    auto &h = plat->v1.hwDevices[i].v1;
    auto *e = (QnnHtpDevice_DeviceInfoExtension_t *)h.deviceInfoExtension;
    printf("device %u cores %u", h.deviceId, h.numCores);
    if (e)
      printf(" soc %u vtcm %zu arch %d", e->onChipDevice.socModel,
             e->onChipDevice.vtcmSize, e->onChipDevice.arch);
    puts("");
  }
  REQUIRE(argc == 2);
#ifdef CUSTOM
  if (strcmp(argv[1], "check"))
#endif
  {
    // Avoid the cross toolchain's C23 strtol import on older board glibc.
    for (const char *p = argv[1]; *p; p++) {
      REQUIRE(*p >= '0' && *p <= '9' && niter <= 8);
      niter = niter * 10 + (*p - '0');
    }
    REQUIRE(niter > 0 && niter <= 81);
  }
  auto rpc = lib("libcdsprpc.so");
  alloc_rpc = (decltype(alloc_rpc))dlsym(rpc, "rpcmem_alloc");
  free_rpc = (decltype(free_rpc))dlsym(rpc, "rpcmem_free");
  to_fd = (decltype(to_fd))dlsym(rpc, "rpcmem_to_fd");
  REQUIRE(alloc_rpc && free_rpc && to_fd);
  QnnDevice_Infrastructure_t infra = nullptr;
  Q(q.deviceGetInfrastructure(&infra));
  REQUIRE(infra);
  perf = infra->perfInfra;
  return evaluate();
}
