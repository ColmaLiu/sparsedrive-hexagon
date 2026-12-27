// Each cDSP has its own QNN device, contexts and registered buffers.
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

#define REQUIRE(x)                                                             \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "failed at %d: %s\n", __LINE__, #x);                     \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)
#define Q(x)                                                                   \
  do {                                                                         \
    auto rc = (x);                                                             \
    if (rc) {                                                                  \
      fprintf(stderr, "QNN line %d %s = %llu (code %u)\n", __LINE__, #x,       \
              (unsigned long long)rc, (unsigned)(rc & 0xffff));                \
      exit(3);                                                                 \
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
    exit(4);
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
#ifdef BOARD
static constexpr int ndev = 2;
#else
static constexpr int ndev = 1;
#endif
static bool w8a8;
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
    exit(5);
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
static void encode(void *ptr, Qnn_Tensor_t &t, const float *src) {
  int n = count(t);
  REQUIRE(n == pix);
  auto &v = t.v1;
  if (v.dataType == QNN_DATATYPE_FLOAT_32) {
    memcpy(ptr, src, n * 4);
    return;
  }
  if (v.dataType == QNN_DATATYPE_FLOAT_16) {
    for (int i = 0; i < n; i++)
      ((__fp16 *)ptr)[i] = src[i];
    return;
  }
  auto so = v.quantizeParams.scaleOffsetEncoding;
  REQUIRE(v.quantizeParams.quantizationEncoding ==
              QNN_QUANTIZATION_ENCODING_SCALE_OFFSET &&
          so.scale > 0);
  REQUIRE(n % 8 == 0);
  const bool u8 = width(v.dataType) == 1;
  const auto sc = vdupq_n_f32(so.scale);
  const auto off = vdupq_n_s32(so.offset);
  for (int i = 0; i < n; i += 8) {
    auto quant = [&](const float *x) {
      return vqmovun_s32(
          vsubq_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x), sc)), off));
    };
    auto v = vcombine_u16(quant(src + i), quant(src + i + 4));
    if (u8)
      vst1_u8((uint8_t *)ptr + i, vqmovn_u16(v));
    else
      vst1q_u16((uint16_t *)ptr + i, v);
  }
}
struct Worker {
  int id;
  uint32_t vote;
  Qnn_DeviceHandle_t dev;
  Qnn_ContextHandle_t ctx;
  Qnn_GraphHandle_t g;
  Qnn_Tensor_t in, out[4];
  void *input, *outputs[4];
  void power() {
    Q(perf.createPowerConfigId(id, 0, &vote));
    QnnHtpPerfInfrastructure_PowerConfig_t p = {}, pm = {};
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
    // W8A8 uses the 100 us RPC latency vote on both targets.
    const QnnHtpPerfInfrastructure_PowerConfig_t *arr[4] = {&p};
    int at = 1;
    if (w8a8) {
      pm.option =
          QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
      pm.rpcControlLatencyConfig = 100;
      arr[at++] = &pm;
    }
#ifndef BOARD
    QnnHtpPerfInfrastructure_PowerConfig_t poll = {};
    poll.option =
        QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    poll.rpcPollingTimeConfig = 9999;

    arr[at++] = &poll;
#endif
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
    Q(q.contextCreateFromBinary(backend, dev, nullptr, binary, bytes, &ctx,
                                nullptr));
    REQUIRE(graph->version >= 1 && graph->version <= 3);
    auto &info = graph->graphInfoV1;
    REQUIRE(info.numGraphInputs == 1 && info.numGraphOutputs == 4);
    Q(q.graphRetrieve(ctx, info.graphName, &g));
    in = info.graphInputs[0];
    input = bindmem(ctx, in);
    for (int j = 0; j < 4; j++) {
      out[j] = info.graphOutputs[j];
      outputs[j] = bindmem(ctx, out[j]);
    }
  }
  void release() {
    Q(q.memDeRegister(&in.v1.memHandle, 1));
    free_rpc(input);
    for (int j = 0; j < 4; j++) {
      Q(q.memDeRegister(&out[j].v1.memHandle, 1));
      free_rpc(outputs[j]);
    }
    Q(q.contextFree(ctx, nullptr));
    Q(perf.destroyPowerConfigId(vote));
    Q(q.deviceFree(dev));
  }
};
#include "pipeline.h"
int main(int argc, char **argv) {
  setbuf(stdout, nullptr);

  REQUIRE(argc == 3);
  w8a8 = !strcmp(argv[1], "w8a8");
  REQUIRE(w8a8 || !strcmp(argv[1], "w8a16"));
  // Newer cross-toolchains can lower atoi to a glibc 2.38 entry point.
  for (const char *p = argv[2]; *p; ++p) {
    REQUIRE(*p >= '0' && *p <= '9' && niter < 10);
    niter = 10 * niter + (*p - '0');
  }
  REQUIRE(niter > 0 && niter <= 81);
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
  auto rpc = lib("libcdsprpc.so");
  alloc_rpc = (decltype(alloc_rpc))dlsym(rpc, "rpcmem_alloc");
  free_rpc = (decltype(free_rpc))dlsym(rpc, "rpcmem_free");
  to_fd = (decltype(to_fd))dlsym(rpc, "rpcmem_to_fd");
  REQUIRE(alloc_rpc && free_rpc && to_fd);
  QnnDevice_Infrastructure_t infra = nullptr;
  Q(q.deviceGetInfrastructure(&infra));
  REQUIRE(infra);
  perf = infra->perfInfra;

  char path[64];
  snprintf(path, sizeof path, "contexts/%s.bin", argv[1]);
  return evaluate(path, "outputs.raw");
}
