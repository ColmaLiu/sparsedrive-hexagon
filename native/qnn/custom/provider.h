#include "HTP/QnnHtpCommon.h"
#include "HTP/core/qhpi.h"
#include "QnnOpDef.h"
#include "QnnOpPackage.h"
#include "QnnSdkBuildId.h"
#include <string.h>
// Input and output codes: f = float, h = half, b = quantized byte in DDR.
// Sampling also reads four feature levels for each of the six cameras.
struct Operator {
  const char *name, *qualified, *function, *arguments, *results;
  int features;
};
#define OP(name, kernel, args, results, features)                              \
  {#name, "MapQ::" #name, "MapQ::" #kernel, args, results, features}
static constexpr Operator ops[] = {
    OP(Cameras, cam, "f", "f", 0),      OP(Update, upd, "fh", "f", 0),
    OP(Bank, bank, "fhhfhf", "fhf", 0), OP(RowMix, rowmix, "fffhf", "h", 24),
    OP(BoxCam, boxcam, "f", "f", 0),    OP(BoxMix, boxmix, "ffff", "h", 24),
    OP(BoxUpd, boxupd, "fhf", "f", 0),  OP(Pick, pick, "fhhfhf", "fhf", 0),
    OP(Pts, pts, "fff", "f", 0),        OP(BoxNorm, boxnorm, "hf", "f", 0)};
#undef OP
static constexpr int count = sizeof(ops) / sizeof(*ops);
static const char *names[count];
static Qnn_ApiVersion_t sdk = QNN_HTP_API_VERSION_INIT;
static Qnn_Version_t version = {
    QNN_OPSET_VERSION_MAJOR, QNN_OPSET_VERSION_MINOR, QNN_OPSET_VERSION_PATCH};
static QnnOpPackage_Info_t info = {
    "MapQ",           names, nullptr, count,    nullptr, 0,
    QNN_SDK_BUILD_ID, &sdk,  nullptr, &version, {}};
static Qnn_ErrorHandle_t validate(Qnn_OpConfig_t c) {
  auto &v = c.v1;
  if (!strcmp(v.packageName, "MapQ") && !v.numOfParams)
    for (auto &op : ops)
      if (!strcmp(v.typeName, op.name) &&
          v.numOfInputs == strlen(op.arguments) + op.features &&
          v.numOfOutputs == strlen(op.results))
        return QNN_SUCCESS;
  return QNN_OP_PACKAGE_ERROR_VALIDATION_FAILURE;
}
extern "C" Qnn_ErrorHandle_t mapProvider(QnnOpPackage_Interface_t *p) {
  if (!p)
    return QNN_OP_PACKAGE_ERROR_INVALID_ARGUMENT;
  p->interfaceVersion = {1, 4, 0};
  auto &v = p->v1_4;
  v.init = [](QnnOpPackage_GlobalInfrastructure_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  v.getInfo = [](const QnnOpPackage_Info_t **i) -> Qnn_ErrorHandle_t {
    for (int j = 0; j < count; j++)
      names[j] = ops[j].name;
    *i = &info;
    return QNN_SUCCESS;
  };
  v.terminate = []() -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
  v.validateOpConfig = validate;
  v.createOpImpl = [](QnnOpPackage_GraphInfrastructure_t, QnnOpPackage_Node_t,
                      QnnOpPackage_OpImpl_t *) -> Qnn_ErrorHandle_t {
    return QNN_OP_PACKAGE_ERROR_UNSUPPORTED_FEATURE;
  };
  v.freeOpImpl = [](QnnOpPackage_OpImpl_t) -> Qnn_ErrorHandle_t {
    return QNN_OP_PACKAGE_ERROR_UNSUPPORTED_FEATURE;
  };
  v.logInitialize = [](QnnLog_Callback_t, QnnLog_Level_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  v.logSetLevel = [](QnnLog_Level_t) -> Qnn_ErrorHandle_t {
    return QNN_SUCCESS;
  };
  v.logTerminate = []() -> Qnn_ErrorHandle_t { return QNN_SUCCESS; };
  return QNN_SUCCESS;
}
