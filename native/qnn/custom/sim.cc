// Exercise the same HVX functions as the package, without any captured inputs.
#include "kernels.h"
#include <stdio.h>
alignas(128) static float anchors[320], result[320], info[] = {.5f, 1};
alignas(128) static Half delta[320], rows[832];
alignas(128) static float logits[2496], camera[3328], weights[832];
int main() {
  for (int j = 0; j < 320; j++) {
    anchors[j] = j - 160;
    delta[j] = .25f;
  }
  for (int id = 0; id < 4; id++) {
    update(anchors, delta, result, 8, id, 4);
    cam_table(logits, camera, 13, id, 4);
  }
  for (int j = 0; j < 320; j++)
    if (result[j] != anchors[j] + .25f)
      return 1;
  for (int id = 0; id < 4; id++) {
    box_update(anchors, delta, info, result, 24, id, 4);
    prep_norm(rows, camera, weights, 2, id, 4);
  }
  for (int j = 0; j < 264; j++)
    if (result[j] != anchors[j] + (j % 11 >= 8 ? .5f : .25f))
      return 2;
  for (float v : weights)
    if (!(fabsf(v - 4096.f / (6 * 4 * 13)) < .001f))
      return 3;
  puts("Map update, box update and uniform detection weights passed");
  return 0;
}
