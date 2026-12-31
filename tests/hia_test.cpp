// The length from which HIA is used: a number stays, "auto" is measured.
#include "hip/hia.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>

#include "check.hpp"

using namespace gufo::models::muse_glimmer;

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  constexpr std::uint32_t kKvHeads = 2;
  // On unless turned off.
  const rocm::HiaOptions usual;
  CHECK(usual.On() && usual.measure && usual.measure_prompt);
  CHECK(setenv("MUSE_GLIMMER_HIA", "1088,16,62,8", 1) == 0);
  CHECK(setenv("MUSE_GLIMMER_HIA_PROMPT", "auto,384,512", 1) == 0);

  // HIA is used from where the two lines cross.
  const auto start = [](std::array<double, 2> full, std::array<double, 2> hia,
                        std::uint32_t least) {
    return rocm::HiaStart({.keys = {65536, 196608},
                           .full = {full[0], full[1]},
                           .hia = {hia[0], hia[1]}},
                          least);
  };
  CHECK(start({1, 3}, {2, 2}, 49216) == 131072);
  CHECK(start({1, 3}, {2.001, 2.001}, 49216) == 132096);  // whole steps
  CHECK(start({2, 6}, {1, 1}, 49216) == 49216);           // 32768 is too short
  CHECK(start({1, 2}, {3, 5}, 49216) == 0);               // falls behind
  CHECK(start({1, 1}, {1, 1}, 49216) == 49216);
  CHECK(start({1, 2}, {40, 40}, 49216) == 0);  // beyond any context

  // A number stays, and a short context does not need a measurement.
  CHECK(rocm::Hia().min == 1088 && !rocm::Hia().measure);
  CHECK(rocm::Hia().prompt_min == 24640 && rocm::Hia().measure_prompt);
  rocm::HiaCalibrate(kKvHeads, 24640, 2048);
  CHECK(rocm::Hia().prompt_min == 24640 && rocm::Hia().measure_prompt);
  rocm::HiaCalibrate(kKvHeads, 262144, 2048);
  CHECK(rocm::Hia().min == 1088 && !rocm::Hia().measure_prompt);
  const std::uint32_t measured = rocm::Hia().prompt_min;
  CHECK(measured == 0 || measured >= 24640);
  rocm::HiaCalibrate(kKvHeads, 262144, 2048);
  CHECK(rocm::Hia().prompt_min == measured);
}
