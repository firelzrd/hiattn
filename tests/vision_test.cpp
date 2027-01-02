// The host side of images: weights, sizes, resizing and prompts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <gufo/ext/sha256.hpp>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "fixture.hpp"
#include "tiny_gguf.hpp"
#include "tiny_model.hpp"
#include "vision/prompt.hpp"
#include "vision/resize.hpp"
#include "vision/weights.hpp"

using namespace gufo::models::muse_glimmer;
using namespace gufo::models::muse_glimmer::vision;

namespace {

void TestWeights() {
  std::string error = "unset";
  const test::TinyModel text_only;
  CHECK(!VisionWeights::Open(text_only.path, &error) && error.empty());
  const test::TinyModel tiny({}, true);
  const auto weights = VisionWeights::Open(tiny.path, &error);
  CHECK(weights && error.empty());
  CHECK(weights->config.HeadDim() == 96 && weights->config.full[1] == 1);
  CHECK(weights->layers.size() == 2);
  for (const char* tensor :
       {"model.vision_tower.layers.1.mlp.fc2.weight",
        "model.vision_tower.layers.0.attn.q_proj.weight_min",
        "model.vision_projection.weight"}) {
    const test::TinyModel broken(tensor, true);
    CHECK(!VisionWeights::Open(broken.path, &error));
    CHECK(error.find(tensor) != std::string::npos);
  }

  // Codes 0 and 15 of a group, then bfloat16 rounding: 1 + 2^-8 is halfway
  // between two values and goes to the even one.
  std::vector<std::uint8_t> codes(16, 0xF0);
  const std::uint8_t half_one[2] = {0x00, 0x3C};
  const std::uint8_t minus_two[2] = {0x00, 0xC0};
  float row[32];
  DecodeRow(QuantizedMatrix{1, 32, codes.data(), half_one, minus_two}, 0, row);
  CHECK(row[0] == -2.0F && row[1] == 13.0F);
  std::vector<std::uint8_t> bytes(32, 1);
  bytes[1] = 0xFF;
  const std::uint8_t tied[2] = {0x04, 0x3C};  // 1 + 2^-8
  DecodeRow(QuantizedMatrix{1, 32, bytes.data(), tied, nullptr}, 0, row);
  CHECK(row[0] == 1.0F && row[1] == -1.0F);
}

/// An mmproj file gives the encoder the weights that the safetensors give it.
void TestGguf() {
  std::string error;
  const test::TinyModel tiny({}, true);
  const auto want = VisionWeights::Open(tiny.path, &error);
  CHECK(want);
  const test::TinyVisionGguf files(*want);
  const auto got = VisionWeights::Open(files.file, &error);
  if (!got)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(got && got->layers.size() == want->layers.size());
  CHECK(got->config.full == want->config.full);
  CHECK(got->patch == want->patch && got->positions == want->positions);
  const auto same = [](const auto& a, const auto& b) {
    CHECK(a.rows == b.rows && a.cols == b.cols);
    std::vector<float> x(a.cols), y(b.cols);
    for (std::uint32_t row = 0; row < a.rows; ++row) {
      DecodeRow(a, row, x.data());
      DecodeRow(b, row, y.data());
      CHECK(x == y);
    }
  };
  for (std::size_t i = 0; i < want->layers.size(); ++i) {
    const auto& a = got->layers[i];
    const auto& b = want->layers[i];
    for (const auto part :
         {&VisionLayer::q, &VisionLayer::k, &VisionLayer::v, &VisionLayer::o,
          &VisionLayer::up, &VisionLayer::down}) {
      same((a.*part).weight, (b.*part).weight);
      CHECK((a.*part).bias == (b.*part).bias);
    }
  }
  same(got->adapter_in, want->adapter_in);
  same(got->adapter_out, want->adapter_out);
  same(got->projection, want->projection);
}

gufo::core::Image Pattern(std::uint32_t width, std::uint32_t height) {
  gufo::core::Image out{width, height, {}};
  for (std::uint32_t y = 0; y < height; ++y) {
    for (std::uint32_t x = 0; x < width; ++x) {
      for (std::uint32_t c = 0; c < 3; ++c)
        out.pixels.push_back(
            std::uint8_t(x * x * 7 + y * 13 + x * y * 3 + c * 101));
    }
  }
  return out;
}

void TestSizes() {
  const auto fixture = test::LoadFixture("vision.json");
  const auto number = [](const gufo::json::Value& value) {
    return static_cast<std::uint32_t>(value.as_size(0));
  };
  for (const auto& entry : fixture.find("grids")->items()) {
    const auto& v = entry.items();
    const TokenGrid grid = GridFor(number(v[0]), number(v[1]), 28, 4096);
    CHECK((grid == TokenGrid{number(v[2]), number(v[3])}));
  }
  CHECK((GridFor(500, 500, 28, 4096) == TokenGrid{18, 18}));
  CHECK((GridFor(5000, 5000, 28, 4096) == TokenGrid{64, 64}));
  CHECK((GridFor(1000000, 1, 28, 4096) == TokenGrid{4096, 1}));
  for (const auto& entry : fixture.find("resizes")->items()) {
    const auto& v = entry.items();
    const auto image = ResizeLanczos(Pattern(number(v[0]), number(v[1])),
                                     number(v[2]), number(v[3]));
    CHECK(gufo::crypto::Sha256Hex(image.pixels) == v[4].str());
  }
}

/// The grids that are equally close to the shape of an image, which are the
/// answer's candidates when there are two or more. The arithmetic is GridFor's.
std::vector<TokenGrid> ClosestGrids(std::uint32_t width, std::uint32_t height) {
  constexpr std::uint32_t kToken = 28;
  constexpr std::uint32_t kMax = 4096;
  double down = static_cast<double>(height) / kToken;
  double across = static_cast<double>(width) / kToken;
  const double ratio = across / down;
  if (down * across > kMax) {
    down = std::sqrt(kMax / ratio);
    across = down * ratio;
  }
  const double shape = static_cast<double>(height) / width;
  std::vector<TokenGrid> grids;
  std::vector<double> distances;
  for (const double h : {std::ceil(down), std::floor(down)}) {
    for (const double w : {std::ceil(across), std::floor(across)}) {
      if (h < 1.0 || w < 1.0 || h * w > kMax)
        continue;
      const TokenGrid grid{static_cast<std::uint32_t>(w),
                           static_cast<std::uint32_t>(h)};
      if (std::ranges::find(grids, grid) != grids.end())
        continue;
      grids.push_back(grid);
      distances.push_back(std::abs(h / w - shape));
    }
  }
  const double nearest = *std::ranges::min_element(distances);
  std::vector<TokenGrid> closest;
  for (std::size_t i = 0; i < grids.size(); ++i) {
    if (distances[i] == nearest)
      closest.push_back(grids[i]);
  }
  return closest;
}

/// transformers' grids for 6,603 sizes. GridFor must give the same one unless
/// two grids are equally close: then transformers takes the one that a Python
/// set yields first, and GridFor the larger.
void TestGridsAgainstTransformers() {
  std::ifstream file(std::string(MUSE_GLIMMER_FIXTURES) +
                     "/vision_smart_resize.txt");
  CHECK(file);
  std::size_t sizes = 0;
  std::size_t ties = 0;
  std::size_t different = 0;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream fields(line);
    std::uint32_t height = 0, width = 0, target_height = 0, target_width = 0;
    CHECK(fields >> height >> width >> target_height >> target_width);
    CHECK(target_height % 28 == 0 && target_width % 28 == 0);
    const TokenGrid want{target_width / 28, target_height / 28};
    const TokenGrid got = GridFor(width, height, 28, 4096);
    ++sizes;
    const auto closest = ClosestGrids(width, height);
    if (closest.size() < 2) {
      if (!(got == want))
        std::fprintf(stderr, "%u wide by %u high: got %ux%u, want %ux%u\n",
                     width, height, got.width, got.height, want.width,
                     want.height);
      CHECK(got == want);
      continue;
    }
    ++ties;
    different += got == want ? 0 : 1;
    CHECK(std::ranges::find(closest, want) != closest.end());
    CHECK(std::ranges::find(closest, got) != closest.end());
    for (const TokenGrid& grid : closest)
      CHECK(got.width * got.height >= grid.width * grid.height);
  }
  std::printf(
      "%zu sizes, %zu with two equally close grids, %zu of them differ\n",
      sizes, ties, different);
  // The counts in MODEL.md.
  CHECK(sizes == 6603 && ties == 656 && different == 578);
}

std::shared_ptr<const PreparedImage> Image(std::uint32_t tokens,
                                           std::uint8_t mark) {
  auto out = std::make_shared<PreparedImage>();
  out->tokens = tokens;
  out->digest[0] = mark;
  return out;
}

void TestPrompts() {
  const ImageTokens special{90, 91, 92};
  const std::vector images{Image(2, 1), Image(3, 2)};
  std::span<const std::shared_ptr<const PreparedImage>> left = images;
  std::vector<TokenId> tokens;
  std::vector<PlacedImage> placed;
  const std::vector<TokenId> text{1, 91, 2, 91, 3};
  Expand(text, special, &left, &tokens, &placed);
  CHECK(left.empty());
  CHECK((tokens ==
         std::vector<TokenId>{1, 90, 91, 91, 92, 2, 90, 91, 91, 91, 92, 3}));
  CHECK(placed.size() == 2 && placed[0].first == 2 && placed[1].first == 7);

  const ImageIdentity identity = Identify(placed);
  CHECK(identity.prefixes.size() == 2 && !identity.all.empty());
  CHECK(identity.prefixes[0].token_count == 2 &&
        identity.prefixes[0].identity.empty());
  CHECK(identity.prefixes[1].identity == Identify({placed.data(), 1}).all);
  auto other = placed;
  other[1].image = Image(3, 3);
  CHECK(Identify(other).all != identity.all);
  other = placed;
  other[1].first += 1;
  CHECK(Identify(other).all != identity.all);

  // The token 2 becomes 4, 5: the second image moves with what follows.
  const std::vector<TokenId> longer{1,  90, 91, 91, 92, 4, 5,
                                    90, 91, 91, 91, 92, 3};
  auto moved = Realign(placed, longer, 91, 5, 6, 7);
  CHECK(moved && (*moved)[0].first == 2 && (*moved)[1].first == 8);
  // It is inside the part that changed.
  moved = Realign(placed, longer, 91, 5, 11, 12);
  CHECK(moved && (*moved)[1].first == 8);
  // The change cuts it, or lost it.
  CHECK(!Realign(placed, longer, 91, 8, 11, 12));
  CHECK(!Realign(placed, longer, 91, 5, 11, 9));
}

}  // namespace

int main() {
  TestWeights();
  TestGguf();
  TestSizes();
  TestGridsAgainstTransformers();
  TestPrompts();
  std::puts("vision: ok");
  return 0;
}
