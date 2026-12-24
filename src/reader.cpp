#include "ctc.h"
#include "weights.h"
#include <net.h>
#include <algorithm>
#include <istream>
#include <memory>
#include <vector>

#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 2048
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

static ncnn::Mat input_tensor(std::istream& stream) {
    constexpr int limit = 1024 * 1024;
    if (!stream) throw std::invalid_argument("cannot open input");
    std::vector<unsigned char> bytes;
    char buf[8192];
    while (stream) {
        stream.read(buf, sizeof buf);
        bytes.insert(bytes.end(), buf, buf + stream.gcount());
        if (bytes.size() > limit) throw std::invalid_argument("input exceeds 1 MiB");
    }
    int w, h, channels;
    if (stream.bad() || bytes.empty() || !stbi_info_from_memory(bytes.data(), bytes.size(), &w, &h, &channels)
        || w < 1 || h < 1 || w > 2048 || h > 2048 || w * h > 262144)
        throw std::invalid_argument("invalid or oversized PNG/JPEG");
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(bytes.data(), bytes.size(), &w, &h, &channels, 1), stbi_image_free);
    if (!pixels) throw std::invalid_argument("image decode failed");
    const int dw = std::clamp(int(std::nearbyint(w * 24.0 / h)), 1, 128);
    const int dh = std::clamp(int(std::nearbyint(h * 128.0 / w)), 1, 24);
    ncnn::Mat input(128, 24, 1);
    input.fill(0.f);
    for (int y = 0; y < dh; ++y) {
        float* dst = input.row(y + (24 - dh) / 2);
        const int sy = (2 * y + 1) * h / (2 * dh);
        for (int x = 0; x < dw; ++x) {
            const int sx = (2 * x + 1) * w / (2 * dw);
            dst[x] = 1.f - pixels.get()[sy * w + sx] / 255.f;
        }
    }
    return input;
}

Reading recognize(std::istream& stream) {
    auto input = input_tensor(stream);
    ncnn::Net net;
    net.opt.num_threads = 1;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = false;
    if (net.load_param_mem(graph) || net.load_model(weights) != int(sizeof weights))
        throw std::runtime_error("model load failed");
    auto ex = net.create_extractor();
    ncnn::Mat output;
    if (ex.input("in0", input) || ex.extract("out0", output) || output.c != sizeof alphabet ||
        output.h != 1 || output.w != 32 || output.elempack != 1)
        throw std::runtime_error("invalid model output");
    return decode(output.w, alphabet, [&](int c, int t) { return output.channel(c).row(0)[t]; });
}
