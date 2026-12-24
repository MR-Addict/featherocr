#include "ctc.h"
#include "weights.h"
#include <net.h>
#include <algorithm>
#include <istream>
#include <memory>
#include <vector>
#include <unistd.h>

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
    if (std::all_of(pixels.get(), pixels.get()+w*h, [&](unsigned char p) {
            return p == pixels.get()[0];
        })) return {};
    const int dw = std::clamp(int(std::nearbyint(w * 32.0 / h)), 16, 128);
    ncnn::Mat input(128, 32, 3);
    input.fill(0.f);
    // Separable bilinear resampling, with a widened filter for downsampling.
    auto sample = [](const unsigned char* p, int stride, int pos, int from, int to) {
        const double scale = double(from) / to, radius = std::max(1., scale);
        const double center = (pos + .5) * scale - .5;
        double sum = 0, norm = 0;
        for (int i = std::max(0, int(std::ceil(center-radius))); i <= std::min(from-1, int(center+radius)); ++i) {
            double weight = 1. - std::abs(i-center)/radius;
            sum += p[i*stride]*weight;
            norm += weight;
        }
        return static_cast<unsigned char>(std::clamp(sum/norm + .5, 0., 255.));
    };
    std::vector<unsigned char> temp(dw*h);
    for (int y=0; y<h; ++y)
        for (int x=0; x<dw; ++x) temp[y*dw+x] = sample(pixels.get()+y*w, 1, x, w, dw);
    for (int y=0; y<32; ++y)
        for (int x=0; x<dw; ++x) {
            float value = sample(temp.data()+x, dw, y, h, 32) / 127.5f - 1.f;
            for (int c=0; c<3; ++c) input.channel(c).row(y)[x] = value;
        }
    return input;
}

Reading recognize(std::istream& stream) {
    auto input = input_tensor(stream);
    if (input.empty()) return {};
    ncnn::Net net;
    // Reserve a core for forwarding on four-core routers.
    net.opt.num_threads = sysconf(_SC_NPROCESSORS_ONLN) >= 4 ? 3 : 2;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = false;
    if (net.load_param_mem(graph) || net.load_model(weights) != int(sizeof weights))
        throw std::runtime_error("model load failed");
    auto ex = net.create_extractor();
    ncnn::Mat output;
    if (ex.input("in0", input) || ex.extract("out0", output) || output.c != sizeof alphabet ||
        output.h != 1 || output.w != 16 || output.elempack != 1)
        throw std::runtime_error("invalid model output");
    return decode(output.w, alphabet, [&](int c, int t) { return output.channel(c).row(0)[t]; });
}
