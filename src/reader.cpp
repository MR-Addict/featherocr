#include "ctc.h"
#include "weights.h"
#include <net.h>
#include "packed.h"
#include <algorithm>
#include <istream>
#include <iterator>
#include <memory>
#include <string_view>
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
        stbi_load_from_memory(bytes.data(), bytes.size(), &w, &h, &channels, 3), stbi_image_free);
    if (!pixels) throw std::invalid_argument("image decode failed");
    if (std::equal(pixels.get() + 3, pixels.get() + 3*w*h, pixels.get())) return {};
    // Allow horizontal space for short words; keep the time axis at 16 steps.
    const int dw = std::clamp(int(std::nearbyint(w * 32.0 * 1.2 / h)), 12, 128);
    ncnn::Mat input(128, 32, 3);
    input.fill(0.f);
    for (int y = 0; y < 32; ++y) {
        const double sy = std::clamp((y + .5) * h / 32 - .5, 0., h - 1.);
        const int top = int(sy), bottom = std::min(top + 1, h - 1);
        for (int x = 0; x < dw; ++x) {
            const double sx = std::clamp((x + .5) * w / dw - .5, 0., w - 1.);
            const int left = int(sx), right = std::min(left + 1, w - 1);
            for (int c = 0; c < 3; ++c) {
                auto sample = [&](int row) {
                    auto p = pixels.get() + 3*row*w + (2-c); // stb RGB to BGR
                    return p[left*3] + (p[right*3] - p[left*3]) * (sx - left);
                };
                const double a = sample(top), b = sample(bottom);
                input.channel(c).row(y)[x] = std::round(a + (b-a)*(sy-top)) / 127.5f - 1.f;
            }
        }
    }
    return input;
}

Reading recognize(std::istream& stream) {
    auto input = input_tensor(stream);
    if (input.empty()) return {};
    ncnn::Net net;
    net.register_custom_layer("Packed", make_packed);
    net.opt.use_bf16_storage = true;
    // Reserve a core for forwarding on four-core routers.
    net.opt.num_threads = sysconf(_SC_NPROCESSORS_ONLN) >= 4 ? 3 : 2;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = false;
    if (net.load_param_mem(graph) || net.load_model(weights) != int(sizeof weights))
        throw std::runtime_error("model load failed");
    auto ex = net.create_extractor();
    ncnn::Mat output;
    if (ex.input("in0", input) || ex.extract("out0", output) || output.c != 1 ||
        output.h != 16 || output.w != sizeof alphabet || output.elempack != 1)
        throw std::runtime_error("invalid model output");
    auto result = decode(output.h, alphabet, [&](int c, int t) { return output.row(t)[c]; });
    if (result.text.empty()) return result;
    std::string key = result.text;
    for (auto& c : key) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    auto entry = std::lower_bound(std::begin(vocabulary), std::end(vocabulary), key,
        [](const Entry& e, std::string_view k) { return e.text < k; });
    unsigned count = entry != std::end(vocabulary) && entry->text == key ? entry->count : 0;
    // Compensate for longer CTC paths and use a bounded in-domain frequency prior.
    double weighted = result.score * (1+count) * (1+key.size());
    result.score = weighted / (1 - result.score + weighted);
    return result;
}
