#include "ctc.h"
#include "weights.h"
#include "threshold.h"
#include <net.h>
#include "packed.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <istream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 2048
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

static int scaled_width(int w, int h, double stretch) {
    return std::clamp(int(std::nearbyint(w * input_height * stretch / h)), 12, input_width);
}

static ncnn::Mat resize_line(const unsigned char* pixels, int w, int h, int dw, int stride);

struct Image {
    int w = 0, h = 0;
    std::vector<unsigned char> pixels;
};

static Image load_image(std::istream& stream) {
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
    Image image;
    image.w = w;
    image.h = h;
    image.pixels.assign(pixels.get(), pixels.get() + size_t(3) * w * h);
    return image;
}

static ncnn::Mat resize_line(const unsigned char* pixels, int w, int h, int dw, int stride) {
    // Matches train/online_synth.py::resize_line(width/height/input_stretch,
    // pad_mode='replicate') exactly: half-pixel bilinear sampling,
    // float64 accumulation, uint8 rounding by floor(v + 0.5), then edge replicate
    // to fill remaining columns, RGB -> BGR and x / 127.5 - 1.
    ncnn::Mat input(input_width, input_height, 3);
    std::array<int, input_width> left, right;
    std::array<double, input_width> fx;
    for (int x = 0; x < dw; ++x) {
        const double sx = std::clamp((x + 0.5) * w / dw - 0.5, 0., w - 1.);
        left[x] = int(sx);
        right[x] = std::min(left[x] + 1, w - 1);
        fx[x] = sx - left[x];
    }
    for (int y = 0; y < input_height; ++y) {
        const double sy = std::clamp((y + 0.5) * h / input_height - 0.5, 0., h - 1.);
        const int top = int(sy);
        const int bottom = std::min(top + 1, h - 1);
        const double fy = sy - top;
        float* rows[3] = {
            input.channel(0).row(y), input.channel(1).row(y), input.channel(2).row(y)
        };
        const unsigned char* top_pixels = pixels + 3 * top * stride;
        const unsigned char* bottom_pixels = pixels + 3 * bottom * stride;
        for (int x = 0; x < dw; ++x) {
            const unsigned char* ptl = top_pixels + left[x] * 3;
            const unsigned char* ptr = top_pixels + right[x] * 3;
            const unsigned char* pbl = bottom_pixels + left[x] * 3;
            const unsigned char* pbr = bottom_pixels + right[x] * 3;
            const double f = fx[x];
            for (int c = 0; c < 3; ++c) {
                const int offset = 2 - c; // stb RGB -> BGR
                const double tl = double(ptl[offset]);
                const double a = tl + (double(ptr[offset]) - tl) * f;
                const double bl = double(pbl[offset]);
                const double b = bl + (double(pbr[offset]) - bl) * f;
                double value = std::floor(a + (b - a) * fy + 0.5);
                value = std::clamp(value, 0., 255.);
                rows[c][x] = float(value) / 127.5f - 1.f;
            }
        }
        for (int c = 0; c < 3; ++c)
            for (int x = dw; x < input_width; ++x) rows[c][x] = rows[c][dw - 1];
    }
    return input;
}

static Reading infer(const ncnn::Net& net, const ncnn::Mat& input) {
    auto ex = net.create_extractor();
    ncnn::Mat output;
    if (ex.input("in0", input) || ex.extract("out0", output) || output.c != 1 ||
        output.h != input_width/8 || output.w != sizeof alphabet || output.elempack != 1)
        throw std::runtime_error("invalid model output");
    auto logit = [&](int c, int t) { return output.row(t)[c]; };
    return beam_decode_visual(output.h, alphabet, logit, 24);
}

static bool uniform_crop(const Image& image, int x0, int x1) {
    const unsigned char* first = image.pixels.data() + 3 * x0;
    for (int y = 0; y < image.h; ++y) {
        const unsigned char* row = image.pixels.data() + (size_t(3) * y * image.w);
        for (int x = x0; x < x1; ++x) {
            const unsigned char* p = row + 3 * x;
            if (p[0] != first[0] || p[1] != first[1] || p[2] != first[2]) return false;
        }
    }
    return true;
}

// Cut ultra-wide line crops at low vertical-projection valleys so each chunk
// fits input_width without horizontal squeezing. Background polarity is handled
// by measuring each column's deviation from the image median luma.
static std::vector<std::pair<int, int>> split_long_line(const Image& image, int max_chunk_w) {
    const int w = image.w, h = image.h;
    std::vector<double> luma(size_t(w) * h);
    for (int y = 0; y < h; ++y) {
        const unsigned char* row = image.pixels.data() + size_t(3) * y * w;
        for (int x = 0; x < w; ++x) {
            const unsigned char* p = row + 3 * x;
            luma[size_t(y) * w + x] = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
        }
    }
    std::vector<double> sorted = luma;
    auto middle = sorted.begin() + sorted.size() / 2;
    std::nth_element(sorted.begin(), middle, sorted.end());
    const double background = *middle;

    std::vector<double> energy(w, 0.0);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            energy[x] += std::fabs(luma[size_t(y) * w + x] - background);
    std::vector<double> smoothed(w, 0.0);
    for (int x = 0; x < w; ++x) {
        const int lo = std::max(0, x - 2), hi = std::min(w, x + 3);
        double sum = 0.0;
        for (int i = lo; i < hi; ++i) sum += energy[i];
        smoothed[x] = sum / (hi - lo);
    }

    std::vector<std::pair<int, int>> chunks;
    int start = 0;
    while (start < w) {
        if (w - start <= max_chunk_w) {
            chunks.push_back({start, w});
            break;
        }
        const int lo = start + max_chunk_w / 2;
        const int hi = start + max_chunk_w;
        int best = lo;
        double best_value = smoothed[lo], max_value = best_value;
        for (int x = lo + 1; x <= hi; ++x) {
            if (smoothed[x] < best_value) {
                best_value = smoothed[x];
                best = x;
            }
            max_value = std::max(max_value, smoothed[x]);
        }
        const double limit = best_value + 0.25 * (max_value - best_value);
        int left = best, right = best;
        while (left > lo && smoothed[left - 1] <= limit) --left;
        while (right < hi && smoothed[right + 1] <= limit) ++right;
        const int cut = std::clamp((left + right) / 2, lo, hi);
        chunks.push_back({start, cut});
        start = cut;
    }
    return chunks;
}

static Reading infer_crop(const ncnn::Net& net, const Image& image, int x0, int x1) {
    const int cw = x1 - x0;
    const int dw = scaled_width(cw, image.h, input_stretch);
    const ncnn::Mat input = resize_line(image.pixels.data() + 3 * x0, cw, image.h,
                                        dw, image.w);
    return infer(net, input);
}

Reading recognize(std::istream& stream) {
    const Image image = load_image(stream);
    if (image.pixels.empty()) return {};
    ncnn::Net net;
#ifdef FEATHER_ARM64
    net.register_custom_layer("Packed", make_packed);
#endif
    net.register_custom_layer("LookupGelu", make_gelu);
    net.opt.use_bf16_storage = true;
#ifdef FEATHER_ARM64
    // Reserve a core for forwarding on four-core routers.
    net.opt.num_threads = sysconf(_SC_NPROCESSORS_ONLN) >= 4 ? 3 : 2;
#else
    // SIMPLEOMP overhead on hybrid x86 CPUs outweighs parallelism for one line.
    net.opt.num_threads = 1;
#endif
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = false;
    if (net.load_param_mem(graph) || net.load_model(weights) != int(sizeof weights))
        throw std::runtime_error("model load failed");

    const int dw = scaled_width(image.w, image.h, input_stretch);
    const Reading original =
        infer(net, resize_line(image.pixels.data(), image.w, image.h, dw, image.w));
    // Accepted ordinary images always keep the single-inference result.
    if (!original.text.empty() && original.score >= threshold) return original;

    const bool ultra_wide = double(image.w) * input_height
        > double(image.h) * input_width * 1.25;
    if (ultra_wide) {
        const int max_chunk_w = input_width * image.h / input_height;
        if (max_chunk_w > 0) {
            const auto chunks = split_long_line(image, max_chunk_w);
            std::string text;
            double score = 0.0;
            int segments = 0;
            for (const auto& [x0, x1] : chunks) {
                if (x1 <= x0 || uniform_crop(image, x0, x1)) continue;
                const Reading part = infer_crop(net, image, x0, x1);
                if (part.text.empty()) continue;
                text += part.text;
                score = segments ? std::min(score, part.score) : part.score;
                ++segments;
            }
            // Only a confident multi-segment result replaces the rejected fallback.
            if (segments >= 2 && !text.empty() && score >= threshold)
                return {text, score};
        }
    }
    return original;
}
