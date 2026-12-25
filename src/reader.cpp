#include "ctc.h"
#include "weights.h"
#include <net.h>
#include "packed.h"
#include <algorithm>
#include <array>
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

static int scaled_width(int w, int h, double stretch) {
    return std::clamp(int(std::nearbyint(w * input_height * stretch / h)), 12, input_width);
}

static ncnn::Mat resize_line(const unsigned char* pixels, int w, int h, int dw);

static ncnn::Mat input_tensor(std::istream& stream, ncnn::Mat* alternate=nullptr) {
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
#ifdef FEATHER_VISUAL_V07
    return resize_line(pixels.get(),w,h,scaled_width(w,h,input_stretch));
#else
    const int dw = scaled_width(w,h,1.2);
    const int second_width = scaled_width(w,h,.95);
    if (alternate && dw != second_width)
        *alternate = resize_line(pixels.get(),w,h,second_width);
    return resize_line(pixels.get(),w,h,dw);
#endif
}

static ncnn::Mat resize_line(const unsigned char* pixels, int w, int h, int dw) {
#ifndef FEATHER_VISUAL_V07
    ncnn::Mat input(input_width, input_height, 3);
    input.fill(0.f);
    for (int y = 0; y < input_height; ++y) {
        const double sy = std::clamp((y + .5) * h / input_height - .5, 0., h - 1.);
        const int top = int(sy), bottom = std::min(top + 1, h - 1);
        for (int x = 0; x < dw; ++x) {
            const double sx = std::clamp((x + .5) * w / dw - .5, 0., w - 1.);
            const int left = int(sx), right = std::min(left + 1, w - 1);
            for (int c = 0; c < 3; ++c) {
                auto sample = [&](int row) {
                    auto p = pixels + 3*row*w + (2-c); // stb RGB to BGR
                    return p[left*3] + (p[right*3] - p[left*3]) * (sx - left);
                };
                const double a = sample(top), b = sample(bottom);
                input.channel(c).row(y)[x] = std::round(a + (b-a)*(sy-top)) / 127.5f - 1.f;
            }
        }
    }
    return input;
#else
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
        const unsigned char* top_pixels = pixels + 3 * top * w;
        const unsigned char* bottom_pixels = pixels + 3 * bottom * w;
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
#endif
}

static Reading infer(const ncnn::Net& net, const ncnn::Mat& input, Evidence* evidence) {
    auto ex = net.create_extractor();
    ncnn::Mat output;
    if (ex.input("in0", input) || ex.extract("out0", output) || output.c != 1 ||
        output.h != input_width/8 || output.w != sizeof alphabet || output.elempack != 1)
        throw std::runtime_error("invalid model output");
#ifdef FEATHER_VISUAL_V07
    (void)evidence;
    auto logit = [&](int c, int t) { return output.row(t)[c]; };
    return beam_decode_visual(output.h, alphabet, logit, 24);
#else
    auto frequency = [](std::string key) {
        for (auto& c : key) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        auto entry = std::lower_bound(std::begin(vocabulary), std::end(vocabulary), key,
            [](const Entry& e, std::string_view k) { return e.text < k; });
        return entry != std::end(vocabulary) && entry->text == key ? entry->count : 0;
    };
    auto logit = [&](int c, int t) { return output.row(t)[c]; };
    return beam_decode(output.h, alphabet, logit, frequency, evidence);
#endif
}

Reading recognize(std::istream& stream) {
#if defined(FEATHER_VISUAL_V07)
    auto input = input_tensor(stream);
#elif defined(FEATHER_SECOND_VIEW)
    ncnn::Mat alternate;
    auto input = input_tensor(stream,&alternate);
#else
    auto input = input_tensor(stream);
#endif
    if (input.empty()) return {};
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
#if defined(FEATHER_VISUAL_V07)
    return infer(net,input,nullptr);
#elif defined(FEATHER_SECOND_VIEW)
    Evidence evidence{};
    auto reading = infer(net,input,&evidence);
    auto rank = [](const Reading& r, const Evidence& e) {
        if (r.text.empty()) return -40.;
        double value=0;
        for (size_t i=0; i<e.size(); ++i) value+=e[i]*ranking[i];
        return value;
    };
    Evidence other=evidence;
    auto second = alternate.empty() ? reading : infer(net,alternate,&other);
    if (rank(second,other)>rank(reading,evidence)) {
        std::swap(reading,second);
        std::swap(evidence,other);
    }
    if (!reading.text.empty()) {
        static_assert(std::size(reliability) == std::tuple_size<Evidence>::value);
        static_assert(std::size(ranking) == std::tuple_size<Evidence>::value);
        static_assert(std::size(joint) == 3);
        double value = 0;
        for (size_t i=0; i<evidence.size(); ++i) value += evidence[i]*reliability[i];
        double agreement = reading.text==second.text;
        double weaker = std::clamp(rank(second,other),-8.,8.);
        value += agreement*joint[0] + weaker*joint[1] + agreement*weaker*joint[2];
        reading.score = 1./(1.+std::exp(-value));
    }
    return reading;
#else
    return infer(net,input,nullptr);
#endif
}
