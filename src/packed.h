#pragma once

#ifdef FEATHER_ARM64
#include <arm/convolution_arm.h>
#include <cpu.h>
#include <modelbin.h>

// NCNN 20261020 AArch64 BF16 SGEMM, 8 output lanes per pack. Only the
// pointwise layers divisible into full tiles use this zero-copy format.
class Packed final : public ncnn::Convolution_arm {
public:
    int load_model(const ncnn::ModelBin& mb) override {
        weight_data = mb.load(weight_data_size / 2, 1);
        if (bias_term) bias_data = mb.load(num_output, 1);
        return weight_data.empty() || (bias_term && bias_data.empty()) ? -100 : 0;
    }

    int create_pipeline(const ncnn::Option& opt) override {
        if (!opt.use_bf16_storage || activation_type || kernel_w != 1 || kernel_h != 1 ||
            num_output <= 0 || num_output % 96 || weight_data_size % num_output) return -100;
        nT = opt.num_threads;
        const int k = weight_data_size / num_output;
        // Constrain this shortcut to the pinned network's proven tiling cases.
        const int tile = num_output == 96 && nT == 2 ? 24 : 32;
        if ((num_output != 96 && num_output != 192 && num_output != 384 && num_output != 768) ||
            k % 8 || k > 768 || ncnn::get_cpu_level2_cache_size() < 32768 ||
            ncnn::get_physical_cpu_count() < nT || (nT != 2 && nT != 3)) return -100;
        weight_sgemm_data = ncnn::Mat(tile * k, 1, num_output / tile, weight_data.data, size_t(2));
        return 0;
    }
};

inline ncnn::Layer* make_packed(void*) { return new Packed; }
#endif

// The input already has only 16 bits. Tabulate the same tanh approximation
// once at export instead of evaluating it for each pixel in every block.
class LookupGelu final : public ncnn::Layer {
public:
    LookupGelu() {
        one_blob_only = support_inplace = support_packing = support_bf16_storage = true;
    }
    int forward_inplace(ncnn::Mat& tensor, const ncnn::Option&) const override {
        if (tensor.elembits() != 16) return -100;
        const int count = tensor.w * tensor.h * tensor.d * tensor.elempack;
        for (int c = 0; c < tensor.c; ++c) {
            unsigned short* ptr = tensor.channel(c);
            for (int i = 0; i < count; ++i) ptr[i] = gelu_table[ptr[i]];
        }
        return 0;
    }
};

inline ncnn::Layer* make_gelu(void*) { return new LookupGelu; }
