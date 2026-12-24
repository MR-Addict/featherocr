#pragma once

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
