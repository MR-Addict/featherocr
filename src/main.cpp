#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <sys/resource.h>
#include "ctc.h"

#ifdef FEATHER_MODEL
#include "threshold.h"
Reading recognize(std::istream& stream);
#endif

int main(int argc, char** argv) {
    const auto start = std::chrono::steady_clock::now();
    const std::string_view arg = argc > 1 ? argv[1] : "";
    if (argc == 2 && arg == "--version") {
        std::cout << "FeatherOCR " << FEATHER_VERSION << '\n';
        return 0;
    }
    if (argc == 1 || (argc == 2 && arg == "--help")) {
        std::cout << "Usage: featherocr FILE|- [--json [--include-candidate]]\n       featherocr --help | --version\n";
#ifndef FEATHER_MODEL
        std::cout << "This build has no embedded model.\n";
#endif
        return 0;
    }
#ifndef FEATHER_MODEL
    std::cerr << "Build with FEATHER_MODEL=ON to read images.\n";
    return 3;
#else
    const bool candidate = argc == 4 && std::string_view(argv[3]) == "--include-candidate";
    const bool json = (argc == 3 || candidate) && std::string_view(argv[2]) == "--json";
    if ((argc != 2 && !json) || arg.empty() || arg.substr(0, 2) == "--") return 2;
    try {
        std::ifstream file;
        if (arg != "-") file.open(argv[1], std::ios::binary);
        const auto result = recognize(arg == "-" ? std::cin : file);
        const bool reject = result.text.empty() || result.score < threshold;
        if (json) {
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            long kib = usage.ru_maxrss;
#ifdef __APPLE__
            kib /= 1024;
#endif
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            const char* status = result.text.empty() ? "empty" : reject ? "low_confidence" : "ok";
            std::cout << '{';
            if (candidate) std::cout << "\"candidate\":\"" << result.text << "\",";
            std::cout << "\"text\":\"" << (reject ? "" : result.text) << "\",\"status\":\""
                      << status << "\",\"score\":" << std::setprecision(17) << result.score
                      << std::setprecision(6)
                      << ",\"elapsed_ms\":" << elapsed.count() << ",\"rss_kib\":" << kib << "}\n";
        } else if (!reject) std::cout << result.text << '\n';
        return reject ? 4 : 0;
    } catch (const std::invalid_argument& e) {
        std::cerr << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 3;
    }
#endif
}
