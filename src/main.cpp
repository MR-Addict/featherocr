#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    const std::string_view arg = argc == 2 ? argv[1] : "";
    if (arg == "--version") {
        std::cout << "FeatherOCR " << FEATHER_VERSION << '\n';
        return 0;
    }
    if (arg == "--help" || argc == 1) {
        std::cout << "Usage: featherocr [--help | --version]\n"
                     "Development build: image recognition is unavailable.\n";
        return 0;
    }
    std::cerr << "Unsupported input. No OCR model is included in this build.\n";
    return 2;
}
