#include "tonemap.h"
#include "color_grade.h"
#include "image_util.h"
#include "log_util.h"
#include "parallel.h"

#include <algorithm>
#include <vector>

namespace ks
{

void tonemap(const ConfigArgs &args, const fs::path &task_dir, int task_id)
{
    fs::path input_dir = args.load_path("input_dir");
    fs::path output_dir = args.contains("output_dir") ? args.load_path("output_dir") : task_dir;
    fs::create_directories(output_dir);

    std::unique_ptr<ToneMapper> tone_mapper = create_tone_mapper(args["tone_mapper"]);
    std::unique_ptr<PreGrade> pre_grade = args.contains("pre_grade") ? create_pre_grade(args["pre_grade"]) : nullptr;
    std::unique_ptr<PostGrade> post_grade =
        args.contains("post_grade") ? create_post_grade(args["post_grade"]) : nullptr;

    std::vector<fs::path> inputs;
    for (const auto &entry : fs::directory_iterator(input_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".exr") {
            inputs.push_back(entry.path());
        }
    }
    std::sort(inputs.begin(), inputs.end());

    get_default_logger().info("tonemap: {} EXR files in {}", inputs.size(), input_dir.string());

    parallel_for((int)inputs.size(), [&](int i) {
        const fs::path &in_path = inputs[i];
        int w = 0, h = 0;
        std::unique_ptr<float[]> float_data = load_from_exr(in_path, 3, w, h);

        std::vector<std::byte> u8(size_t(w) * size_t(h) * 3);
        const color3 *src = reinterpret_cast<const color3 *>(float_data.get());
        for (int p = 0; p < w * h; ++p) {
            color3 c = src[p];
            if (pre_grade)
                c = (*pre_grade)(c);
            c = (*tone_mapper)(c);
            if (post_grade)
                c = (*post_grade)(c);
            for (int k = 0; k < 3; ++k) {
                float s = linear_to_srgb(c[k]);
                u8[3 * p + k] = std::byte(uint8_t(std::lround(s * 255.0f)));
            }
        }

        fs::path out_path = output_dir / (in_path.stem().string() + ".png");
        save_to_png(u8.data(), w, h, 3, out_path);
    });
}

} // namespace ks