// Standalone CLI driver for the XiaoMi StableDiffusionOnDevice QNN pipeline.
// Mirrors the call sequence of makeup_jni.cpp without JNI or Android bitmaps.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "diffusion_solver.h"
#include "models/DecoderModel.h"
#include "prompt_solver.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Referenced by Timer (utils_base.h) but never defined in the compiled subset.
int timer_count = 0;
double timer_sum_elapsed = 0;

static void usage() {
    fprintf(stderr,
            "usage: sdq --path <runtime-dir> --prompt <text> [options]\n"
            "  --path      runtime root containing stable_diffusion/ trees (required)\n"
            "  --prompt    positive prompt (required)\n"
            "  --negative  negative prompt (default: empty)\n"
            "  --steps     sampling steps, must be 20 for this model (default: 20)\n"
            "  --seed      RNG seed (default: 42)\n"
            "  --width     output width, multiple of 8 (default: 512)\n"
            "  --height    output height, multiple of 8 (default: 512)\n"
            "  --out       output PNG path (default: out.png)\n");
}

int main(int argc, char **argv) {
    std::string path, prompt, negative, out = "out.png";
    int steps = 20, seed = 42, width = 512, height = 512;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&](const char *name) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", name);
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--path") path = val("--path");
        else if (a == "--prompt" || a == "-p") prompt = val("--prompt");
        else if (a == "--negative" || a == "-n") negative = val("--negative");
        else if (a == "--steps") steps = atoi(val("--steps").c_str());
        else if (a == "--seed" || a == "-s") seed = atoi(val("--seed").c_str());
        else if (a == "--width" || a == "-W") width = atoi(val("--width").c_str());
        else if (a == "--height" || a == "-H") height = atoi(val("--height").c_str());
        else if (a == "--out" || a == "-o") out = val("--out");
        else { usage(); return 2; }
    }
    if (path.empty() || prompt.empty()) { usage(); return 2; }
    if (width % 8 || height % 8) { fprintf(stderr, "width/height must be multiples of 8\n"); return 2; }
    if (steps != 20) {
        fprintf(stderr, "note: timestep embedding table has 20 entries; clamping steps %d -> 20\n", steps);
        steps = 20;
    }

    std::string lib_dir = path + "/stable_diffusion/qnn_lib_8550";
    setenv("LD_LIBRARY_PATH",
           (lib_dir + ":/vendor/dsp/cdsp:/vendor/lib64:/vendor/dsp/dsp:/vendor/dsp/images").c_str(), 1);
    setenv("ADSP_LIBRARY_PATH",
           (lib_dir + ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/vendor/dsp/dsp;/vendor/dsp/images;/dsp").c_str(), 1);

    PromptSolver prompt_solver;
    DiffusionSolver diffusion_solver;
    DecoderModel decode_solver;

    if (prompt_solver.load(path) < 0) { fprintf(stderr, "prompt_solver load failed\n"); return 3; }
    if (diffusion_solver.load(path) < 0) { fprintf(stderr, "diffusion_solver load failed\n"); return 3; }
    if (decode_solver.load(path) < 0) { fprintf(stderr, "decode_solver load failed\n"); return 3; }

    diffusion_solver.set_latent_size(height / 8, width / 8);
    decode_solver.set_latent_size(height / 8, width / 8);

    cv::Mat cond, uncond;
    const std::string default_positive_prompt_en =
            "mini hamburgers shaped like the faces of cats, in the style of makoto shinkai, herge, party kei, sculpted, naoto hattori, exquisite detailing";
    if (prompt_solver.get_conditioning(prompt, default_positive_prompt_en, cond) < 0) {
        fprintf(stderr, "positive prompt inference failed\n");
        return 4;
    }
    if (prompt_solver.get_conditioning(negative, "", uncond) < 0) {
        fprintf(stderr, "negative prompt inference failed\n");
        return 4;
    }

    cv::Mat sample;
    if (diffusion_solver.sampler_txt2img(seed, steps, cond, uncond, sample) < 0) {
        fprintf(stderr, "diffusion inference failed\n");
        return 4;
    }

    cv::Mat image;
    if (decode_solver.decode(sample, image) < 0) {
        fprintf(stderr, "vae decode failed\n");
        return 4;
    }

    if (!stbi_write_png(out.c_str(), image.cols, image.rows, 3, image.data, image.cols * 3)) {
        fprintf(stderr, "failed to write %s\n", out.c_str());
        return 1;
    }
    fprintf(stderr, "saved %s (%dx%d)\n", out.c_str(), image.cols, image.rows);

    prompt_solver.unload();
    diffusion_solver.unload();
    decode_solver.unload();
    return 0;
}
