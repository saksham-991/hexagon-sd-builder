// SD1.5 image generation on the Hexagon NPU via QNN context binaries.
// CLIP conditioning is produced externally (ONNX text encoder) and passed in
// as raw float32 files; UNet denoising and VAE decode run on HTP0.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "diffusion_solver.h"
#include "models/DecoderModel.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

int timer_count = 0;
double timer_sum_elapsed = 0;

static bool read_floats(const std::string &path, float *dst, size_t count) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    size_t got = fread(dst, sizeof(float), count, f);
    fclose(f);
    return got == count;
}

static void usage() {
    fprintf(stderr,
            "usage: sdq --path <runtime-dir> --out <file.png> [options]\n"
            "  --path     runtime root containing stable_diffusion/ trees\n"
            "  --cond     CLIP cond tensor file (f32 77*768), default zeros\n"
            "  --uncond   CLIP uncond tensor file (f32 77*768), default zeros\n"
            "  --steps    sampling steps (default 20)\n"
            "  --seed     RNG seed (default 42)\n"
            "  --width    output width (default 512)\n"
            "  --height   output height (default 512)\n"
            "  --out      output PNG path (required)\n");
}

int main(int argc, char **argv) {
    std::string path, cond_path, uncond_path, out;
    int steps = 20, seed = 42, width = 512, height = 512;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&](const char *name) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", name); exit(2); }
            return argv[++i];
        };
        if (a == "--path") path = val("--path");
        else if (a == "--cond") cond_path = val("--cond");
        else if (a == "--uncond") uncond_path = val("--uncond");
        else if (a == "--steps") steps = atoi(val("--steps").c_str());
        else if (a == "--seed") seed = atoi(val("--seed").c_str());
        else if (a == "--width") width = atoi(val("--width").c_str());
        else if (a == "--height") height = atoi(val("--height").c_str());
        else if (a == "--out") out = val("--out");
        else { usage(); return 2; }
    }
    if (path.empty() || out.empty()) { usage(); return 2; }
    if (steps > 20) { fprintf(stderr, "clamping steps %d -> 20 (timestep table)\n", steps); steps = 20; }

    char buf[32];
    snprintf(buf, sizeof(buf), "%d", height / 8);
    setenv("SD_LATENT_H", buf, 1);
    snprintf(buf, sizeof(buf), "%d", width / 8);
    setenv("SD_LATENT_W", buf, 1);

    DiffusionSolver diffusion_solver;
    DecoderModel decode_solver;

    diffusion_solver.set_latent_size(height / 8, width / 8);
    decode_solver.set_latent_size(height / 8, width / 8);

    if (diffusion_solver.load(path) < 0) { fprintf(stderr, "unet load failed\n"); return 3; }
    if (decode_solver.load(path) < 0) { fprintf(stderr, "vae load failed\n"); return 3; }

    cv::Mat cond(77, 768, CV_32FC1);
    cv::Mat uncond(77, 768, CV_32FC1);
    memset(cond.data, 0, 77 * 768 * sizeof(float));
    memset(uncond.data, 0, 77 * 768 * sizeof(float));
    if (!cond_path.empty() && !read_floats(cond_path, (float *) cond.data, 77 * 768)) {
        fprintf(stderr, "failed to read %s\n", cond_path.c_str());
        return 2;
    }
    if (!uncond_path.empty() && !read_floats(uncond_path, (float *) uncond.data, 77 * 768)) {
        fprintf(stderr, "failed to read %s\n", uncond_path.c_str());
        return 2;
    }

    cv::Mat sample;
    if (diffusion_solver.sampler_txt2img(seed, steps, cond, uncond, sample) < 0) {
        fprintf(stderr, "diffusion failed\n");
        return 4;
    }

    cv::Mat image;
    if (decode_solver.decode(sample, image) < 0) { fprintf(stderr, "vae decode failed\n"); return 4; }

    if (!stbi_write_png(out.c_str(), image.cols, image.rows, 3, image.data, image.cols * 3)) {
        fprintf(stderr, "failed to write %s\n", out.c_str());
        return 1;
    }
    fprintf(stderr, "saved %s (%dx%d)\n", out.c_str(), image.cols, image.rows);
    return 0;
}
