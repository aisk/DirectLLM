// Golden data for QuantGoldenTests: random blocks of every weight type DirectLLM reads, dequantized by ggml's own
// to_float, and ggml-cpu's vec_dot of each against a fixed activation row (quantized by ggml's from_float).
// Writes quant_golden.bin next to this file:
//   per type: int32 ggml type, int32 n, int32 block bytes total, the blocks, n floats (dequantized),
//             float vec_dot result.
// The activation row is x[i] = (int)(next() >> 40) - 2^23) / 2^23 from the same splitmix64 stream, seeded per type
// after the blocks, so the test regenerates it exactly.
// Build (x64 Native Tools prompt, llama.cpp built with -DBUILD_SHARED_LIBS=ON in <llama.cpp>\build):
//   cl /O2 /I<llama.cpp>\ggml\include gen_quant_golden.c <build>\ggml\src\ggml-base.lib <build>\ggml\src\ggml-cpu.lib
//   (with ggml-base.dll and ggml-cpu.dll on the PATH) gen_quant_golden.exe quant_golden.bin
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-cpu.h"

static uint64_t g_state;

static uint64_t next(void)
{
    uint64_t z = (g_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// A random fp16 in [-scale, scale): finite, normal or zero.
static void put_half(uint8_t * p, float scale)
{
    float f = ((float)((int64_t)(next() >> 40) - (1 << 23)) / (float)(1 << 23)) * scale;
    ggml_fp16_t h = ggml_fp32_to_fp16(f);
    memcpy(p, &h, 2);
}

struct spec { enum ggml_type type; int n; int half_at[2]; int nhalf; };

int main(int argc, char ** argv)
{
    static const struct spec specs[] = {
        { GGML_TYPE_Q4_0, 1024, { 0 }, 1 },
        { GGML_TYPE_Q4_1, 1024, { 0, 2 }, 2 },
        { GGML_TYPE_Q5_0, 1024, { 0 }, 1 },
        { GGML_TYPE_Q5_1, 1024, { 0, 2 }, 2 },
        { GGML_TYPE_Q8_0, 1024, { 0 }, 1 },
        { GGML_TYPE_Q2_K, 1024, { 80, 82 }, 2 },
        { GGML_TYPE_Q3_K, 1024, { 108 }, 1 },
        { GGML_TYPE_Q4_K, 1024, { 0, 2 }, 2 },
        { GGML_TYPE_Q5_K, 1024, { 0, 2 }, 2 },
        { GGML_TYPE_Q6_K, 1024, { 208 }, 1 },
        { GGML_TYPE_IQ2_XXS, 1024, { 0 }, 1 },
        { GGML_TYPE_IQ2_XS, 1024, { 0 }, 1 },
        { GGML_TYPE_IQ2_S, 1024, { 0 }, 1 },
        { GGML_TYPE_IQ3_XXS, 1024, { 0 }, 1 },
        { GGML_TYPE_IQ3_S, 1024, { 0 }, 1 },
        { GGML_TYPE_IQ4_NL, 1024, { 0 }, 1 },
        { GGML_TYPE_IQ4_XS, 1024, { 0 }, 1 },
        { GGML_TYPE_MXFP4, 1024, { 0 }, 0 },
    };
    FILE * f = fopen(argc > 1 ? argv[1] : "quant_golden.bin", "wb");
    if (!f) { return 1; }
    ggml_cpu_init();
    for (size_t s = 0; s < sizeof(specs) / sizeof(specs[0]); s++) {
        const struct spec * sp = &specs[s];
        const struct ggml_type_traits * tt = ggml_get_type_traits(sp->type);
        const struct ggml_type_traits_cpu * ct = ggml_get_type_traits_cpu(sp->type);
        int nb = sp->n / (int)tt->blck_size;
        int bytes = nb * (int)tt->type_size;
        uint8_t * w = malloc(bytes);
        float * y = malloc(sizeof(float) * sp->n);
        float * x = malloc(sizeof(float) * sp->n);
        g_state = 1000 + (uint64_t)sp->type;
        for (int i = 0; i < bytes; i++) { w[i] = (uint8_t)(next() >> 56); }
        for (int b = 0; b < nb; b++) {
            uint8_t * blk = w + (size_t)b * tt->type_size;
            for (int h = 0; h < sp->nhalf; h++) { put_half(blk + sp->half_at[h], 0.05f); }
            if (sp->type == GGML_TYPE_MXFP4) { blk[0] = (uint8_t)(110 + (next() >> 59)); } // 2^-18 .. 2^13
        }
        tt->to_float(w, y, sp->n);
        for (int i = 0; i < sp->n; i++) { x[i] = (float)((int64_t)(next() >> 40) - (1 << 23)) / (float)(1 << 23); }
        const struct ggml_type_traits * vt = ggml_get_type_traits(ct->vec_dot_type);
        size_t abytes = (size_t)(sp->n / vt->blck_size) * vt->type_size;
        void * a = malloc(abytes);
        ggml_get_type_traits_cpu(ct->vec_dot_type)->from_float(x, a, sp->n);
        float dot = 0;
        ct->vec_dot(sp->n, &dot, 0, w, 0, a, 0, 1);
        int32_t hdr[3] = { (int32_t)sp->type, sp->n, bytes };
        fwrite(hdr, 4, 3, f);
        fwrite(w, 1, bytes, f);
        fwrite(y, 4, sp->n, f);
        fwrite(&dot, 4, 1, f);
        printf("%-8s %6d bytes, dot %g\n", ggml_type_name(sp->type), bytes, dot);
        free(w); free(y); free(x); free(a);
    }
    fclose(f);
    return 0;
}
