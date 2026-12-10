// The matvec row code of the low-bit and legacy weight types by WTYPE (ggml type id), for matvec_wtype.hlsl and
// matvec_expert.hlsl.
// The helpers first: ShaderCompiler inlines each include once, at its first textual occurrence, so one inside a
// WTYPE branch below would be missing from the other branches.
#include "wload.hlsl"
#include "wload_b.hlsl"
#include "wload_u.hlsl"
#include "quant_lowbit.hlsl"
#if WTYPE == 16 || WTYPE == 17 || WTYPE == 18 || WTYPE == 21 || WTYPE == 22
#include "iq_tables.hlsl"
#endif

#if WTYPE == 3
#include "mv_q4_1.hlsl"
#elif WTYPE == 6 || WTYPE == 7
// One include for both (each file is inlined once).
#if WTYPE == 7
#define Q5_1 1
#endif
#include "mv_q5_0.hlsl"
#elif WTYPE == 10
#include "mv_q2_k.hlsl"
#elif WTYPE == 11
#include "mv_q3_k.hlsl"
#elif WTYPE == 16
#include "mv_iq2_xxs.hlsl"
#elif WTYPE == 17
#include "mv_iq2_xs.hlsl"
#elif WTYPE == 18
#include "mv_iq3_xxs.hlsl"
#elif WTYPE == 20 || WTYPE == 39
#if WTYPE == 39
#define MXFP4 1
#endif
#include "mv_iq4_nl.hlsl"
#elif WTYPE == 21
#include "mv_iq3_s.hlsl"
#elif WTYPE == 22
#include "mv_iq2_s.hlsl"
#elif WTYPE == 23
#include "mv_iq4_xs.hlsl"
#else
#error unsupported WTYPE
#endif
