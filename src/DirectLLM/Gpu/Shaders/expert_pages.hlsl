// Paged weight loads for expert kernels: W0..W15 are slot pages, g_page picks
// one (uniform per thread group), g_wb is the byte offset of the selected
// matrix inside it. Include after declaring W0..W15, slot_stride and
// slots_per_page. Pages are 1 GiB buffers (ExpertPages.MaxPages = 16).
#define WPAGED 1

static uint g_page;
static uint g_wb;
static uint g_xb;

#define WB g_wb
#define XB g_xb

void select_slot(uint slot, uint offset)
{
    g_page = slot / slots_per_page;
    g_wb = (slot % slots_per_page) * slot_stride + offset;
}

#define WPAGE_LOAD(op) \
    [branch] switch (g_page) \
    { \
        case 0: return W0.op(a); \
        case 1: return W1.op(a); \
        case 2: return W2.op(a); \
        case 3: return W3.op(a); \
        case 4: return W4.op(a); \
        case 5: return W5.op(a); \
        case 6: return W6.op(a); \
        case 7: return W7.op(a); \
        case 8: return W8.op(a); \
        case 9: return W9.op(a); \
        case 10: return W10.op(a); \
        case 11: return W11.op(a); \
        case 12: return W12.op(a); \
        case 13: return W13.op(a); \
        case 14: return W14.op(a); \
        default: return W15.op(a); \
    }

uint wld(uint a) { WPAGE_LOAD(Load) }
uint2 wld2(uint a) { WPAGE_LOAD(Load2) }
uint3 wld3(uint a) { WPAGE_LOAD(Load3) }
uint4 wld4(uint a) { WPAGE_LOAD(Load4) }
