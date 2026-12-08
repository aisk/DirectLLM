// Paged weight loads for expert kernels: W0..W3 are slot pages, g_page picks
// one (uniform per thread group), g_wb is the byte offset of the selected
// matrix inside it. Include after declaring W0..W3, slot_stride and
// slots_per_page.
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

uint wld(uint a)
{
    [branch] switch (g_page)
    {
        case 0: return W0.Load(a);
        case 1: return W1.Load(a);
        case 2: return W2.Load(a);
        default: return W3.Load(a);
    }
}

uint2 wld2(uint a)
{
    [branch] switch (g_page)
    {
        case 0: return W0.Load2(a);
        case 1: return W1.Load2(a);
        case 2: return W2.Load2(a);
        default: return W3.Load2(a);
    }
}

uint3 wld3(uint a)
{
    [branch] switch (g_page)
    {
        case 0: return W0.Load3(a);
        case 1: return W1.Load3(a);
        case 2: return W2.Load3(a);
        default: return W3.Load3(a);
    }
}

uint4 wld4(uint a)
{
    [branch] switch (g_page)
    {
        case 0: return W0.Load4(a);
        case 1: return W1.Load4(a);
        case 2: return W2.Load4(a);
        default: return W3.Load4(a);
    }
}
