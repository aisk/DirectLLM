// Several activation rows (columns) in one plain matvec dispatch, for the few
// rows of a speculative verify step: with MC = 1 the thread groups are
// interleaved over the columns (aux = column count), group g computing rows
// of column g % aux, so neighbouring groups read the same weights while they
// are in the caches. Each column runs exactly the single-row arithmetic, so a
// row of a batch gets the bits of a one-token matvec. Included by the plain
// matvec files before their row code.
#ifndef MC
#define MC 0
#endif
#if MC
static uint g_xb;
static uint g_yb;
#define XB g_xb
#define YB g_yb
#endif
#ifndef XB
#define XB 0u
#endif
