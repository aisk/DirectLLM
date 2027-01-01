// The orthonormal Walsh-Hadamard transform of a head in groupshared memory, over blocks of ROT values (1: none), by a
// group of 64 threads: the operations of KvRows.Fwht in the same order. It is its own inverse.
// Define HD (64, 128 or 256) and ROT (1, or a power of two from 2 to HD).
#if HD != 64 && HD != 128 && HD != 256
#error HD must be 64, 128 or 256
#endif
#if ROT < 1 || ROT > HD || (ROT & (ROT - 1)) != 0
#error ROT must be a power of two up to HD
#endif

groupshared float x[HD];

// The caller's writes to x need no barrier before; its reads do after. norm: 1 / sqrt(ROT).
void hadamard(uint gi, float norm)
{
#if ROT > 1
    [unroll]
    for (uint len = 1; len < ROT; len *= 2)
    {
        GroupMemoryBarrierWithGroupSync();
        for (uint b = gi; b < HD / 2; b += 64)
        {
            uint a = (b / len) * 2u * len + b % len;
            float u = x[a], v = x[a + len];
            x[a] = u + v;
            x[a + len] = u - v;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint j = gi; j < HD; j += 64)
    {
        x[j] *= norm;
    }
#endif
}
