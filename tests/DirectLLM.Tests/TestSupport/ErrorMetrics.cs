namespace DirectLLM.TestSupport;

/// <summary>The error measures outputs are judged by, one name per norm so that tolerances stay comparable:
/// <see cref="MaxRel(ReadOnlySpan{float}, ReadOnlySpan{float})"/> is max |a - b| / max |b|,
/// <see cref="L2Rel"/> is ||a - b|| / ||b||, <see cref="MaxAbs(ReadOnlySpan{float}, ReadOnlySpan{float})"/> is
/// max |a - b|. The selectors' checks use <c>CheckData.RelError</c>, which is <see cref="L2Rel"/> against doubles.</summary>
internal static class ErrorMetrics
{
    /// <summary>max |a - b| / max |b| over <paramref name="a"/>'s length.</summary>
    public static double MaxRel(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double maxErr = 0, maxRef = 1e-30;
        for (int i = 0; i < a.Length; i++)
        {
            maxErr = Math.Max(maxErr, Math.Abs((double)a[i] - b[i]));
            maxRef = Math.Max(maxRef, Math.Abs((double)b[i]));
        }
        return maxErr / maxRef;
    }

    /// <summary>max |got - want| / max |want| over the first <paramref name="want"/>.Length values.</summary>
    public static double MaxRel(ReadOnlySpan<float> got, ReadOnlySpan<double> want)
    {
        double err = 0, scale = 1e-30;
        for (int i = 0; i < want.Length; i++)
        {
            err = Math.Max(err, Math.Abs(got[i] - want[i]));
            scale = Math.Max(scale, Math.Abs(want[i]));
        }
        return err / scale;
    }

    /// <summary>sqrt(sum (a - b)^2 / sum b^2) over <paramref name="a"/>'s length.</summary>
    public static double L2Rel(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double num = 0, den = 1e-30;
        for (int i = 0; i < a.Length; i++)
        {
            double d = (double)a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / den);
    }

    /// <summary>max |a[i] - b[i]| of two spans of the same length.</summary>
    public static double MaxAbs(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        double m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            m = Math.Max(m, Math.Abs(a[i] - b[i]));
        }
        return m;
    }

    /// <summary>max |a[i] - b[i]| over the shorter sequence.</summary>
    public static double MaxAbs(IEnumerable<double> a, IEnumerable<double> b) => a.Zip(b).Max(p => Math.Abs(p.First - p.Second));
}
