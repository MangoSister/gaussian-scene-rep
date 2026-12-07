implementing ks;

public struct AliasTableBin
{
    public float q, p;
    public int alias;
};

public struct AliasTableSample
{
    public int index;
    public float pmf;
    public float u_remap;
}

public struct AliasTable
{
    public __init(StructuredBuffer<AliasTableBin, ScalarDataLayout> b) { bins = b; }

    public AliasTableSample sample(float u)
    {
        // Compute alias table _offset_ and remapped random sample _up_
        uint N, stride;
        bins.GetDimensions(N, stride);
        unused(stride);

        int offset = min((int)floor(u * N), N - 1);
        float up = min(u * N - offset, fp32_before_one);

        AliasTableSample sample;
        if (up < bins[offset].q) {
            // Return sample for alias table at _offset_
            // ASSERT(bins[offset].p > 0);
            sample.pmf = bins[offset].p;
            sample.u_remap = min(up / bins[offset].q, fp32_before_one);
            sample.index = offset;
            return sample;

        } else {
            // Return sample for alias table at _alias[offset]_
            int alias = bins[offset].alias;
            // ASSERT(alias >= 0);
            // ASSERT(bins[alias].p > 0);
            sample.pmf = bins[alias].p;
            sample.u_remap = min((up - bins[offset].q) / (1 - bins[offset].q), fp32_before_one);
            sample.index = alias;
            return sample;
        }
    }

    public float pmf(int index) { return bins[index].p; }

    StructuredBuffer<AliasTableBin, ScalarDataLayout> bins;
};

public AliasTableSample sample_alias_table(float u, AliasTableBin *bins, uint32_t N)
{
    // Compute alias table _offset_ and remapped random sample _up_

    int offset = min((int)floor(u * N), N - 1);
    float up = min(u * N - offset, fp32_before_one);

    AliasTableSample sample;
    if (up < bins[offset].q) {
        // Return sample for alias table at _offset_
        // ASSERT(bins[offset].p > 0);
        sample.pmf = bins[offset].p;
        sample.u_remap = min(up / bins[offset].q, fp32_before_one);
        sample.index = offset;
        return sample;

    } else {
        // Return sample for alias table at _alias[offset]_
        int alias = bins[offset].alias;
        // ASSERT(alias >= 0);
        // ASSERT(bins[alias].p > 0);
        sample.pmf = bins[alias].p;
        sample.u_remap = min((up - bins[offset].q) / (1 - bins[offset].q), fp32_before_one);
        sample.index = alias;
        return sample;
    }
}

public float pmf_alias_table(int index, AliasTableBin *bins) { return bins[index].p; }
