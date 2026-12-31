shared uint partial_max[64];
shared uint partial_flags[64];
shared uint partial_count[64];
shared float partial_mean[64];
shared float partial_m2[64];
void main() {
    uint row = gl_WorkGroupID.x, lane = gl_LocalInvocationID.x;
    uint rows = params.values[0], cols = params.values[1];
    bool rms = params.values[2] != 0u;
    float root_epsilon = sqrt(uintBitsToFloat(params.values[3]));
    if (row >= rows || cols == 0u) return;
    uint base = row * cols;
    uint magnitude_bits = floatBitsToUint(root_epsilon), flags = 0u;
    for (uint col = lane; col < cols; col += 64u) {
        uint bits = x.values[base+col];
        flags |= class_flag(bits);
        if (finite_bits(bits)) magnitude_bits = max(magnitude_bits,bits & 0x7fffffffu);
    }
    partial_max[lane] = magnitude_bits;
    partial_flags[lane] = flags;
    barrier();
    for (uint step=32u;step>0u;step>>=1u) {
        if (lane < step) {
            partial_max[lane] = max(partial_max[lane],partial_max[lane+step]);
            partial_flags[lane] |= partial_flags[lane+step];
        }
        barrier();
    }
    // An input row with any NaN or infinity has undefined normalization.
    if (partial_flags[0] != 0u) {
        for (uint col = lane; col < cols; col += 64u)
            z.values[base+col] = QUIET_NAN_BITS;
        return;
    }

    float magnitude = uintBitsToFloat(partial_max[0]);
    float anchor = uintBitsToFloat(x.values[base]);
    uint count = 0u;
    precise float mean = 0.0;
    precise float m2 = 0.0;
    precise float correction = 0.0;
    for (uint col = lane; col < cols; col += 64u) {
        float value = uintBitsToFloat(x.values[base+col]);
        ++count;
        if (rms) {
            precise float normalized = value / magnitude;
            precise float adjusted = normalized * normalized - correction;
            precise float next_sum = m2 + adjusted;
            correction = (next_sum - m2) - adjusted;
            m2 = next_sum;
        } else {
            // Welford accumulation in scaled differences about the first
            // element: better behavior for nearly constant large inputs.
            precise float centered = safe_center(value,anchor,magnitude);
            precise float delta = centered - mean;
            mean += delta / float(count);
            m2 += delta * (centered - mean);
        }
    }
    partial_count[lane] = count;
    partial_mean[lane] = mean;
    partial_m2[lane] = m2;
    barrier();
    // Merge Welford partials by Chan's rule, or add scaled squared values
    // for RMS norm. Each barrier is reached by the entire workgroup.
    for (uint step=32u;step>0u;step>>=1u) {
        if (lane < step) {
            uint a = partial_count[lane], b = partial_count[lane+step];
            if (rms) {
                partial_m2[lane] += partial_m2[lane+step];
            } else if (b != 0u) {
                if (a == 0u) {
                    partial_mean[lane] = partial_mean[lane+step];
                    partial_m2[lane] = partial_m2[lane+step];
                } else {
                    float delta = partial_mean[lane+step] - partial_mean[lane];
                    float n = float(a+b);
                    partial_mean[lane] += delta * (float(b)/n);
                    partial_m2[lane] += partial_m2[lane+step] + delta*delta*float(a)*(float(b)/n);
                }
            }
            partial_count[lane] = a+b;
        }
        barrier();
    }
    float mean_square = max(partial_m2[0]/float(cols),0.0);
    float variance_root = sqrt(mean_square);
    float scaled_eps = root_epsilon/magnitude;
    // Hypot-style combination avoids squaring tiny epsilon into underflow.
    float large = max(variance_root,scaled_eps);
    float small = min(variance_root,scaled_eps);
    float denominator = 0.0;
    if (large != 0.0) {
        float ratio = small/large;
        denominator = large*sqrt(1.0+ratio*ratio);
    }
    for (uint col=lane;col<cols;col+=64u) {
        float value = uintBitsToFloat(x.values[base+col]);
        precise float centered = rms ? value/magnitude : safe_center(value,anchor,magnitude)-partial_mean[0];
        store_normalized(base,col,centered,denominator);
    }
}
