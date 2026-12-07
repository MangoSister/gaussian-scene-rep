#pragma once
#include "ks/maths.h"

struct SGGX
{
    SGGX() = default;
    SGGX(const ks::vec3 &w, float sigma, bool surface);
    explicit SGGX(const ks::mat3 &S)
    {
        // Assume S is valid.
        S_xx = S(0, 0);
        S_yy = S(1, 1);
        S_zz = S(2, 2);
        S_xy = S(1, 0);
        S_xz = S(2, 0);
        S_yz = S(2, 1);
    }
    float eval_D(const ks::vec3 &wm) const;
    float eval_Dvis(const ks::vec3 &wi, const ks::vec3 &wm) const;
    ks::vec3 sample_Dvis(const ks::vec3 &wi, const ks::vec2 &rnd) const;
    float sigma(const ks::vec3 &wi) const;

    ks::mat3 to_matrix() const
    {
        ks::mat3 S;
        // clang-format off
        S <<
            S_xx, S_xy, S_xz,
            S_xy, S_yy, S_yz,
            S_xz, S_yz, S_zz;
        // clang-format on
        return S;
    }

    // Convenience functions to make lerping easier.
    SGGX &operator+=(const SGGX &other)
    {
        S_xx += other.S_xx;
        S_yy += other.S_yy;
        S_zz += other.S_zz;
        S_xy += other.S_xy;
        S_xz += other.S_xz;
        S_yz += other.S_yz;
        return *this;
    }
    friend SGGX operator+(SGGX D1, const SGGX &D2)
    {
        D1 += D2;
        return D1;
    }
    SGGX &operator*=(float scale)
    {
        S_xx *= scale;
        S_yy *= scale;
        S_zz *= scale;
        S_xy *= scale;
        S_xz *= scale;
        S_yz *= scale;
        return *this;
    }

    friend SGGX operator*(SGGX D, float scale)
    {
        D *= scale;
        return D;
    }
    friend SGGX operator*(float scale, const SGGX &D) { return D * scale; }

    // Lower triangle of the full matrix S.
    float S_xx = 1.0f;
    float S_xy = 0.0f, S_yy = 1.0f;
    float S_xz = 0.0f, S_yz = 0.0f, S_zz = 1.0f;
};
