#pragma once
#include <cmath>
#include <cstdint>

namespace obrussa {

struct Vec3 {
  double x = 0, y = 0, z = 0;
  Vec3() = default;
  Vec3(double X, double Y, double Z) : x(X), y(Y), z(Z) {}
  Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(Vec3 o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
  Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }
  Vec3 operator-() const { return {-x, -y, -z}; }
  Vec3& operator+=(Vec3 o) { return *this = *this + o; }
  double dot(Vec3 o) const { return x * o.x + y * o.y + z * o.z; }
  Vec3 cross(Vec3 o) const {
    return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
  }
  double length2() const { return dot(*this); }
  double length() const { return std::sqrt(length2()); }
  Vec3 normalized() const {
    double L = length();
    return L > 0 ? *this / L : Vec3{};
  }
};

inline Vec3 operator*(double s, Vec3 v) { return v * s; }

inline double clampd(double v, double a, double b) {
  return v < a ? a : (v > b ? b : v);
}

// Orthonormal rotation (row-major) + translation mm. No scale in v1.
struct Xform {
  double r[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  Vec3 t{};
  Vec3 apply(Vec3 p) const {
    return {r[0] * p.x + r[1] * p.y + r[2] * p.z + t.x,
            r[3] * p.x + r[4] * p.y + r[5] * p.z + t.y,
            r[6] * p.x + r[7] * p.y + r[8] * p.z + t.z};
  }
  Vec3 apply_vec(Vec3 v) const {
    return {r[0] * v.x + r[1] * v.y + r[2] * v.z,
            r[3] * v.x + r[4] * v.y + r[5] * v.z,
            r[6] * v.x + r[7] * v.y + r[8] * v.z};
  }
  Vec3 inverse_apply(Vec3 p) const {
    Vec3 q = p - t;
    return {r[0] * q.x + r[3] * q.y + r[6] * q.z,
            r[1] * q.x + r[4] * q.y + r[7] * q.z,
            r[2] * q.x + r[5] * q.y + r[8] * q.z};
  }
};

// det(R)≈1, orthonormal columns. Scale / reflection / shear → false. Identity passes.
inline bool xform_rigid(const Xform& xf, double tol = 1e-6) {
  Vec3 c0{xf.r[0], xf.r[3], xf.r[6]};
  Vec3 c1{xf.r[1], xf.r[4], xf.r[7]};
  Vec3 c2{xf.r[2], xf.r[5], xf.r[8]};
  if (std::abs(c0.length() - 1) > tol || std::abs(c1.length() - 1) > tol ||
      std::abs(c2.length() - 1) > tol)
    return false;
  if (std::abs(c0.dot(c1)) > tol || std::abs(c0.dot(c2)) > tol || std::abs(c1.dot(c2)) > tol)
    return false;
  return std::abs(c0.dot(c1.cross(c2)) - 1.0) <= tol;
}

constexpr double kPi = 3.14159265358979323846;
constexpr double kEpsGeom = 1e-9;
constexpr int kSchemaVer = 1;

}  // namespace obrussa
