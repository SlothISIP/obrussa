#include "viewport.h"
#include "obrussa/snap.h"
#include "entity_label.h"
#include <QFont>
#include <QFontMetricsF>
#include <QMouseEvent>
#include <QOpenGLPaintDevice>
#include <QOpenGLShaderProgram>
#include <QPainter>
#include <QPen>
#include <QSurfaceFormat>
#include <QTimer>
#include <QWheelEvent>
#include <qopengl.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

// tan(half vertical FOV). loadCamera, cameraRay and fitBox must agree or picks and framing drift.
const float kFovTan = 0.6f;
const float kMaxDist = 1e6f;

bool ray_hit_aabb(QVector3D o, QVector3D d, obrussa::Aabb b, float* t) {
  auto slab = [&](float orig, float dir, float mn, float mx, float* tmin, float* tmax) {
    if (std::abs(dir) < 1e-12f) return orig >= mn && orig <= mx;
    float inv = 1.f / dir;
    float t0 = (mn - orig) * inv, t1 = (mx - orig) * inv;
    if (t0 > t1) std::swap(t0, t1);
    *tmin = std::max(*tmin, t0);
    *tmax = std::min(*tmax, t1);
    return *tmax >= *tmin;
  };
  float tmin = 0.f, tmax = 1e9f;
  if (!slab(o.x(), d.x(), float(b.mn.x), float(b.mx.x), &tmin, &tmax)) return false;
  if (!slab(o.y(), d.y(), float(b.mn.y), float(b.mx.y), &tmin, &tmax)) return false;
  if (!slab(o.z(), d.z(), float(b.mn.z), float(b.mx.z), &tmin, &tmax)) return false;
  *t = tmin;
  return tmax >= 0;
}

bool ray_hit_tri(QVector3D o, QVector3D d, QVector3D v0, QVector3D v1, QVector3D v2, float* t) {
  QVector3D e1 = v1 - v0, e2 = v2 - v0;
  QVector3D p = QVector3D::crossProduct(d, e2);
  float det = QVector3D::dotProduct(e1, p);
  if (std::abs(det) < 1e-12f) return false;
  float inv = 1.f / det;
  QVector3D s = o - v0;
  float u = QVector3D::dotProduct(s, p) * inv;
  if (u < 0 || u > 1) return false;
  QVector3D q = QVector3D::crossProduct(s, e1);
  float v = QVector3D::dotProduct(d, q) * inv;
  if (v < 0 || u + v > 1) return false;
  float tt = QVector3D::dotProduct(e2, q) * inv;
  if (tt < 0) return false;
  *t = tt;
  return true;
}

bool box_ok(const obrussa::Aabb& b) { return b.mn.x <= b.mx.x; }

obrussa::Aabb mesh_aabb(const obrussa::TessMesh& m) {
  obrussa::Aabb b;
  for (size_t i = 0; i + 2 < m.xyz.size(); i += 3)
    b.expand({m.xyz[i], m.xyz[i + 1], m.xyz[i + 2]});
  return b;
}

constexpr uint64_t kFnvBasis = 1469598103934665603ull;
uint64_t fnv_mix(uint64_t sig, uint64_t v) { return (sig ^ v) * 1099511628211ull; }
uint64_t fnv_f(uint64_t sig, float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return fnv_mix(sig, u);
}

// Sizes alone missed MoveInstance and hide swaps. Sampled vertices catch moves (and an undo that
// returns journal_seq to an old value) without hashing every coordinate on each pull.
uint64_t mesh_sig(const obrussa::TessMesh& m) {
  uint64_t sig = fnv_mix(fnv_mix(kFnvBasis, m.xyz.size()), m.idx.size());
  if (m.xyz.size() >= 3) {
    const size_t mid = (m.xyz.size() / 6) * 3;
    for (size_t o : {size_t(0), mid, m.xyz.size() - 3})
      for (size_t k = 0; k < 3; ++k) sig = fnv_f(sig, m.xyz[o + k]);
  }
  for (float c : m.color) sig = fnv_f(sig, c);
  return sig;
}

// Crease and open-border edges for the outline pass. STEP faces own their nodes, so edges pair by
// welded position rather than index; smooth-surface facets (OCCT meshes curves at 20°, kTessAngleRad)
// and quad diagonals stay unlined.
std::vector<float> feature_edges(const obrussa::TessMesh& m) {
  std::vector<float> out;
  const size_t nv = m.xyz.size() / 3;
  const size_t nt = m.idx.size() / 3;
  if (nt == 0 || nt > 1000000) return out;  // the 5M fps grid is one flat sheet
  struct Q {
    int32_t x, y, z;
    bool operator==(const Q& o) const { return x == o.x && y == o.y && z == o.z; }
  };
  struct QHash {
    size_t operator()(const Q& q) const {
      return (size_t(uint32_t(q.x)) * 73856093u) ^ (size_t(uint32_t(q.y)) * 19349663u) ^
             (size_t(uint32_t(q.z)) * 83492791u);
    }
  };
  const float* p = m.xyz.data();
  const float inv_cell = 1.f / 0.05f;  // mm
  std::unordered_map<Q, uint32_t, QHash> weld;
  weld.reserve(nv);
  std::vector<uint32_t> wid(nv);
  for (size_t v = 0; v < nv; ++v) {
    const Q q{static_cast<int32_t>(std::lround(p[v * 3] * inv_cell)),
              static_cast<int32_t>(std::lround(p[v * 3 + 1] * inv_cell)),
              static_cast<int32_t>(std::lround(p[v * 3 + 2] * inv_cell))};
    wid[v] = weld.try_emplace(q, static_cast<uint32_t>(weld.size())).first->second;
  }
  struct E {
    QVector3D n;
    uint32_t a = 0, b = 0;
    int cnt = 0;
    bool feat = false;
  };
  const float kCreaseCos = 0.866f;  // 30°
  std::unordered_map<uint64_t, E> edges;
  edges.reserve(nt * 2);
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i[3] = {m.idx[t * 3], m.idx[t * 3 + 1], m.idx[t * 3 + 2]};
    if (i[0] >= nv || i[1] >= nv || i[2] >= nv) continue;
    const uint32_t w[3] = {wid[i[0]], wid[i[1]], wid[i[2]]};
    if (w[0] == w[1] || w[1] == w[2] || w[0] == w[2]) continue;
    auto at = [p](uint32_t k) { return QVector3D(p[k * 3], p[k * 3 + 1], p[k * 3 + 2]); };
    QVector3D n = QVector3D::crossProduct(at(i[1]) - at(i[0]), at(i[2]) - at(i[0]));
    const float len = n.length();
    if (len < 1e-12f) continue;
    n /= len;
    for (int k = 0; k < 3; ++k) {
      const uint32_t u = w[k], v = w[(k + 1) % 3];
      const uint64_t key = u < v ? (uint64_t(u) << 32 | v) : (uint64_t(v) << 32 | u);
      auto ins = edges.try_emplace(key);
      E& e = ins.first->second;
      if (ins.second) {
        e.n = n;
        e.a = i[k];
        e.b = i[(k + 1) % 3];
        e.cnt = 1;
        continue;
      }
      if (++e.cnt > 2 || QVector3D::dotProduct(e.n, n) < kCreaseCos) e.feat = true;
    }
  }
  for (auto& kv : edges) {
    const E& e = kv.second;
    if (e.cnt != 1 && !e.feat) continue;
    out.insert(out.end(), {p[e.a * 3], p[e.a * 3 + 1], p[e.a * 3 + 2], p[e.b * 3], p[e.b * 3 + 1],
                           p[e.b * 3 + 2]});
  }
  return out;
}

// Documents are Z-up (tess_cyl +Z, hitWorld floor, section along z). Unit vector target → eye.
const QVector3D kUp(0, 0, 1);
QVector3D eye_dir(float yaw, float pitch) {
  return {std::cos(pitch) * std::sin(yaw), std::cos(pitch) * std::cos(yaw), std::sin(pitch)};
}

// Screen basis for yaw/pitch, identical to cameraRay's.
void camera_basis(float yaw, float pitch, QVector3D* back, QVector3D* right, QVector3D* up) {
  *back = eye_dir(yaw, pitch);
  QVector3D r = QVector3D::crossProduct(-*back, kUp);
  if (r.length() < 1e-6f) r = QVector3D::crossProduct(-*back, QVector3D(1, 0, 0));
  *right = r.normalized();
  *up = QVector3D::crossProduct(*right, -*back);
}

// STEP tess (tess_shape) has no normals. Faces own their nodes, so summed triangle normals stay
// flat on planes and smooth on cylinders. Output length always equals m.xyz.size().
void append_normals(const obrussa::TessMesh& m, std::vector<float>* out) {
  if (m.nrm.size() == m.xyz.size()) {
    out->insert(out->end(), m.nrm.begin(), m.nrm.end());
    return;
  }
  const size_t base = out->size();
  const size_t nv = m.xyz.size() / 3;
  out->resize(base + m.xyz.size(), 0.f);
  float* n = out->data() + base;
  const float* p = m.xyz.data();
  for (size_t i = 0; i + 2 < m.idx.size(); i += 3) {
    const uint32_t a = m.idx[i], b = m.idx[i + 1], c = m.idx[i + 2];
    if (a >= nv || b >= nv || c >= nv) continue;
    const QVector3D pa(p[a * 3], p[a * 3 + 1], p[a * 3 + 2]);
    const QVector3D e = QVector3D::crossProduct(
        QVector3D(p[b * 3], p[b * 3 + 1], p[b * 3 + 2]) - pa,
        QVector3D(p[c * 3], p[c * 3 + 1], p[c * 3 + 2]) - pa);
    for (uint32_t v : {a, b, c}) {
      n[v * 3] += e.x();
      n[v * 3 + 1] += e.y();
      n[v * 3 + 2] += e.z();
    }
  }
  for (size_t v = 0; v < nv; ++v) {
    const float len = std::sqrt(n[v * 3] * n[v * 3] + n[v * 3 + 1] * n[v * 3 + 1] +
                                n[v * 3 + 2] * n[v * 3 + 2]);
    if (len < 1e-12f) {
      n[v * 3] = 0;
      n[v * 3 + 1] = 0;
      n[v * 3 + 2] = 1;
      continue;
    }
    n[v * 3] /= len;
    n[v * 3 + 1] /= len;
    n[v * 3 + 2] /= len;
  }
}

// Grid on the floor plane, sized to the scene: major lines at a power of ten of its extent.
struct GridSpec {
  float x0 = -2000, x1 = 2000, y0 = -2000, y1 = 2000;
  float minor = 100, major = 1000, z = 0;
};
GridSpec grid_spec(const obrussa::Aabb& sb, double floor_z) {
  GridSpec g;
  g.z = static_cast<float>(floor_z);
  if (!box_ok(sb)) return g;
  const float ext = std::max({float(sb.mx.x - sb.mn.x), float(sb.mx.y - sb.mn.y), 100.f});
  g.major = std::pow(10.f, std::floor(std::log10(ext)));
  g.minor = g.major / 10;
  const float cx = float(sb.mn.x + sb.mx.x) * 0.5f, cy = float(sb.mn.y + sb.mx.y) * 0.5f;
  const float half = ext * 0.65f;
  g.x0 = std::floor((cx - half) / g.major) * g.major;
  g.x1 = std::ceil((cx + half) / g.major) * g.major;
  g.y0 = std::floor((cy - half) / g.major) * g.major;
  g.y1 = std::ceil((cy + half) / g.major) * g.major;
  return g;
}

// GLSL 1.20 on the compatibility pipeline: client arrays, glColor and glClipPlane keep working.
const char* kVertSrc = R"(#version 120
varying vec3 v_n;
varying vec3 v_p;
void main() {
  vec4 pe = gl_ModelViewMatrix * gl_Vertex;
  v_p = pe.xyz;
  v_n = gl_NormalMatrix * gl_Normal;
  gl_FrontColor = gl_Color;
  gl_ClipVertex = pe;
  gl_Position = gl_ProjectionMatrix * pe;
}
)";

// Sky/ground hemisphere by world up, a key and a fill light fixed to the eye, Blinn specular
// scaled by u_shiny (trays and runs glossy, structure matte), and a faint rim for silhouettes.
const char* kFragSrc = R"(#version 120
varying vec3 v_n;
varying vec3 v_p;
uniform vec3 u_up;
uniform float u_shiny;
void main() {
  vec3 n = normalize(v_n);
  vec3 v = normalize(-v_p);
  if (dot(n, v) < 0.0) n = -n;
  const vec3 key = vec3(0.3714, 0.5571, 0.7428);
  const vec3 fill = vec3(-0.7276, -0.2425, 0.6417);
  float hemi = dot(n, normalize(u_up)) * 0.5 + 0.5;
  vec3 amb = mix(vec3(0.17, 0.16, 0.15), vec3(0.36, 0.38, 0.42), hemi);
  float dk = max(dot(n, key), 0.0);
  float df = max(dot(n, fill), 0.0);
  vec3 h = normalize(key + v);
  float sp = pow(max(dot(n, h), 0.0), mix(18.0, 70.0, u_shiny)) * mix(0.06, 0.45, u_shiny);
  float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.10;
  vec3 c = gl_Color.rgb * (amb + 0.58 * dk + 0.20 * df) + vec3(sp + rim);
  gl_FragColor = vec4(c, gl_Color.a);
}
)";

// Bodies stay muted so the saturated system colors on runs (system_rgb) still read as runs.
const float kBodyPalette[][3] = {
    {0.47f, 0.58f, 0.70f},  // steel blue
    {0.74f, 0.68f, 0.52f},  // sand
    {0.54f, 0.57f, 0.62f},  // slate
    {0.60f, 0.63f, 0.44f},  // olive
    {0.64f, 0.54f, 0.68f},  // mauve
    {0.70f, 0.58f, 0.48f},  // clay
};
const float kStructCol[3] = {0.72f, 0.74f, 0.77f};  // uncoloured thin plates: decks, walls
const float kPreferCol[3] = {0.45f, 0.74f, 0.55f};  // tray / trunk / penetration
const float kForbidCol[3] = {0.90f, 0.30f, 0.30f};  // C-ZONE keep-out, drawn see-through
// Magenta: yellow is lv_power, orange is fuel.
const float kSelectCol[3] = {1.0f, 0.45f, 0.9f};
const float kBgTop[3] = {0.13f, 0.15f, 0.18f};
const float kBgBottom[3] = {0.34f, 0.37f, 0.42f};

}  // namespace

Viewport::Viewport(obrussa::Document* doc, QWidget* parent)
    : QOpenGLWidget(parent), doc_(doc) {
  QSurfaceFormat f = format();
  f.setSwapInterval(0);
  setFormat(f);
  setMouseTracking(true);
  // Hover picks at most every 30 ms, and always once more where the cursor came to rest.
  hover_timer_ = new QTimer(this);
  hover_timer_->setSingleShot(true);
  hover_timer_->setInterval(30);
  connect(hover_timer_, &QTimer::timeout, this, &Viewport::updateHover);
}

void Viewport::setHidden(const QString& id, bool hidden) {
  if (hidden == hidden_.contains(id)) return;
  if (hidden) {
    hidden_.insert(id);
    if (selected_ == id) clearSelection();
    if (hover_ == id) hover_.clear();
  } else {
    hidden_.remove(id);
  }
  update();
}

void Viewport::updateHover() {
  QElapsedTimer t;
  t.start();
  const QString h = rect().contains(hover_pos_) ? pickId(hover_pos_) : QString();
  // A heavy model picks slowly; space the next pick so the cursor never lags behind.
  hover_timer_->setInterval(std::clamp(static_cast<int>(t.elapsed() * 3), 30, 400));
  if (h != hover_) {
    hover_ = h;
    emit hoverChanged(hover_);
  }
  update();  // the chip follows the cursor even over the same entity
}

void Viewport::leaveEvent(QEvent* e) {
  QOpenGLWidget::leaveEvent(e);
  hover_timer_->stop();
  if (hover_.isEmpty()) return;
  hover_.clear();
  emit hoverChanged(hover_);
  update();
}

bool Viewport::project(const obrussa::Vec3& p, QPointF* out) const {
  const double v[4] = {p.x, p.y, p.z, 1};
  double e[4] = {}, c[4] = {};
  for (int r = 0; r < 4; ++r)
    for (int k = 0; k < 4; ++k) e[r] += mv_[k * 4 + r] * v[k];
  for (int r = 0; r < 4; ++r)
    for (int k = 0; k < 4; ++k) c[r] += pj_[k * 4 + r] * e[k];
  if (c[3] <= 1e-9) return false;
  *out = QPointF((c[0] / c[3] * 0.5 + 0.5) * width(), (0.5 - c[1] / c[3] * 0.5) * height());
  return true;
}

Viewport::~Viewport() {
  if (context()) {
    makeCurrent();
    releaseGpu();
    delete prog_;
    prog_ = nullptr;
    doneCurrent();
  }
}

void Viewport::setGhostPath(int idx, const std::vector<obrussa::Vec3>& pts) {
  if (idx < 0) return;
  if (static_cast<size_t>(idx) >= ghosts_.size()) ghosts_.resize(static_cast<size_t>(idx) + 1);
  ghosts_[static_cast<size_t>(idx)] = pts;
  update();
}

void Viewport::clearGhostPaths() {
  if (ghosts_.empty()) return;
  ghosts_.clear();
  update();
}

void Viewport::orbit(float dx, float dy) {
  yaw_ += dx * 0.005f;
  pitch_ = std::clamp(pitch_ + dy * 0.005f, -1.5f, 1.5f);
  update();
}
void Viewport::pan(float dx, float dy) {
  // Screen-space: the grabbed point follows the cursor whatever the orbit.
  QVector3D back, right, up;
  camera_basis(yaw_, pitch_, &back, &right, &up);
  target_ += (right * -dx + up * dy) * dist_ * 0.001f;
  update();
}
void Viewport::dolly(float d) {
  dist_ = std::clamp(dist_ * (d > 0 ? 0.9f : 1.1f), 50.f, kMaxDist);
  update();
}

void Viewport::setCamera(float yaw, float pitch, float dist, const QVector3D& target) {
  yaw_ = yaw;
  pitch_ = std::clamp(pitch, -1.5f, 1.5f);
  dist_ = std::clamp(dist, 50.f, kMaxDist);
  target_ = target;
  update();
}

void Viewport::fitBox(const obrussa::Aabb& b) {
  if (!box_ok(b)) return;
  const QVector3D c(float(b.mn.x + b.mx.x) * 0.5f, float(b.mn.y + b.mx.y) * 0.5f,
                    float(b.mn.z + b.mx.z) * 0.5f);
  QVector3D back, right, up;
  camera_basis(yaw_, pitch_, &back, &right, &up);
  const float aspect = width() > 0 && height() > 0 ? width() / float(height()) : 1.6f;
  const float ty = kFovTan, tx = kFovTan * aspect;
  // Eye at c + back·d: a corner q fits when |q·right| ≤ tx·(d − q·back), likewise for up.
  float d = 0;
  for (int i = 0; i < 8; ++i) {
    const QVector3D q = QVector3D(float((i & 1) ? b.mx.x : b.mn.x), float((i & 2) ? b.mx.y : b.mn.y),
                                  float((i & 4) ? b.mx.z : b.mn.z)) -
                        c;
    const float lateral = std::max(std::abs(QVector3D::dotProduct(q, right)) / tx,
                                   std::abs(QVector3D::dotProduct(q, up)) / ty);
    d = std::max(d, QVector3D::dotProduct(q, back) + lateral);
  }
  target_ = c;
  dist_ = std::clamp(d * 1.1f, 50.f, kMaxDist);
  update();
}

void Viewport::frameAll() {
  refreshMeshInfo();
  fitBox(visibleBounds());
}

void Viewport::frameSelected() {
  if (!doc_ || selected_.isEmpty()) {
    frameAll();
    return;
  }
  refreshMeshInfo();
  const std::string id = selected_.toStdString();
  obrussa::Aabb b;
  auto it = mesh_info_.find(id);
  if (it != mesh_info_.end()) {
    b = it->second.box;
  } else if (auto pit = doc_->ports.find(id); pit != doc_->ports.end()) {
    const obrussa::Vec3 p = obrussa::port_world_p(*doc_, pit->second);
    b.expand(p - obrussa::Vec3{150, 150, 150});
    b.expand(p + obrussa::Vec3{150, 150, 150});
  }
  if (box_ok(b))
    fitBox(b);
  else
    frameAll();
}

void Viewport::frameG10Grid() {
  // 22×20×19 boxes at (200+ix*22, iy*22, iz*22), 18 mm. Center ≈ (440, 218, 207).
  // Look from +X+Y+Z so the lattice fills the frame; bulkhead at x=0 stays off-axis.
  setCamera(0.85f, 0.48f, 980.f, QVector3D(440.f, 218.f, 207.f));
}

void Viewport::frameDemoRoom() {
  setCamera(0.92f, 0.38f, 9200.f, QVector3D(4000.f, 1200.f, 450.f));
}

void Viewport::fillOnscreenFpsTess(size_t ntri_target) {
  size_t nquad = std::max<size_t>(ntri_target / 2, 500000);
  if (nquad > 2500000) nquad = 2500000;  // ≤5M tri
  int nx = static_cast<int>(std::sqrt(static_cast<double>(nquad)));
  int ny = static_cast<int>(nquad / static_cast<size_t>(nx));
  obrussa::TessMesh m;
  m.entity_id = "onscreen_fps";
  m.color = {0.55f, 0.62f, 0.7f};
  const int vx = nx + 1, vy = ny + 1;
  m.xyz.resize(static_cast<size_t>(vx) * vy * 3);
  m.idx.resize(static_cast<size_t>(nx) * ny * 6);
  const float ox = 200.f, oy = 0.f, oz = -2.f;
  const float sx = 500.f / float(nx), sy = 440.f / float(ny);
  for (int y = 0; y < vy; ++y)
    for (int x = 0; x < vx; ++x) {
      size_t i = (static_cast<size_t>(y) * vx + x) * 3;
      m.xyz[i] = ox + x * sx;
      m.xyz[i + 1] = oy + y * sy;
      m.xyz[i + 2] = oz;
    }
  size_t t = 0;
  for (int y = 0; y < ny; ++y)
    for (int x = 0; x < nx; ++x) {
      uint32_t a = static_cast<uint32_t>(y * vx + x);
      uint32_t b = a + 1;
      uint32_t c = a + static_cast<uint32_t>(vx);
      uint32_t d = c + 1;
      m.idx[t++] = a;
      m.idx[t++] = b;
      m.idx[t++] = d;
      m.idx[t++] = a;
      m.idx[t++] = d;
      m.idx[t++] = c;
    }
  // Viewport-local: a kernel pull replaces doc_->tess, and the UI must not write Document memory.
  bench_mesh_ = std::move(m);
  update();
}

size_t Viewport::benchTriangles() const { return bench_mesh_.idx.size() / 3; }

void Viewport::initializeGL() {
  frame_clock_.start();
  initializeOpenGLFunctions();
  glEnable(GL_DEPTH_TEST);
  glEnable(GL_CULL_FACE);
  glClearColor(kBgBottom[0], kBgBottom[1], kBgBottom[2], 1);
  if (format().samples() > 1) glEnable(GL_MULTISAMPLE);
  const auto* ven = glGetString(GL_VENDOR);
  const auto* r = glGetString(GL_RENDERER);
  const auto* v = glGetString(GL_VERSION);
  gl_vendor_ = ven ? QString::fromLatin1(reinterpret_cast<const char*>(ven)) : QStringLiteral("?");
  gl_info_ = QStringLiteral("%1 · %2")
                 .arg(r ? QString::fromLatin1(reinterpret_cast<const char*>(r)) : QStringLiteral("?"))
                 .arg(v ? QString::fromLatin1(reinterpret_cast<const char*>(v)) : QStringLiteral("?"));
#ifdef _WIN32
  using PfnSwap = BOOL(WINAPI*)(int);
  if (auto p = reinterpret_cast<PfnSwap>(wglGetProcAddress("wglSwapIntervalEXT"))) p(0);
#endif
  if (qEnvironmentVariableIntValue("OBRUSSA_GL_FIXED") == 0 && !prog_) {
    auto* p = new QOpenGLShaderProgram;
    if (p->addShaderFromSourceCode(QOpenGLShader::Vertex, kVertSrc) &&
        p->addShaderFromSourceCode(QOpenGLShader::Fragment, kFragSrc) && p->link()) {
      prog_ = p;
      u_up_ = p->uniformLocation("u_up");
      u_shiny_ = p->uniformLocation("u_shiny");
    } else {
      std::fprintf(stderr, "viewport shader off: %s\n", p->log().toUtf8().constData());
      delete p;
    }
  }
  std::fprintf(stderr, "onscreen_gl vendor=%s renderer=%s version=%s swap=%d shader=%d\n",
               gl_vendor_.toUtf8().constData(),
               r ? reinterpret_cast<const char*>(r) : "?",
               v ? reinterpret_cast<const char*>(v) : "?", format().swapInterval(),
               prog_ ? 1 : 0);
  std::fflush(stderr);
  emit glReady();
}

double Viewport::benchDrawS() {
  makeCurrent();
  QElapsedTimer t;
  t.start();
  overlay_ = false;  // QPainter needs the widget's paint cycle
  paintGL();
  overlay_ = true;
  glFinish();
  return t.nsecsElapsed() / 1e9;
}

void Viewport::resizeGL(int w, int h) { glViewport(0, 0, w, h); }

namespace {

void load_camera(int w, int h, float yaw, float pitch, float dist, const QVector3D& target, float n,
                 float f) {
  float aspect = h ? w / float(h) : 1;
  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  glFrustum(-aspect * kFovTan * n, aspect * kFovTan * n, -kFovTan * n, kFovTan * n, n, f);
  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();
  const QVector3D eye = target + eye_dir(yaw, pitch) * dist;
  float cx = eye.x(), cy = eye.y(), cz = eye.z();
  float fx = target.x() - cx, fyv = target.y() - cy, fz = target.z() - cz;
  float fl = std::sqrt(fx * fx + fyv * fyv + fz * fz);
  if (fl < 1e-6f) return;
  fx /= fl;
  fyv /= fl;
  fz /= fl;
  float ux = kUp.x(), uy = kUp.y(), uz = kUp.z();
  float sx = fyv * uz - fz * uy, sy = fz * ux - fx * uz, sz = fx * uy - fyv * ux;
  float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
  sx /= sl;
  sy /= sl;
  sz /= sl;
  ux = sy * fz - sz * fyv;
  uy = sz * fx - sx * fz;
  uz = sx * fyv - sy * fx;
  float m[16] = {sx, ux, -fx, 0, sy, uy, -fyv, 0, sz, uz, -fz, 0, 0, 0, 0, 1};
  glMultMatrixf(m);
  glTranslatef(-cx, -cy, -cz);
}

}  // namespace

void Viewport::renderDoc(const obrussa::Document* doc, int w, int h, float yaw, float pitch, float dist,
                         const QVector3D& target, bool clip_on, double clip_z) {
  ::glViewport(0, 0, w, h);
  ::glEnable(GL_DEPTH_TEST);
  ::glEnable(GL_CULL_FACE);
  ::glClearColor(0.12f, 0.13f, 0.15f, 1);
  ::glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  load_camera(w, h, yaw, pitch, dist, target, 1.f, 50000.f);

#if defined(GL_CLIP_PLANE0)
  if (clip_on) {
    const GLdouble eq[4] = {0, 0, 1, -clip_z};
    ::glClipPlane(GL_CLIP_PLANE0, eq);
    ::glEnable(GL_CLIP_PLANE0);
  } else {
    ::glDisable(GL_CLIP_PLANE0);
  }
#endif

  if (!doc) return;
  ::glEnableClientState(GL_VERTEX_ARRAY);
  for (auto& kv : doc->tess) {
    auto& mesh = kv.second;
    if (mesh.xyz.empty() || mesh.idx.empty()) continue;
    ::glColor3f(mesh.color[0], mesh.color[1], mesh.color[2]);
    ::glVertexPointer(3, GL_FLOAT, 0, mesh.xyz.data());
    // NVIDIA AV if GL_NORMAL_ARRAY is on with empty or mismatched nrm.
    if (mesh.nrm.size() == mesh.xyz.size() && !mesh.nrm.empty()) {
      ::glEnableClientState(GL_NORMAL_ARRAY);
      ::glNormalPointer(GL_FLOAT, 0, mesh.nrm.data());
    } else {
      ::glDisableClientState(GL_NORMAL_ARRAY);
    }
    ::glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(mesh.idx.size()), GL_UNSIGNED_INT,
                     mesh.idx.data());
  }
  ::glDisableClientState(GL_VERTEX_ARRAY);
  ::glDisableClientState(GL_NORMAL_ARRAY);
}

void Viewport::releaseGpu() {
  if (vbo_) glDeleteBuffers(1, &vbo_);
  if (ibo_) glDeleteBuffers(1, &ibo_);
  if (nbo_) glDeleteBuffers(1, &nbo_);
  if (lbo_) glDeleteBuffers(1, &lbo_);
  vbo_ = ibo_ = nbo_ = lbo_ = 0;
  gpu_sig_ = 0;
  chunks_.clear();
}

uint64_t Viewport::refreshMeshInfo() const {
  uint64_t sig = kFnvBasis;
  const uint64_t gen = ++info_gen_;
  size_t n_live = 0;
  if (doc_) {
    sig = fnv_mix(sig, doc_->journal_seq);
    sig = fnv_mix(sig, doc_->tess.size());
    for (auto& kv : doc_->tess) {
      const uint64_t ms = mesh_sig(kv.second);
      sig = fnv_mix(fnv_mix(sig, std::hash<std::string>{}(kv.first)), ms);
      MeshInfo& info = mesh_info_[kv.first];
      info.gen = gen;
      if (info.sig != ms) {
        info.sig = ms;
        info.box = mesh_aabb(kv.second);
        info.edges = feature_edges(kv.second);
      }
    }
    n_live = doc_->tess.size();
  }
  if (mesh_info_.size() > n_live)
    for (auto it = mesh_info_.begin(); it != mesh_info_.end();)
      it = it->second.gen == gen ? std::next(it) : mesh_info_.erase(it);
  const uint64_t bs = mesh_sig(bench_mesh_);
  if (bench_info_.sig != bs) {
    bench_info_.sig = bs;
    bench_info_.box = mesh_aabb(bench_mesh_);
  }
  return fnv_mix(sig, bs);
}

obrussa::Aabb Viewport::visibleBounds() const {
  obrussa::Aabb b;
  if (doc_) {
    for (auto& kv : mesh_info_) {
      if (!box_ok(kv.second.box) || hidden_.contains(QString::fromStdString(kv.first))) continue;
      b.expand(kv.second.box);
    }
    for (auto& kv : doc_->ports) {
      if (hidden_.contains(QString::fromStdString(kv.first))) continue;
      b.expand(obrussa::port_world_p(*doc_, kv.second));
    }
  }
  if (!bench_mesh_.idx.empty() && box_ok(bench_info_.box)) b.expand(bench_info_.box);
  floor_z_ = box_ok(b) ? std::min(0.0, b.mn.z) : 0.0;
  scene_ext_ = box_ok(b) ? std::max({b.mx.x - b.mn.x, b.mx.y - b.mn.y, b.mx.z - b.mn.z}) : 0.0;
  return b;
}

bool Viewport::isWall(const std::string& key) const {
  if (!see_through_ || !doc_ || !doc_->instances.count(key)) return false;
  auto it = mesh_info_.find(key);
  if (it == mesh_info_.end() || !box_ok(it->second.box)) return false;
  const obrussa::Aabb& b = it->second.box;
  const double e[3] = {b.mx.x - b.mn.x, b.mx.y - b.mn.y, b.mx.z - b.mn.z};
  if (e[2] <= e[0] && e[2] <= e[1]) return false;  // thin in z: floors and decks stay solid
  double d[3] = {e[0], e[1], e[2]};
  std::sort(d, d + 3);
  // Thin against its length, tall or wide enough to hide a room, and long against the scene.
  return d[0] < 0.08 * d[2] && d[1] >= 0.12 * d[2] && d[2] >= 0.3 * scene_ext_;
}

void Viewport::syncGpu() {
  uint64_t sig = refreshMeshInfo();
  uint64_t hidden_sum = 0;
  for (const auto& h : hidden_) hidden_sum += qHash(h);
  sig = fnv_mix(fnv_mix(sig, static_cast<uint64_t>(hidden_.size())), hidden_sum);
  if (sig == gpu_sig_ && vbo_) return;
  gpu_sig_ = sig;
  chunks_.clear();
  std::vector<float> xyz;
  std::vector<float> nrm;
  std::vector<uint32_t> idx;
  std::vector<float> lines;
  {
    size_t nv = bench_mesh_.xyz.size(), ni = bench_mesh_.idx.size(), nl = 0;
    if (doc_)
      for (auto& kv : doc_->tess) {
        if (hidden_.contains(QString::fromStdString(kv.first))) continue;
        nv += kv.second.xyz.size();
        ni += kv.second.idx.size();
        auto it = mesh_info_.find(kv.first);
        if (it != mesh_info_.end()) nl += it->second.edges.size();
      }
    xyz.reserve(nv);
    nrm.reserve(nv);
    idx.reserve(ni);
    lines.reserve(nl);
    auto add_mesh = [&](const std::string& key, const obrussa::TessMesh& mesh, const MeshInfo* info) {
      if (mesh.xyz.empty() || mesh.idx.empty()) return;
      const uint32_t base = static_cast<uint32_t>(xyz.size() / 3);
      xyz.insert(xyz.end(), mesh.xyz.begin(), mesh.xyz.end());
      append_normals(mesh, &nrm);
      DrawChunk c;
      c.entity = key;
      c.first = static_cast<int>(idx.size());
      for (auto i : mesh.idx) idx.push_back(base + i);
      c.count = static_cast<int>(mesh.idx.size());
      if (info && !info->edges.empty()) {
        c.edge_first = static_cast<int>(lines.size() / 3);
        c.edge_count = static_cast<int>(info->edges.size() / 3);
        lines.insert(lines.end(), info->edges.begin(), info->edges.end());
      }
      c.color[0] = mesh.color[0];
      c.color[1] = mesh.color[1];
      c.color[2] = mesh.color[2];
      chunks_.push_back(c);
    };
    if (doc_)
      for (auto& kv : doc_->tess) {
        if (hidden_.contains(QString::fromStdString(kv.first))) continue;
        auto it = mesh_info_.find(kv.first);
        add_mesh(kv.first, kv.second, it == mesh_info_.end() ? nullptr : &it->second);
      }
    add_mesh("onscreen_fps", bench_mesh_, nullptr);
  }
  if (!vbo_) glGenBuffers(1, &vbo_);
  if (!ibo_) glGenBuffers(1, &ibo_);
  if (!nbo_) glGenBuffers(1, &nbo_);
  if (!lbo_) glGenBuffers(1, &lbo_);
  glBindBuffer(GL_ARRAY_BUFFER, vbo_);
  glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(xyz.size() * sizeof(float)),
               xyz.empty() ? nullptr : xyz.data(), GL_STATIC_DRAW);
  glBindBuffer(GL_ARRAY_BUFFER, nbo_);
  glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(nrm.size() * sizeof(float)),
               nrm.empty() ? nullptr : nrm.data(), GL_STATIC_DRAW);
  glBindBuffer(GL_ARRAY_BUFFER, lbo_);
  glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(lines.size() * sizeof(float)),
               lines.empty() ? nullptr : lines.data(), GL_STATIC_DRAW);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_);
  glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(idx.size() * sizeof(uint32_t)),
               idx.empty() ? nullptr : idx.data(), GL_STATIC_DRAW);
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}

void Viewport::applyCamera(const obrussa::Aabb& scene) {
  // Device pixels: the frustum keeps the logical aspect, so cameraRay (logical) still matches.
  const qreal dpr = devicePixelRatioF();
  const int w = std::max(1, static_cast<int>(std::lround(width() * dpr)));
  const int h = std::max(1, static_cast<int>(std::lround(height() * dpr)));
  ::glViewport(0, 0, w, h);
  ::glEnable(GL_DEPTH_TEST);
  ::glClearColor(kBgBottom[0], kBgBottom[1], kBgBottom[2], 1);
  ::glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  // Near/far hug the scene (grid, previews and ghosts included) so depth precision follows zoom.
  float zn = 1.f, zf = 50000.f;
  if (box_ok(scene)) {
    obrussa::Aabb b = scene;
    const GridSpec g = grid_spec(scene, floor_z_);
    b.expand({g.x0, g.y0, g.z});
    b.expand({g.x1, g.y1, g.z});
    for (auto& p : preview_) b.expand(p);
    for (auto& gp : ghosts_)
      for (auto& p : gp) b.expand(p);
    const QVector3D c(float(b.mn.x + b.mx.x) * 0.5f, float(b.mn.y + b.mx.y) * 0.5f,
                      float(b.mn.z + b.mx.z) * 0.5f);
    const float r = 0.5f * QVector3D(float(b.mx.x - b.mn.x), float(b.mx.y - b.mn.y),
                                     float(b.mx.z - b.mn.z)).length() + 1.f;
    const float d = (target_ + eye_dir(yaw_, pitch_) * dist_ - c).length();
    zf = d + r * 1.05f + 10.f;
    zn = std::max({d - r * 1.05f, zf / 5000.f, 0.5f});
  }
  load_camera(w, h, yaw_, pitch_, dist_, target_, zn, zf);
  ::glGetDoublev(GL_MODELVIEW_MATRIX, mv_);
  ::glGetDoublev(GL_PROJECTION_MATRIX, pj_);
#if defined(GL_CLIP_PLANE0)
  // Plane is taken in eye space under this modelview; paintGL enables it around the model only.
  const GLdouble eq[4] = {0, 0, 1, -clip_z_};
  ::glClipPlane(GL_CLIP_PLANE0, eq);
  ::glDisable(GL_CLIP_PLANE0);
#endif
}

void Viewport::drawBackground() {
  ::glDisable(GL_DEPTH_TEST);
  ::glDisable(GL_LIGHTING);
  ::glMatrixMode(GL_PROJECTION);
  ::glPushMatrix();
  ::glLoadIdentity();
  ::glMatrixMode(GL_MODELVIEW);
  ::glPushMatrix();
  ::glLoadIdentity();
  ::glBegin(GL_QUADS);
  ::glColor3f(kBgBottom[0], kBgBottom[1], kBgBottom[2]);
  ::glVertex2f(-1, -1);
  ::glVertex2f(1, -1);
  ::glColor3f(kBgTop[0], kBgTop[1], kBgTop[2]);
  ::glVertex2f(1, 1);
  ::glVertex2f(-1, 1);
  ::glEnd();
  ::glPopMatrix();
  ::glMatrixMode(GL_PROJECTION);
  ::glPopMatrix();
  ::glMatrixMode(GL_MODELVIEW);
  ::glEnable(GL_DEPTH_TEST);
}

void Viewport::drawGrid(const obrussa::Aabb& scene) {
  const GridSpec g = grid_spec(scene, floor_z_);
  // Drawn before the model without depth writes: bodies cover it, empty floor shows it.
  ::glDisable(GL_LIGHTING);
  ::glEnable(GL_BLEND);
  ::glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  ::glEnable(GL_LINE_SMOOTH);
  ::glDepthMask(GL_FALSE);
  ::glLineWidth(1.f);
  ::glBegin(GL_LINES);
  const int nx = static_cast<int>(std::lround((g.x1 - g.x0) / g.minor));
  const int ny = static_cast<int>(std::lround((g.y1 - g.y0) / g.minor));
  for (int i = 0; i <= nx; ++i) {
    const float x = g.x0 + i * g.minor;
    ::glColor4f(0.80f, 0.85f, 0.92f, i % 10 == 0 ? 0.22f : 0.07f);
    ::glVertex3f(x, g.y0, g.z);
    ::glVertex3f(x, g.y1, g.z);
  }
  for (int i = 0; i <= ny; ++i) {
    const float y = g.y0 + i * g.minor;
    ::glColor4f(0.80f, 0.85f, 0.92f, i % 10 == 0 ? 0.22f : 0.07f);
    ::glVertex3f(g.x0, y, g.z);
    ::glVertex3f(g.x1, y, g.z);
  }
  // World X and Y axes where they cross the grid, in the triad's colors.
  if (g.y0 <= 0 && g.y1 >= 0) {
    ::glColor4f(0.92f, 0.35f, 0.35f, 0.55f);
    ::glVertex3f(g.x0, 0, g.z);
    ::glVertex3f(g.x1, 0, g.z);
  }
  if (g.x0 <= 0 && g.x1 >= 0) {
    ::glColor4f(0.47f, 0.80f, 0.37f, 0.55f);
    ::glVertex3f(0, g.y0, g.z);
    ::glVertex3f(0, g.y1, g.z);
  }
  ::glEnd();
  ::glDepthMask(GL_TRUE);
  ::glDisable(GL_BLEND);
}

void Viewport::drawGpu() {
  drawn_tri_ = 0;
  drew_prefer_ = drew_forbid_ = drew_wall_ = false;
  if (!vbo_ || !nbo_ || chunks_.empty()) return;

  // Colors are decided per frame, so selection and corridor edits never wait for a re-upload.
  // Corridor matching follows is_prefer_corridor (inst id or body id).
  std::unordered_set<std::string> prefer, forbid;
  const std::string sel = selected_.toStdString();
  const std::string hov = hover_ == selected_ ? std::string() : hover_.toStdString();
  if (doc_)
    for (auto& kv : doc_->corridors) (kv.second.prefer ? prefer : forbid).insert(kv.second.solid_id);
  auto is_plate = [&](const std::string& key) {
    auto it = mesh_info_.find(key);
    if (it == mesh_info_.end() || !box_ok(it->second.box)) return false;
    const obrussa::Aabb& b = it->second.box;
    double d[3] = {b.mx.x - b.mn.x, b.mx.y - b.mn.y, b.mx.z - b.mn.z};
    std::sort(d, d + 3);
    return d[2] > 0 && d[0] < 0.06 * d[2] && d[1] > 0.3 * d[2];
  };
  // Material from size rather than a lookup table: a 30 mm lever is machined hardware and
  // catches a highlight, a 4 m plate is painted steel and does not. Size is all an imported
  // STEP gives us, so this holds for customer geometry too, not just the demo scenes.
  auto gloss_of = [&](const std::string& key) {
    auto it = mesh_info_.find(key);
    if (it == mesh_info_.end() || !box_ok(it->second.box)) return 0.2f;
    const obrussa::Aabb& b = it->second.box;
    const double s = std::max({b.mx.x - b.mn.x, b.mx.y - b.mn.y, b.mx.z - b.mn.z});
    if (s <= 0) return 0.2f;
    const double t = std::clamp((std::log(s) - std::log(60.0)) / std::log(25.0), 0.0, 1.0);
    return float(0.82 - 0.74 * t);
  };
  struct Look {
    float rgb[3];
    float shiny;
    bool forbid;
    bool glass;  // see-through wall
    bool tray;   // prefer corridor: translucent, so the runs laid in it show
    bool run;
    bool sel;
    bool hov;
  };
  std::vector<Look> looks(chunks_.size());
  bool any_clear = false, any_edges = false, any_runs = false;
  const size_t n_pal = sizeof(kBodyPalette) / sizeof(kBodyPalette[0]);
  for (size_t i = 0; i < chunks_.size(); ++i) {
    const DrawChunk& c = chunks_[i];
    Look& l = looks[i];
    const float* col = c.color;
    l.shiny = 0.2f;
    l.forbid = false;
    l.glass = false;
    l.tray = false;
    l.run = false;
    l.sel = false;
    l.hov = false;
    const obrussa::Instance* inst = nullptr;
    if (doc_) {
      auto it = doc_->instances.find(c.entity);
      if (it != doc_->instances.end()) inst = &it->second;
    }
    // Priority: selection > prefer / forbid corridor > STEP or demo colour > plate > name palette.
    if (!inst) {
      l.run = doc_ && doc_->runs.count(c.entity);
      l.shiny = l.run ? 0.6f : 0.1f;  // runs keep their system tint
    } else if (prefer.count(inst->id) || prefer.count(inst->body_id)) {
      col = kPreferCol;
      l.shiny = 0.85f;
      l.tray = true;
      drew_prefer_ = true;
    } else if (forbid.count(inst->id) || forbid.count(inst->body_id)) {
      col = kForbidCol;
      l.shiny = 0;
      l.forbid = true;
    } else {
      if (inst->has_color) {
        col = inst->color.data();
        l.shiny = gloss_of(c.entity);
      } else if (is_plate(c.entity)) {
        col = kStructCol;
        l.shiny = 0.05f;
      } else {
        // Same name, same colour: four "Wheel" read as one kind of part.
        col = kBodyPalette[std::hash<std::string>{}(inst->name.empty() ? c.entity : inst->name) % n_pal];
        l.shiny = gloss_of(c.entity);
      }
      l.glass = isWall(c.entity);
    }
    if (!sel.empty() && c.entity == sel) {
      col = kSelectCol;
      l.shiny = 0.4f;
      l.forbid = false;
      l.glass = false;
      l.tray = false;
      l.sel = true;
    }
    std::copy(col, col + 3, l.rgb);
    if (!hov.empty() && c.entity == hov) {
      l.hov = true;
      for (float& v : l.rgb) v += (1.f - v) * 0.25f;
    }
    drew_forbid_ = drew_forbid_ || l.forbid;
    drew_wall_ = drew_wall_ || l.glass;
    any_clear = any_clear || l.forbid || l.glass || l.tray;
    any_runs = any_runs || l.run;
    any_edges = any_edges || c.edge_count > 0;
  }

  GLfloat mv[16];
  ::glGetFloatv(GL_MODELVIEW_MATRIX, mv);
  float last_shiny = -1;
  auto begin_faces = [&] {
    glBindBuffer(GL_ARRAY_BUFFER, nbo_);
    ::glEnableClientState(GL_NORMAL_ARRAY);
    ::glNormalPointer(GL_FLOAT, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    ::glEnableClientState(GL_VERTEX_ARRAY);
    ::glVertexPointer(3, GL_FLOAT, 0, nullptr);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo_);
    if (prog_) {
      prog_->bind();
      prog_->setUniformValue(u_up_, QVector3D(mv[8], mv[9], mv[10]));  // world +Z in eye space
      last_shiny = -1;
      ::glDisable(GL_CULL_FACE);  // two-sided in the shader: open STEP shells and cut sections
      return;
    }
    // Fallback headlight fixed in eye space: every visible face is lit, and faces differ by angle.
    static const GLfloat light_dir[4] = {0.35f, 0.55f, 1.f, 0.f};
    static const GLfloat diffuse[4] = {0.75f, 0.75f, 0.75f, 1.f};
    static const GLfloat ambient[4] = {0.35f, 0.35f, 0.35f, 1.f};
    ::glPushMatrix();
    ::glLoadIdentity();
    ::glLightfv(GL_LIGHT0, GL_POSITION, light_dir);
    ::glPopMatrix();
    ::glLightfv(GL_LIGHT0, GL_DIFFUSE, diffuse);
    ::glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);
    ::glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
    ::glEnable(GL_COLOR_MATERIAL);
    ::glEnable(GL_LIGHT0);
    ::glEnable(GL_LIGHTING);
    ::glEnable(GL_CULL_FACE);
  };
  auto end_faces = [&] {
    if (prog_) {
      prog_->release();
    } else {
      ::glDisable(GL_LIGHTING);
      ::glDisable(GL_COLOR_MATERIAL);
    }
    ::glDisableClientState(GL_NORMAL_ARRAY);
  };
  size_t drawn = 0;
  auto draw_faces = [&](size_t i, float alpha) {
    const Look& l = looks[i];
    const DrawChunk& c = chunks_[i];
    ::glColor4f(l.rgb[0], l.rgb[1], l.rgb[2], alpha);
    if (prog_ && l.shiny != last_shiny) {
      prog_->setUniformValue(u_shiny_, l.shiny);
      last_shiny = l.shiny;
    }
    glDrawElements(GL_TRIANGLES, c.count, GL_UNSIGNED_INT,
                   reinterpret_cast<const void*>(static_cast<uintptr_t>(c.first) * sizeof(uint32_t)));
    drawn += static_cast<size_t>(c.count) / 3;
  };
  // Outlines, darker than their body; the selection's outline bright and wide.
  auto draw_edges = [&](bool forbid_pass) {
    if (!any_edges || !lbo_) return;
    glBindBuffer(GL_ARRAY_BUFFER, lbo_);
    ::glEnableClientState(GL_VERTEX_ARRAY);
    ::glVertexPointer(3, GL_FLOAT, 0, nullptr);
    ::glEnable(GL_BLEND);
    ::glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    ::glEnable(GL_LINE_SMOOTH);
    ::glDepthMask(GL_FALSE);
    ::glLineWidth(1.f);
    int sel_i = -1, hov_i = -1;
    for (size_t i = 0; i < chunks_.size(); ++i) {
      const DrawChunk& c = chunks_[i];
      const Look& l = looks[i];
      if (c.edge_count == 0 || l.forbid != forbid_pass) continue;
      if (l.sel || l.hov) {
        (l.sel ? sel_i : hov_i) = static_cast<int>(i);
        continue;
      }
      if (forbid_pass)
        ::glColor4f(0.95f, 0.35f, 0.35f, 0.9f);
      else if (l.tray)
        ::glColor4f(l.rgb[0] * 0.8f, l.rgb[1] * 0.8f, l.rgb[2] * 0.8f, 0.95f);
      else if (l.glass)
        ::glColor4f(l.rgb[0] * 0.45f, l.rgb[1] * 0.45f, l.rgb[2] * 0.45f, 0.55f);
      else
        ::glColor4f(l.rgb[0] * 0.32f, l.rgb[1] * 0.32f, l.rgb[2] * 0.32f, 0.9f);
      glDrawArrays(GL_LINES, c.edge_first, c.edge_count);
    }
    if (hov_i >= 0) {
      const DrawChunk& c = chunks_[static_cast<size_t>(hov_i)];
      ::glLineWidth(2.f);
      ::glColor4f(0.95f, 0.97f, 1.f, 0.85f);
      glDrawArrays(GL_LINES, c.edge_first, c.edge_count);
      ::glLineWidth(1.f);
    }
    if (sel_i >= 0) {
      const DrawChunk& c = chunks_[static_cast<size_t>(sel_i)];
      ::glLineWidth(2.f);
      ::glColor4f(1.f, 0.85f, 1.f, 1.f);
      glDrawArrays(GL_LINES, c.edge_first, c.edge_count);
      ::glLineWidth(1.f);
    }
    ::glDepthMask(GL_TRUE);
    ::glDisable(GL_BLEND);
  };

  // Faces sit a hair behind their outlines.
  if (any_edges) {
    ::glEnable(GL_POLYGON_OFFSET_FILL);
    ::glPolygonOffset(1.f, 1.f);
  }
  auto clear = [&](size_t i) { return looks[i].forbid || looks[i].glass || looks[i].tray; };
  begin_faces();
  for (size_t i = 0; i < chunks_.size(); ++i)
    if (!clear(i) && !looks[i].run) draw_faces(i, 1.f);
  if (any_runs) {
    // Centrelines go down before the tubes: where a tube is thicker than the line it paints over
    // it, and where it is thinner than a pixel or two (a whole ship in view) the line still shows.
    end_faces();
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    ::glDisableClientState(GL_VERTEX_ARRAY);
    ::glEnable(GL_LINE_SMOOTH);
    ::glEnable(GL_BLEND);
    ::glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    ::glLineWidth(3.f);
    for (size_t i = 0; i < chunks_.size(); ++i) {
      if (!looks[i].run) continue;
      const Look& l = looks[i];
      ::glColor4f(l.rgb[0], l.rgb[1], l.rgb[2], 1.f);
      ::glBegin(GL_LINES);
      for (const obrussa::Segment& s : obrussa::run_segments(*doc_, chunks_[i].entity)) {
        obrussa::Vec3 prev = s.a;
        const obrussa::Vec3 u = s.a - s.arc_center, v = s.b - s.arc_center;
        const double th = s.kind == obrussa::SegmentKind::line || s.radius <= 0
                              ? 0
                              : std::acos(std::clamp(u.dot(v) / std::max(1e-9, u.length() * v.length()), -1.0, 1.0));
        const int steps = th > 1e-3 && std::sin(th) > 1e-6 ? 8 : 1;
        for (int k = 1; k <= steps; ++k) {
          const double t = double(k) / steps;
          const obrussa::Vec3 p = steps == 1 ? s.b
                                           : s.arc_center + u * (std::sin((1 - t) * th) / std::sin(th)) +
                                                 v * (std::sin(t * th) / std::sin(th));
          ::glVertex3d(prev.x, prev.y, prev.z);
          ::glVertex3d(p.x, p.y, p.z);
          prev = p;
        }
      }
      ::glEnd();
    }
    ::glLineWidth(1.f);
    ::glDisable(GL_BLEND);
    begin_faces();
    for (size_t i = 0; i < chunks_.size(); ++i)
      if (looks[i].run) draw_faces(i, 1.f);
  }
  end_faces();
  draw_edges(false);

  // Keep-out zones, walls and trays last and without depth writes, so what they cover stays
  // visible and ports behind them still pass the depth test.
  if (any_clear) {
    begin_faces();
    ::glEnable(GL_BLEND);
    ::glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    ::glDepthMask(GL_FALSE);
    for (size_t i = 0; i < chunks_.size(); ++i)
      if (clear(i)) draw_faces(i, looks[i].forbid ? 0.3f : looks[i].glass ? 0.14f : 0.42f);
    ::glDepthMask(GL_TRUE);
    ::glDisable(GL_BLEND);
    end_faces();
    draw_edges(true);
  }
  drawn_tri_ = drawn;
  ::glDisable(GL_POLYGON_OFFSET_FILL);
  ::glEnable(GL_CULL_FACE);
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  ::glDisableClientState(GL_VERTEX_ARRAY);
  ::glDisableClientState(GL_NORMAL_ARRAY);
}

void Viewport::drawPorts() {
  if (!doc_ || doc_->ports.empty()) return;
  struct Dot {
    QVector3D p, axis;
    std::array<float, 3> rgb;
    int tier;  // 0 plain, 1 hovered, 2 selected
  };
  std::vector<Dot> dots;
  dots.reserve(doc_->ports.size());
  const std::string sel = selected_.toStdString();
  const std::string hov = hover_.toStdString();
  for (auto& kv : doc_->ports) {
    if (hidden_.contains(QString::fromStdString(kv.first))) continue;
    const obrussa::Vec3 p = obrussa::port_world_p(*doc_, kv.second);
    const obrussa::Vec3 a = obrussa::port_world_axis(*doc_, kv.second);
    dots.push_back({QVector3D(float(p.x), float(p.y), float(p.z)),
                    QVector3D(float(a.x), float(a.y), float(a.z)).normalized(),
                    obrussa::system_rgb(kv.second.sys),
                    kv.first == sel ? 2 : kv.first == hov ? 1 : 0});
  }
  if (dots.empty()) return;
  const QVector3D eye = target_ + eye_dir(yaw_, pitch_) * dist_;
  ::glDisable(GL_LIGHTING);
  ::glEnable(GL_BLEND);
  ::glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  ::glEnable(GL_POINT_SMOOTH);
  ::glEnable(GL_LINE_SMOOTH);
  ::glDepthFunc(GL_LEQUAL);
  // Axis stub: a fixed share of the eye distance, so it reads the same at any zoom.
  ::glLineWidth(2.f);
  ::glBegin(GL_LINES);
  for (auto& d : dots) {
    ::glColor4f(d.rgb[0], d.rgb[1], d.rgb[2], 1.f);
    const QVector3D tip = d.p + d.axis * (0.05f * (eye - d.p).length());
    ::glVertex3f(d.p.x(), d.p.y(), d.p.z());
    ::glVertex3f(tip.x(), tip.y(), tip.z());
  }
  ::glEnd();
  ::glLineWidth(1.f);
  auto ring = [&](float alpha) {
    static const float kOuter[3] = {15.f, 19.f, 20.f}, kInner[3] = {10.f, 13.f, 13.f};
    for (int pass = 0; pass < 2; ++pass) {
      const bool inner = pass == 1;
      for (int tier = 0; tier < 3; ++tier) {
        ::glPointSize(inner ? kInner[tier] : kOuter[tier]);
        ::glBegin(GL_POINTS);
        for (auto& d : dots) {
          if (d.tier != tier) continue;
          if (inner)
            ::glColor4f(d.rgb[0], d.rgb[1], d.rgb[2], alpha);
          else if (d.tier > 0)
            ::glColor4f(1.f, 1.f, 1.f, alpha);
          else
            ::glColor4f(0.05f, 0.05f, 0.07f, alpha);
          ::glVertex3f(d.p.x(), d.p.y(), d.p.z());
        }
        ::glEnd();
      }
    }
  };
  // A port behind a body still shows, faint; one in the open is solid.
  ::glDepthMask(GL_FALSE);
  ::glDisable(GL_DEPTH_TEST);
  ring(0.35f);
  ::glEnable(GL_DEPTH_TEST);
  ring(1.f);
  ::glDepthMask(GL_TRUE);
  ::glDepthFunc(GL_LESS);
  ::glPointSize(1.f);
  ::glDisable(GL_BLEND);
}

void Viewport::drawOverlay() {
  // A painter on the widget itself draws nothing inside paintGL on this Qt build (checked with a
  // filled rect); a paint device over the bound framebuffer does.
  const qreal dpr = devicePixelRatioF();
  QOpenGLPaintDevice dev(size() * dpr);
  dev.setDevicePixelRatio(dpr);
  QPainter pt(&dev);
  pt.setRenderHint(QPainter::Antialiasing);
  pt.setRenderHint(QPainter::TextAntialiasing);
  const QFont base = pt.font();
  // Axis triad, bottom left, turning with the camera.
  QVector3D back, right, up;
  camera_basis(yaw_, pitch_, &back, &right, &up);
  struct Axis {
    QVector3D d;
    QColor c;
    const char* s;
  };
  std::array<Axis, 3> ax = {{{QVector3D(1, 0, 0), QColor(235, 90, 90), "X"},
                             {QVector3D(0, 1, 0), QColor(120, 205, 95), "Y"},
                             {QVector3D(0, 0, 1), QColor(95, 150, 245), "Z"}}};
  std::sort(ax.begin(), ax.end(), [&](const Axis& a, const Axis& b) {
    return QVector3D::dotProduct(a.d, back) < QVector3D::dotProduct(b.d, back);
  });
  const QPointF o(46, height() - 46);
  const qreal L = 28;
  pt.setPen(Qt::NoPen);
  pt.setBrush(QColor(0, 0, 0, 60));
  pt.drawEllipse(o, 42, 42);
  QFont f = pt.font();
  f.setBold(true);
  f.setPointSizeF(8.5);
  pt.setFont(f);
  for (auto& a : ax) {
    const QPointF v(QVector3D::dotProduct(a.d, right) * L, -QVector3D::dotProduct(a.d, up) * L);
    pt.setPen(QPen(a.c, 2.4, Qt::SolidLine, Qt::RoundCap));
    pt.drawLine(o, o + v);
    const qreal len = std::hypot(v.x(), v.y());
    const QPointF lab = len > 1 ? o + v * ((len + 9) / len) : o + QPointF(9, -9);
    pt.drawText(QRectF(lab.x() - 8, lab.y() - 8, 16, 16), Qt::AlignCenter, QString::fromLatin1(a.s));
  }
  if (!doc_) return;

  const QColor panel(16, 18, 22, 210);
  auto to_q = [](const float* c, int a = 255) {
    return QColor::fromRgbF(c[0], c[1], c[2], a / 255.0);
  };
  auto chip = [&](const QRectF& r, const QColor& edge) {
    pt.setPen(edge.isValid() ? QPen(edge, 1.3) : QPen(Qt::NoPen));
    pt.setBrush(panel);
    pt.drawRoundedRect(r, 5, 5);
  };
  QFont small = base;
  small.setPointSizeF(8.5);
  pt.setFont(small);
  QFontMetricsF fm(small);

  // Legend, top left: what each colour on screen means.
  struct Entry {
    QColor c;
    QString text;
    int shape;  // 0 dot, 1 filled square, 2 outlined square
  };
  std::vector<Entry> legend;
  std::array<bool, 8> sys_on{};
  for (auto& kv : doc_->ports)
    if (!hidden_.contains(QString::fromStdString(kv.first))) sys_on[static_cast<size_t>(kv.second.sys)] = true;
  for (auto& kv : doc_->runs)
    if (!hidden_.contains(QString::fromStdString(kv.first))) sys_on[static_cast<size_t>(kv.second.sys)] = true;
  std::vector<obrussa::SystemKind> kinds;
  for (size_t i = 0; i < sys_on.size(); ++i)
    if (sys_on[i]) kinds.push_back(static_cast<obrussa::SystemKind>(i));
  std::sort(kinds.begin(), kinds.end(), [](obrussa::SystemKind a, obrussa::SystemKind b) {
    return obrussa::system_route_rank(a) < obrussa::system_route_rank(b);
  });
  for (auto k : kinds) legend.push_back({to_q(obrussa::system_rgb(k).data()), sys_label(k), 0});
  if (drew_prefer_) legend.push_back({to_q(kPreferCol, 170), QString::fromUtf8("Trays and preferred corridors"), 1});
  if (drew_forbid_) legend.push_back({to_q(kForbidCol, 150), QString::fromUtf8("Forbidden zone"), 1});
  if (drew_wall_) legend.push_back({QColor(200, 205, 212), QString::fromUtf8("Walls and bulkheads (see-through)"), 2});
  if (!selected_.isEmpty()) legend.push_back({to_q(kSelectCol), QString::fromUtf8("Selected"), 1});
  QRectF legend_r;
  if (!legend.empty()) {
    const qreal row = fm.height() + 4, pad = 8, sw = 12;
    QFont title = small;
    title.setBold(true);
    const QString head = QString::fromUtf8("Legend");
    qreal wmax = QFontMetricsF(title).horizontalAdvance(head);
    for (auto& e : legend) wmax = std::max(wmax, sw + 6 + fm.horizontalAdvance(e.text));
    legend_r = QRectF(10, 10, wmax + pad * 2, pad * 2 + row * qreal(legend.size() + 1));
    chip(legend_r, QColor());
    pt.setFont(title);
    pt.setPen(QColor(235, 238, 242));
    pt.drawText(QRectF(legend_r.left() + pad, legend_r.top() + pad, wmax, row), Qt::AlignVCenter, head);
    pt.setFont(small);
    qreal y = legend_r.top() + pad + row;
    for (auto& e : legend) {
      const QRectF sq(legend_r.left() + pad, y + (row - sw) / 2, sw, sw);
      if (e.shape == 0) {
        pt.setPen(QPen(QColor(10, 10, 12), 1.5));
        pt.setBrush(e.c);
        pt.drawEllipse(sq);
      } else if (e.shape == 1) {
        pt.setPen(Qt::NoPen);
        pt.setBrush(e.c);
        pt.drawRoundedRect(sq, 2, 2);
      } else {
        pt.setPen(QPen(e.c, 1.3));
        pt.setBrush(QColor(e.c.red(), e.c.green(), e.c.blue(), 45));
        pt.drawRoundedRect(sq, 2, 2);
      }
      pt.setPen(QColor(220, 224, 230));
      pt.drawText(QRectF(sq.right() + 6, y, wmax, row), Qt::AlignVCenter, e.text);
      y += row;
    }
  }

  // Banner, top centre, clear of the legend.
  QRectF banner_r;
  if (!banner_.isEmpty()) {
    QFont bf = base;
    bf.setPointSizeF(10);
    bf.setBold(true);
    pt.setFont(bf);
    const QFontMetricsF bm(bf);
    const qreal tw = bm.horizontalAdvance(banner_) + 32, th = bm.height() + 14;
    qreal x = (width() - tw) / 2;
    if (!legend_r.isNull() && x < legend_r.right() + 10) x = legend_r.right() + 10;
    banner_r = QRectF(x, 12, tw, th);
    pt.setPen(QPen(QColor(255, 196, 70), 1.5));
    pt.setBrush(QColor(28, 26, 18, 225));
    pt.drawRoundedRect(banner_r, th / 2, th / 2);
    pt.setPen(QColor(255, 236, 190));
    pt.drawText(banner_r, Qt::AlignCenter, banner_);
    pt.setFont(small);
  }

  std::vector<QRectF> placed;
  if (!legend_r.isNull()) placed.push_back(legend_r);
  if (!banner_r.isNull()) placed.push_back(banner_r);
  // Beside the anchor, trying right-above, right-below, left-above, left-below; a label with no
  // free spot is dropped, unless forced (selected, hovered), which takes the first spot anyway.
  auto label_near = [&](QPointF p, const QString& text, const QColor& edge, bool force, bool centred) {
    const qreal tw = fm.horizontalAdvance(text) + 10, th = fm.height() + 4;
    std::vector<QPointF> offs;
    if (centred)
      offs = {{-tw / 2, -th / 2}, {-tw / 2, -th * 1.8}, {-tw / 2, th * 0.8}};
    else
      offs = {{9, -6 - th}, {9, 6}, {-9 - tw, -6 - th}, {-9 - tw, 6}};
    QRectF chosen, first;
    for (auto& o : offs) {
      QRectF r(p + o, QSizeF(tw, th));
      r.moveLeft(std::clamp(r.left(), 2.0, std::max(2.0, width() - tw - 2)));
      r.moveTop(std::clamp(r.top(), 2.0, std::max(2.0, height() - th - 2)));
      if (first.isNull()) first = r;
      const bool clash = std::any_of(placed.begin(), placed.end(),
                                     [&](const QRectF& q) { return q.intersects(r); });
      if (!clash) {
        chosen = r;
        break;
      }
    }
    if (chosen.isNull()) {
      if (!force) return;
      chosen = first;
    }
    placed.push_back(chosen.adjusted(-2, -2, 2, 2));
    chip(chosen, edge);
    pt.setPen(QColor(240, 242, 246));
    pt.drawText(chosen, Qt::AlignCenter, text);
  };
  auto clipped = [&](const obrussa::Vec3& p) { return clip_on_ && p.z < clip_z_; };

  // Selected body or run first: its name over the middle of its box.
  const std::string sel = selected_.toStdString(), hov = hover_.toStdString();
  if (!sel.empty() && !doc_->ports.count(sel)) {
    auto it = mesh_info_.find(sel);
    if (it != mesh_info_.end() && box_ok(it->second.box)) {
      const obrussa::Aabb& b = it->second.box;
      QPointF s;
      if (project({(b.mn.x + b.mx.x) / 2, (b.mn.y + b.mx.y) / 2, (b.mn.z + b.mx.z) / 2}, &s))
        label_near(s, entity_name(*doc_, sel), to_q(kSelectCol), true, true);
    }
  }

  // Port names beside their dots, selected and hovered ones first; a crowded scene names only those.
  struct PortLabel {
    QPointF s;
    const std::string* id;
    std::array<float, 3> rgb;
    int rank;  // 0 selected, 1 hovered, 2 other
  };
  std::vector<PortLabel> labels;
  size_t n_visible = 0;
  for (auto& kv : doc_->ports) {
    if (hidden_.contains(QString::fromStdString(kv.first))) continue;
    ++n_visible;
    const obrussa::Vec3 w = obrussa::port_world_p(*doc_, kv.second);
    QPointF s;
    if (clipped(w) || !project(w, &s)) continue;
    labels.push_back({s, &kv.first, obrussa::system_rgb(kv.second.sys),
                      kv.first == sel ? 0 : kv.first == hov ? 1 : 2});
  }
  std::sort(labels.begin(), labels.end(), [](const PortLabel& a, const PortLabel& b) {
    return a.rank != b.rank ? a.rank < b.rank : *a.id < *b.id;
  });
  const bool all_names = n_visible <= 30;
  for (auto& l : labels) {
    if (l.rank == 2 && !all_names) break;
    label_near(l.s, entity_name(*doc_, *l.id), l.rank == 0 ? to_q(kSelectCol) : to_q(l.rgb.data(), 200),
               l.rank < 2, false);
  }

  // Hover: one line saying what is under the cursor, on top of everything else.
  if (!hover_.isEmpty() && rect().contains(hover_pos_)) {
    const QString text = entity_detail(*doc_, hov);
    const qreal tw = fm.horizontalAdvance(text) + 12, th = fm.height() + 6;
    QRectF r(QPointF(hover_pos_) + QPointF(16, 22), QSizeF(tw, th));
    if (r.right() > width() - 2) r.moveRight(hover_pos_.x() - 10);
    if (r.bottom() > height() - 2) r.moveBottom(hover_pos_.y() - 10);
    r.moveLeft(std::max(2.0, r.left()));
    r.moveTop(std::max(2.0, r.top()));
    chip(r, QColor(235, 238, 242, 170));
    pt.setPen(QColor(245, 246, 248));
    pt.drawText(r, Qt::AlignCenter, text);
  }
}

void Viewport::paintGL() {
#ifdef _WIN32
  using PfnSwap = BOOL(WINAPI*)(int);
  if (auto p = reinterpret_cast<PfnSwap>(wglGetProcAddress("wglSwapIntervalEXT"))) p(0);
#endif
  const qint64 ns = frame_clock_.nsecsElapsed();
  frame_clock_.restart();
  if (ns > 0) fps_ = 1e9 / static_cast<double>(ns);
  // Last frame's QPainter may leave its program, attribute arrays and textures bound; the
  // client-array draws below would read through them.
  glUseProgram(0);
  for (GLuint a = 0; a < 8; ++a) glDisableVertexAttribArray(a);
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, 0);
  ::glDisable(GL_TEXTURE_2D);
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_STENCIL_TEST);
  glDisable(GL_BLEND);
  glDepthMask(GL_TRUE);
  glDepthFunc(GL_LESS);
  glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

  syncGpu();
  const obrussa::Aabb scene = visibleBounds();
  applyCamera(scene);
  drawBackground();
  drawGrid(scene);
#if defined(GL_CLIP_PLANE0)
  if (clip_on_) ::glEnable(GL_CLIP_PLANE0);
#endif
  drawGpu();
  if (doc_) {
    ::glDisable(GL_LIGHTING);
    if (preview_.size() >= 2) {
      ::glColor3f(1.f, 0.85f, 0.2f);
      ::glBegin(GL_LINE_STRIP);
      for (auto& p : preview_) ::glVertex3d(p.x, p.y, p.z);
      ::glEnd();
    }
    static const float ghost_col[][3] = {
        {0.2f, 0.95f, 0.95f}, {0.95f, 0.4f, 0.95f}, {0.4f, 0.95f, 0.4f}};
    ::glEnable(GL_LINE_STIPPLE);
    ::glLineStipple(2, 0x00FF);
    ::glLineWidth(2.f);
    for (size_t i = 0; i < ghosts_.size(); ++i) {
      if (ghosts_[i].size() < 2) continue;
      const float* c = ghost_col[i % 3];
      ::glColor3f(c[0], c[1], c[2]);
      ::glBegin(GL_LINE_STRIP);
      for (auto& p : ghosts_[i]) ::glVertex3d(p.x, p.y, p.z);
      ::glEnd();
    }
    ::glLineWidth(1.f);
    ::glDisable(GL_LINE_STIPPLE);
    if (!preview_.empty()) {
      ::glPointSize(10.f);
      ::glBegin(GL_POINTS);
      ::glColor3f(1.f, 0.9f, 0.3f);
      for (auto& p : preview_) ::glVertex3d(p.x, p.y, p.z);
      ::glEnd();
      ::glPointSize(1.f);
    }
    drawPorts();
  }
#if defined(GL_CLIP_PLANE0)
  ::glDisable(GL_CLIP_PLANE0);
#endif
  // Blended lines and dots leave destination alpha below 1, and Qt composites this framebuffer
  // with its alpha: the window colour would show through every outline as light dashes.
  ::glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_TRUE);
  ::glClearColor(0, 0, 0, 1);
  ::glClear(GL_COLOR_BUFFER_BIT);
  ::glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  ::glDisable(GL_CULL_FACE);  // QPainter's fills are not wound for culling
  if (overlay_) drawOverlay();
}

bool Viewport::cameraRay(const QPoint& p, QVector3D* orig, QVector3D* dir) const {
  if (width() < 1 || height() < 1) return false;
  float aspect = width() / float(height());
  // Same eye and up as load_camera, or picks land beside what is drawn.
  const QVector3D cam = target_ + eye_dir(yaw_, pitch_) * dist_;
  QVector3D forward = (target_ - cam);
  if (forward.length() < 1e-6f) return false;
  forward.normalize();
  QVector3D right = QVector3D::crossProduct(forward, kUp);
  if (right.length() < 1e-6f) right = QVector3D::crossProduct(forward, QVector3D(1, 0, 0));
  right.normalize();
  QVector3D up = QVector3D::crossProduct(right, forward);
  float nx = 2.f * p.x() / float(width()) - 1.f;
  float ny = 1.f - 2.f * p.y() / float(height());
  *orig = cam;
  *dir = (forward + right * (nx * aspect * kFovTan) + up * (ny * kFovTan)).normalized();
  return true;
}

void Viewport::pickAt(const QPoint& p) {
  QVector3D o, d;
  if (doc_ && !cameraRay(p, &o, &d)) return;
  const QString hit = pickId(p);
  if (selected_ != hit) {
    selected_ = hit;
    emit selectionChanged(selected_);
    update();
  }
}

QString Viewport::pickId(const QPoint& p) const {
  QString hit;
  if (!doc_) return hit;
  QVector3D o, d;
  if (!cameraRay(p, &o, &d)) return hit;
  refreshMeshInfo();
  visibleBounds();
  float best = std::numeric_limits<float>::max(), best_wall = best, best_tray = best;
  QString wall_hit, tray_hit;
  std::unordered_set<std::string> trays;
  for (auto& kv : doc_->corridors)
    if (kv.second.prefer) trays.insert(kv.second.solid_id);
  auto is_tray = [&](const std::string& id) {
    auto it = doc_->instances.find(id);
    return it != doc_->instances.end() && (trays.count(id) || trays.count(it->second.body_id));
  };
  auto consider = [&](const std::string& id, float t) {
    const bool wall = isWall(id);
    const bool tray = !wall && is_tray(id);
    float& b = wall ? best_wall : tray ? best_tray : best;
    if (t >= 0 && t < b) {
      b = t;
      (wall ? wall_hit : tray ? tray_hit : hit) = QString::fromStdString(id);
    }
  };

  const bool want_body = obrussa::pick_allows(static_cast<obrussa::PickFilter>(filter_), obrussa::PickKind::Body);
  const bool want_seg = obrussa::pick_allows(static_cast<obrussa::PickFilter>(filter_), obrussa::PickKind::Segment);
  const bool want_port = obrussa::pick_allows(static_cast<obrussa::PickFilter>(filter_), obrussa::PickKind::Port);

  if (want_body || want_seg) {
    for (auto& kv : doc_->tess) {
      if (hidden_.contains(QString::fromStdString(kv.first))) continue;
      bool is_run = doc_->runs.count(kv.first) != 0;
      bool is_inst = doc_->instances.count(kv.first) != 0;
      if (is_run && !want_seg) continue;
      if (is_inst && !want_body) continue;
      if (!is_run && !is_inst) continue;
      auto& mesh = kv.second;
      if (mesh.xyz.size() < 9 || mesh.idx.size() < 3) continue;
      auto info = mesh_info_.find(kv.first);
      float tbox = 0;
      if (!ray_hit_aabb(o, d, info != mesh_info_.end() ? info->second.box : mesh_aabb(mesh), &tbox))
        continue;
      for (size_t i = 0; i + 2 < mesh.idx.size(); i += 3) {
        auto vtx = [&](uint32_t vi) {
          size_t o3 = size_t(vi) * 3;
          return QVector3D(mesh.xyz[o3], mesh.xyz[o3 + 1], mesh.xyz[o3 + 2]);
        };
        float t = 0;
        if (ray_hit_tri(o, d, vtx(mesh.idx[i]), vtx(mesh.idx[i + 1]), vtx(mesh.idx[i + 2]), &t))
          consider(kv.first, t);
      }
    }
  }
  if (want_port) {
    const float pr = 20.f;
    for (auto& kv : doc_->ports) {
      if (hidden_.contains(QString::fromStdString(kv.first))) continue;
      auto pw = obrussa::port_world_p(*doc_, kv.second);
      QVector3D c(float(pw.x), float(pw.y), float(pw.z));
      QVector3D oc = o - c;
      float b = QVector3D::dotProduct(oc, d);
      float disc = b * b - QVector3D::dotProduct(oc, oc) + pr * pr;
      if (disc < 0) continue;
      float t = -b - std::sqrt(disc);
      if (t < 0) t = -b + std::sqrt(disc);
      if (t >= 0) consider(kv.first, t);
    }
  }
  // A tray is drawn see-through: a run or port laid inside it (hit within the tray's own depth)
  // is what the click meant, not the tray skin in front of it.
  if (!tray_hit.isEmpty() && best_tray < best) {
    float depth = 0;
    auto info = mesh_info_.find(tray_hit.toStdString());
    if (info != mesh_info_.end() && box_ok(info->second.box)) {
      const obrussa::Aabb& b = info->second.box;
      depth = float((b.mx - b.mn).length());
    }
    const bool inside = !hit.isEmpty() && !doc_->instances.count(hit.toStdString()) &&
                        best - best_tray <= depth;
    if (!inside) hit = tray_hit;
  }
  if (hit.isEmpty()) hit = wall_hit;
  return hit;
}

QString Viewport::pickProbe(const QPoint& p) {
  pickAt(p);
  return selected_;
}

Viewport::WorldHit Viewport::hitWorld(const QPoint& p) const {
  WorldHit out;
  QVector3D o, d;
  if (!cameraRay(p, &o, &d) || !doc_) return out;
  refreshMeshInfo();
  visibleBounds();
  float best = std::numeric_limits<float>::max();
  WorldHit wall;
  float best_wall = best;
  auto consider = [&](const QString& id, float t, bool face) {
    const bool is_wall = face && isWall(id.toStdString());
    WorldHit& h = is_wall ? wall : out;
    float& b = is_wall ? best_wall : best;
    if (t >= 0 && t < b) {
      b = t;
      h.ok = true;
      h.face = face;
      h.entity = id;
      QVector3D w = o + d * t;
      h.p = {w.x(), w.y(), w.z()};
    }
  };
  for (auto& kv : doc_->tess) {
    if (hidden_.contains(QString::fromStdString(kv.first))) continue;
    auto& mesh = kv.second;
    if (mesh.xyz.size() < 9 || mesh.idx.size() < 3) continue;
    auto info = mesh_info_.find(kv.first);
    float tbox = 0;
    if (!ray_hit_aabb(o, d, info != mesh_info_.end() ? info->second.box : mesh_aabb(mesh), &tbox))
      continue;
    for (size_t i = 0; i + 2 < mesh.idx.size(); i += 3) {
      auto vtx = [&](uint32_t vi) {
        size_t o3 = size_t(vi) * 3;
        return QVector3D(mesh.xyz[o3], mesh.xyz[o3 + 1], mesh.xyz[o3 + 2]);
      };
      float t = 0;
      if (ray_hit_tri(o, d, vtx(mesh.idx[i]), vtx(mesh.idx[i + 1]), vtx(mesh.idx[i + 2]), &t))
        consider(QString::fromStdString(kv.first), t, true);
    }
  }
  for (auto& kv : doc_->ports) {
    if (hidden_.contains(QString::fromStdString(kv.first))) continue;
    auto pw = obrussa::port_world_p(*doc_, kv.second);
    QVector3D c(float(pw.x), float(pw.y), float(pw.z));
    QVector3D oc = o - c;
    float b = QVector3D::dotProduct(oc, d);
    float disc = b * b - QVector3D::dotProduct(oc, oc) + 20.f * 20.f;
    if (disc < 0) continue;
    float t = -b - std::sqrt(disc);
    if (t < 0) t = -b + std::sqrt(disc);
    if (t >= 0) consider(QString::fromStdString(kv.first), t, false);
  }
  if (!out.ok) out = wall;
  // Empty space lands on the drawn grid's plane.
  if (!out.ok && std::abs(d.z()) > 1e-6f) {
    float t = (float(floor_z_) - o.z()) / d.z();
    if (t > 0) {
      QVector3D w = o + d * t;
      out.ok = true;
      out.p = {w.x(), w.y(), w.z()};
    }
  }
  return out;
}

obrussa::Vec3 Viewport::snap(obrussa::Vec3 p, QString* entity, bool on_face) const {
  if (!doc_) return obrussa::snap_grid10(p);
  auto hidden = [this](const std::string& id) {
    return hidden_.contains(QString::fromStdString(id));
  };
  auto h = obrussa::snap_world(*doc_, p, on_face, hidden);
  if (entity && (std::strcmp(h.kind, "endpoint") == 0 || std::strcmp(h.kind, "axis") == 0))
    *entity = QString::fromStdString(h.entity);
  return h.p;
}

void Viewport::hideSelected() {
  if (selected_.isEmpty() || !doc_) return;
  hidden_.insert(selected_);
  const std::string id = selected_.toStdString();
  if (doc_->instances.count(id)) {
    for (auto& kv : doc_->ports)
      if (kv.second.instance_id == id) hidden_.insert(QString::fromStdString(kv.first));
  }
  selected_.clear();
  emit selectionChanged(selected_);
  update();
}

void Viewport::isolateSelected() {
  if (selected_.isEmpty() || !doc_) return;
  const std::string sel = selected_.toStdString();
  hidden_.clear();
  for (auto& kv : doc_->instances)
    if (kv.first != sel) hidden_.insert(QString::fromStdString(kv.first));
  for (auto& kv : doc_->runs)
    if (kv.first != sel) hidden_.insert(QString::fromStdString(kv.first));
  for (auto& kv : doc_->ports) {
    if (kv.first == sel || kv.second.instance_id == sel) continue;
    hidden_.insert(QString::fromStdString(kv.first));
  }
  update();
}

void Viewport::showAll() {
  if (hidden_.isEmpty()) return;
  hidden_.clear();
  update();
}

void Viewport::mousePressEvent(QMouseEvent* e) {
  last_ = e->pos();
  press_ = e->pos();
  dragged_ = false;
}
void Viewport::mouseMoveEvent(QMouseEvent* e) {
  if (e->buttons() == Qt::NoButton) {
    last_ = e->pos();
    hover_pos_ = e->pos();
    if (!hover_timer_->isActive()) hover_timer_->start();
    return;
  }
  auto d = e->pos() - last_;
  last_ = e->pos();
  if ((e->pos() - press_).manhattanLength() > 4) dragged_ = true;
  if (e->buttons() & Qt::LeftButton) orbit(float(d.x()), float(d.y()));
  if (e->buttons() & Qt::MiddleButton) pan(float(d.x()), float(d.y()));
}
void Viewport::mouseReleaseEvent(QMouseEvent* e) {
  if (dragged_) return;
  if (e->button() == Qt::LeftButton) pickAt(e->pos());
  auto h = hitWorld(e->pos());
  if (!h.ok && e->button() != Qt::RightButton) return;
  QString ent = h.entity;
  obrussa::Vec3 p = h.ok ? snap(h.p, &ent, h.face) : obrussa::Vec3{};
  if (h.ok && ent.isEmpty()) ent = h.entity;
  emit worldClicked(p, ent, e->button());
}
void Viewport::wheelEvent(QWheelEvent* e) { dolly(float(e->angleDelta().y())); }
