#pragma once
#include <QElapsedTimer>
#include <QOpenGLFunctions>
#include <QOpenGLWidget>
#include <QSet>
#include <QString>
#include <QVector3D>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "obrussa/document.h"

class QOpenGLShaderProgram;
class QTimer;

class Viewport : public QOpenGLWidget, protected QOpenGLFunctions {
  Q_OBJECT
 public:
  enum class Filter : int { All = 0, Body = 1, Port = 2, Segment = 3 };

  struct WorldHit {
    bool ok = false;
    bool face = false;
    obrussa::Vec3 p{};
    QString entity;
  };

  explicit Viewport(obrussa::Document* doc, QWidget* parent = nullptr);
  ~Viewport() override;
  void orbit(float dx, float dy);
  void pan(float dx, float dy);
  void dolly(float d);
  QString glInfo() const { return gl_info_; }
  QString glVendor() const { return gl_vendor_; }
  double fps() const { return fps_; }
  void setCamera(float yaw, float pitch, float dist, const QVector3D& target);
  struct Camera {
    float yaw = 0, pitch = 0, dist = 0;
    QVector3D target;
  };
  // The four setCamera takes, as they are now; --tour reads them to glide from one view to the next.
  Camera camera() const { return {yaw_, pitch_, dist_, target_}; }
  // Keeps yaw and pitch; moves target and distance so every visible mesh and port is in frame.
  void frameAll();
  // Selected body, run or port; nothing selected frames all.
  void frameSelected();
  // Per-pixel GLSL shading. False = fixed-pipeline fallback (OBRUSSA_GL_FIXED=1 or no GLSL 1.20).
  bool shaded() const { return prog_ != nullptr; }
  // Walls, bulkheads and hull sides (big vertical plates) drawn see-through, and picked only when
  // nothing behind them is hit, so shafts and compartments show what they enclose.
  void setSeeThroughWalls(bool on) {
    see_through_ = on;
    update();
  }
  bool seeThroughWalls() const { return see_through_; }
  void frameG10Grid();
  void frameDemoRoom();
  void fillOnscreenFpsTess(size_t ntri_target);
  size_t benchTriangles() const;
  // Triangles submitted by the last paint; proves read it so an empty frame cannot pass.
  size_t drawnTriangles() const { return drawn_tri_; }
  // One viewport paint + glFinish. Seconds. Swap/vsync not included.
  double benchDrawS();
  static void renderDoc(const obrussa::Document* doc, int w, int h, float yaw, float pitch, float dist,
                        const QVector3D& target, bool clip_on, double clip_z);
  QString selectedId() const { return selected_; }
  void setFilter(Filter f) {
    filter_ = f;
    update();
  }
  void setPreview(std::vector<obrussa::Vec3> pts) {
    preview_ = std::move(pts);
    update();
  }
  void setGhostPath(int idx, const std::vector<obrussa::Vec3>& pts);
  void clearGhostPaths();
  void setSection(bool on, double z) {
    clip_on_ = on;
    clip_z_ = z;
    update();
  }
  void clearSelection() {
    if (selected_.isEmpty()) return;
    selected_.clear();
    emit selectionChanged(selected_);
    update();
  }
  void setSelectedId(const QString& id) {
    if (selected_ == id) return;
    selected_ = id;
    emit selectionChanged(selected_);
    update();
  }
  void hideSelected();
  void isolateSelected();
  void showAll();
  int hiddenCount() const { return hidden_.size(); }
  // One entity, as the model tree's checkbox does it; an instance's ports keep their own state.
  void setHidden(const QString& id, bool hidden);
  bool isHidden(const QString& id) const { return hidden_.contains(id); }
  // Guidance pill across the top of the view; empty removes it.
  void setBanner(const QString& text) {
    if (banner_ == text) return;
    banner_ = text;
    update();
  }
  QString banner() const { return banner_; }
  // Entity under the cursor (same pick filter as a click), or empty.
  QString hoverId() const { return hover_; }
  WorldHit hitWorld(const QPoint& p) const;
  QString pickProbe(const QPoint& p);
  obrussa::Vec3 snap(obrussa::Vec3 p, QString* entity = nullptr, bool on_face = false) const;

 signals:
  void glReady();
  void selectionChanged(const QString& id);
  void hoverChanged(const QString& id);
  void worldClicked(obrussa::Vec3 p, const QString& entity, Qt::MouseButton button);

 protected:
  void initializeGL() override;
  void resizeGL(int w, int h) override;
  void paintGL() override;
  void mousePressEvent(QMouseEvent* e) override;
  void mouseMoveEvent(QMouseEvent* e) override;
  void mouseReleaseEvent(QMouseEvent* e) override;
  void wheelEvent(QWheelEvent* e) override;
  void leaveEvent(QEvent* e) override;

 private:
  // Display-only cache per tess key, rebuilt when the mesh's sizes or sampled vertices change.
  struct MeshInfo {
    uint64_t sig = 0;
    uint64_t gen = 0;
    obrussa::Aabb box;
    std::vector<float> edges;  // GL_LINES pairs, world xyz: creases and open borders
  };

  bool cameraRay(const QPoint& p, QVector3D* orig, QVector3D* dir) const;
  QString pickId(const QPoint& p) const;
  void pickAt(const QPoint& p);
  void updateHover();
  // World point → widget pixels through the last frame's matrices; false behind the eye.
  bool project(const obrussa::Vec3& p, QPointF* out) const;
  uint64_t refreshMeshInfo() const;
  obrussa::Aabb visibleBounds() const;
  void fitBox(const obrussa::Aabb& b);
  void syncGpu();
  void releaseGpu();
  void applyCamera(const obrussa::Aabb& scene);
  void drawBackground();
  void drawGrid(const obrussa::Aabb& scene);
  bool isWall(const std::string& key) const;
  void drawGpu();
  void drawPorts();
  void drawOverlay();

  obrussa::Document* doc_ = nullptr;
  QString gl_info_;
  QString gl_vendor_;
  double fps_ = 0;
  QString selected_;
  Filter filter_ = Filter::All;
  float yaw_ = 0.6f, pitch_ = 0.4f, dist_ = 1800.f;
  QVector3D target_{500, 0, 0};
  QElapsedTimer frame_clock_;
  QPoint last_;
  QPoint press_;
  bool dragged_ = false;
  std::vector<obrussa::Vec3> preview_;
  std::vector<std::vector<obrussa::Vec3>> ghosts_;
  bool clip_on_ = false;
  double clip_z_ = 0;
  QSet<QString> hidden_;
  unsigned vbo_ = 0, ibo_ = 0, nbo_ = 0, lbo_ = 0;
  uint64_t gpu_sig_ = 0;
  obrussa::TessMesh bench_mesh_;
  size_t drawn_tri_ = 0;
  QOpenGLShaderProgram* prog_ = nullptr;
  int u_up_ = -1, u_shiny_ = -1;
  bool overlay_ = true;
  mutable std::unordered_map<std::string, MeshInfo> mesh_info_;
  mutable uint64_t info_gen_ = 0;
  mutable MeshInfo bench_info_;
  mutable double floor_z_ = 0;  // grid plane and hitWorld's empty-space floor
  mutable double scene_ext_ = 0;  // longest side of visibleBounds; walls are judged against it
  bool see_through_ = true;
  QString hover_;
  QPoint hover_pos_;
  QTimer* hover_timer_ = nullptr;
  QString banner_;
  double mv_[16] = {};  // last frame's GL matrices, column-major
  double pj_[16] = {};
  // What the last frame drew, for the legend.
  bool drew_prefer_ = false, drew_forbid_ = false, drew_wall_ = false;
  struct DrawChunk {
    std::string entity;  // tess key: instance or run id
    int first = 0;
    int count = 0;
    int edge_first = 0;  // vertices in lbo_
    int edge_count = 0;
    float color[3] = {0.7f, 0.7f, 0.7f};  // kernel tint; runs carry their system color
  };
  std::vector<DrawChunk> chunks_;
};
