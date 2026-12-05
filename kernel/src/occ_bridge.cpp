#include "obrussa/occ_bridge.h"
#include "obrussa/geom.h"
#include "obrussa/occupancy.h"
#include "obrussa/ulid.h"

#ifdef OBRUSSA_HAS_OCCT
#include "obrussa/demo_ui.h"
#include <Bnd_Box.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepBndLib.hxx>
#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepBuilderAPI_MakeVertex.hxx>
#include <BRepBuilderAPI_MakeWire.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <BRepBuilderAPI_TransitionMode.hxx>
#include <BRepClass3d_SolidClassifier.hxx>
#include <BRepExtrema_DistShapeShape.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRepOffsetAPI_MakePipe.hxx>
#include <BRepOffsetAPI_MakePipeShell.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <BRepTools.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <BinTools.hxx>
#include <Bnd_Box.hxx>
#include <GeomAbs_SurfaceType.hxx>
#include <GC_MakeArcOfCircle.hxx>
#include <Geom_TrimmedCurve.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <Poly_Triangulation.hxx>
#include <Message.hxx>
#include <Message_Messenger.hxx>
#include <Message_Printer.hxx>
#include <Quantity_Color.hxx>
#include <STEPCAFControl_Reader.hxx>
#include <STEPCAFControl_Writer.hxx>
#include <STEPControl_Reader.hxx>
#include <STEPControl_Writer.hxx>
#include <TCollection_AsciiString.hxx>
#include <TCollection_ExtendedString.hxx>
#include <TDataStd_Name.hxx>
#include <TDF_Label.hxx>
#include <TDocStd_Document.hxx>
#include <XCAFApp_Application.hxx>
#include <XCAFDoc_ColorTool.hxx>
#include <XCAFDoc_DocumentTool.hxx>
#include <XCAFDoc_ShapeTool.hxx>
#include <XCAFPrs_DocumentExplorer.hxx>
#include <TopAbs.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopTools_FormatVersion.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Wire.hxx>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <gp_Ax2.hxx>
#include <gp_Circ.hxx>
#include <gp_Cylinder.hxx>
#include <gp_Pln.hxx>
#include <gp_Dir.hxx>
#include <gp_Pnt.hxx>
#include <gp_Trsf.hxx>
#include <cstring>
#include <sstream>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <cstdlib>
#include <windows.h>
#endif
#include <filesystem>
#endif

#include <cstring>

namespace obrussa {

double g_extrema_timeout_s = 8.0;
double extrema_timeout_s() { return g_extrema_timeout_s; }
void set_extrema_timeout_s(double s) { g_extrema_timeout_s = s; }

#ifdef OBRUSSA_HAS_OCCT
namespace {

bool occt_res_dir_ok(const std::string& r) {
  if (r.empty()) return false;
  std::error_code ec;
  return std::filesystem::is_directory(std::filesystem::path(r) / "XSTEPResource", ec);
}

void apply_csf(const std::string& r) {
#ifdef _WIN32
  _putenv_s("CSF_STEPDefaults", (r + "/XSTEPResource").c_str());
  _putenv_s("CSF_IGESDefaults", (r + "/XSTEPResource").c_str());
  _putenv_s("CSF_XSMessage", (r + "/XSMessage").c_str());
  _putenv_s("CSF_SHMessage", (r + "/SHMessage").c_str());
  _putenv_s("CSF_StandardDefaults", (r + "/StdResource").c_str());
  _putenv_s("CSF_PluginDefaults", (r + "/StdResource").c_str());
#endif
}

std::string resolve_occt_resources() {
  static std::string cached;
  static bool once = false;
  if (once) return cached;
  once = true;
  if (const char* e = std::getenv("OBRUSSA_OCCT_RESOURCES"); e && occt_res_dir_ok(e)) {
    cached = e;
  }
#ifdef _WIN32
  if (cached.empty()) {
    wchar_t buf[MAX_PATH];
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
      const std::string r = (std::filesystem::path(buf).parent_path() / "resources").string();
      if (occt_res_dir_ok(r)) cached = r;
    }
  }
#endif
#ifdef OBRUSSA_OCCT_RESOURCES
  if (cached.empty() && occt_res_dir_ok(OBRUSSA_OCCT_RESOURCES)) cached = OBRUSSA_OCCT_RESOURCES;
#endif
  if (!cached.empty()) apply_csf(cached);
  return cached;
}

void ensure_occt_env() {
  (void)resolve_occt_resources();
  // XCAF transfer logs several Info lines per part to stdout. The UI never drains the kernel's
  // stdout pipe, so a chatty import could fill it and stall the kernel mid-call.
  static bool quiet = false;
  if (quiet) return;
  quiet = true;
  for (auto& p : Message::DefaultMessenger()->ChangePrinters())
    if (!p.IsNull()) p->SetTraceLevel(Message_Warning);
}

void collect_shapes(const TopoDS_Shape& s, std::vector<TopoDS_Shape>* out) {
  auto t = s.ShapeType();
  if (t == TopAbs_COMPOUND || t == TopAbs_COMPSOLID) {
    for (TopoDS_Iterator it(s); it.More(); it.Next()) collect_shapes(it.Value(), out);
    if (out->empty()) out->push_back(s);
    return;
  }
  out->push_back(s);
}

std::string shape_to_brep(const TopoDS_Shape& shape) {
  std::ostringstream os;
  BRepTools::Write(shape, os, false, false, TopTools_FormatVersion_CURRENT);
  return os.str();
}

std::string shape_to_brep_bin(const TopoDS_Shape& shape) {
  std::ostringstream os(std::ios::binary);
  os.put('\x02');
  BinTools::Write(shape, os, false, false, BinTools_FormatVersion_CURRENT);
  return os.str();
}

std::unordered_map<std::string, TopoDS_Shape> g_live;

bool live_blob(const std::string& blob) {
  return blob.size() > 1 && static_cast<unsigned char>(blob[0]) == 1;
}

TopoDS_Shape brep_to_shape(const std::string& blob) {
  if (live_blob(blob)) {
    auto it = g_live.find(blob.substr(1));
    return it == g_live.end() ? TopoDS_Shape() : it->second;
  }
  TopoDS_Shape s;
  if (blob.size() > 1 && static_cast<unsigned char>(blob[0]) == 2) {
    std::istringstream is(blob.substr(1), std::ios::binary);
    BinTools::Read(s, is);
    return s;
  }
  BRep_Builder b;
  std::istringstream is(blob);
  BRepTools::Read(s, is, b);
  return s;
}

TessMesh apply_trsf(const TessMesh& m, const gp_Trsf& tr) {
  if (tr.Form() == gp_Identity) return m;
  TessMesh o = m;
  for (size_t i = 0; i + 2 < o.xyz.size(); i += 3) {
    gp_Pnt p(o.xyz[i], o.xyz[i + 1], o.xyz[i + 2]);
    p.Transform(tr);
    o.xyz[i] = static_cast<float>(p.X());
    o.xyz[i + 1] = static_cast<float>(p.Y());
    o.xyz[i + 2] = static_cast<float>(p.Z());
  }
  return o;
}

TessMesh tess_shape(const TopoDS_Shape& shape, const Xform& xf, double deflection_mm) {
  BRepMesh_IncrementalMesh mesher(shape, deflection_mm, false, kTessAngleRad, true);
  (void)mesher;
  TessMesh out;
  for (TopExp_Explorer ex(shape, TopAbs_FACE); ex.More(); ex.Next()) {
    TopoDS_Face face = TopoDS::Face(ex.Current());
    TopLoc_Location loc;
    Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(face, loc);
    if (tri.IsNull()) continue;
    const auto v0 = static_cast<uint32_t>(out.xyz.size() / 3);
    const gp_Trsf tr = loc.Transformation();
    const bool rev = face.Orientation() == TopAbs_REVERSED;
    for (int i = 1; i <= tri->NbNodes(); ++i) {
      gp_Pnt p = tri->Node(i);
      p.Transform(tr);
      Vec3 w = xf.apply(Vec3{p.X(), p.Y(), p.Z()});
      out.xyz.push_back(static_cast<float>(w.x));
      out.xyz.push_back(static_cast<float>(w.y));
      out.xyz.push_back(static_cast<float>(w.z));
    }
    for (int i = 1; i <= tri->NbTriangles(); ++i) {
      int n1, n2, n3;
      tri->Triangle(i).Get(n1, n2, n3);
      if (rev) std::swap(n2, n3);
      out.idx.push_back(v0 + static_cast<uint32_t>(n1 - 1));
      out.idx.push_back(v0 + static_cast<uint32_t>(n2 - 1));
      out.idx.push_back(v0 + static_cast<uint32_t>(n3 - 1));
    }
  }
  return out;
}

TessMesh tess_located(const TopoDS_Shape& shape, double defl,
                      std::unordered_map<const void*, TessMesh>* proto) {
  const void* key = shape.TShape().get();
  TopLoc_Location loc = shape.Location();
  auto it = proto->find(key);
  if (it == proto->end()) {
    TopoDS_Shape bare = shape;
    bare.Location(TopLoc_Location());
    it = proto->emplace(key, tess_shape(bare, {}, defl)).first;
  }
  return loc.IsIdentity() ? it->second : apply_trsf(it->second, loc.Transformation());
}

struct ExtremaHit {
  bool timed_out = false;
  bool done = false;
  bool inner = false;
  int nsol = 0;
  double value = 0;
};

ExtremaHit extrema_hit(const TopoDS_Shape& a, const TopoDS_Shape& b) {
  ExtremaHit h;
  if (g_extrema_timeout_s <= 0) {
    h.timed_out = true;
    return h;
  }
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  BRepExtrema_DistShapeShape ds(a, b);
  if (std::chrono::duration<double>(Clock::now() - t0).count() > g_extrema_timeout_s) {
    h.timed_out = true;
    return h;
  }
  h.done = ds.IsDone();
  if (!h.done) return h;
  h.inner = ds.InnerSolution();
  h.nsol = ds.NbSolution();
  if (h.nsol >= 1) h.value = ds.Value();
  return h;
}

struct IngestAcc {
  double bbox = 0, brep = 0, tess = 0;
};

double now_s() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

bool ingest_shape(Document* d, const TopoDS_Shape& shape, double defl, ImportResult* r,
                  IngestAcc* acc, std::unordered_map<const void*, TessMesh>* proto,
                  const std::string& name = {}, const float* color = nullptr) {
  if (shape.IsNull()) {
    r->fails.push_back({"", "EMPTY_SHAPE", "null shape"});
    return false;
  }
  SolidBody b;
  b.id = make_ulid();
  b.origin = BodyOrigin::imported;
  b.occ_shape_id = b.id;
  double t0 = now_s();
  Bnd_Box bnd;
  BRepBndLib::Add(shape, bnd);
  if (bnd.IsVoid()) {
    r->fails.push_back({b.id, "EMPTY_SHAPE", "void bbox"});
    return false;
  }
  double xmin, ymin, zmin, xmax, ymax, zmax;
  bnd.Get(xmin, ymin, zmin, xmax, ymax, zmax);
  b.box_size = {xmax - xmin, ymax - ymin, zmax - zmin};
  Instance inst;
  inst.id = make_ulid();
  inst.body_id = b.id;
  inst.xform.t = {(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5};
  inst.name = clean_name(name);
  if (color) {
    inst.has_color = true;
    inst.color = {color[0], color[1], color[2]};
  }
  for (TopExp_Explorer ex(shape, TopAbs_FACE); ex.More(); ex.Next()) ++r->n_face;
  acc->bbox += now_s() - t0;
  t0 = now_s();
  // NOTE: keep TopoDS live; ASCII Write was 1.4s of the 15.8s 50k import. Persist on Save.
  g_live[b.id] = shape;
  d->brep[b.id] = std::string(1, '\x01') + b.id;
  acc->brep += now_s() - t0;
  t0 = now_s();
  TessMesh mesh = tess_located(shape, defl, proto);
  acc->tess += now_s() - t0;
  mesh.entity_id = inst.id;
  if (inst.has_color) mesh.color = inst.color;
  d->bodies[b.id] = b;
  d->instances[inst.id] = inst;
  d->tess[inst.id] = std::move(mesh);
  r->body_ids.push_back(b.id);
  r->instance_ids.push_back(inst.id);
  return true;
}

// UTF-8 name of an XCAF label. OCCT fills unnamed products with its translator banner and
// auto-names bare shapes by type ("SOLID"); neither says what the part is.
std::string xcaf_label_name(const TDF_Label& l) {
  occ::handle<TDataStd_Name> attr;
  if (l.IsNull() || !l.FindAttribute(TDataStd_Name::GetID(), attr)) return {};
  std::string s = TCollection_AsciiString(attr->Get()).ToCString();
  if (s.rfind("Open CASCADE STEP translator", 0) == 0) return {};
  for (const char* type : {"COMPOUND", "COMPSOLID", "SOLID", "SHELL", "FACE", "WIRE", "EDGE",
                           "VERTEX", "SHAPE"})
    if (s == type) return {};
  return clean_name(s);
}

std::string persist_live(const std::string& blob) {
  if (!live_blob(blob)) return blob;
  auto it = g_live.find(blob.substr(1));
  if (it == g_live.end()) return blob;
  return shape_to_brep_bin(it->second);
}

gp_Pnt pnt(Vec3 v) { return gp_Pnt(v.x, v.y, v.z); }

bool xform_identity(const Xform& xf) {
  if (xf.t.length2() > 1e-18) return false;
  const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int i = 0; i < 9; ++i)
    if (std::abs(xf.r[i] - I[i]) > 1e-12) return false;
  return true;
}

TopoDS_Shape xf_shape(const TopoDS_Shape& s, const Xform& xf) {
  if (s.IsNull() || xform_identity(xf)) return s;
  gp_Trsf t;
  t.SetValues(xf.r[0], xf.r[1], xf.r[2], xf.t.x, xf.r[3], xf.r[4], xf.r[5], xf.t.y, xf.r[6],
              xf.r[7], xf.r[8], xf.t.z);
  return s.Moved(TopLoc_Location(t));
}

TopoDS_Shape body_world_shape(const Document& d, const Instance& inst) {
  auto it = d.brep.find(inst.body_id);
  if (it == d.brep.end() || it->second.empty()) return {};
  TopoDS_Shape sh = brep_to_shape(it->second);
  if (sh.IsNull()) return {};
  auto b = d.bodies.find(inst.body_id);
  if (b == d.bodies.end()) return xf_shape(sh, inst.xform);
  return xf_shape(sh, body_shape_xform(b->second, inst.xform));
}

TopoDS_Wire circle_profile(Vec3 o, Vec3 dir, double r) {
  Vec3 u = dir.normalized();
  if (u.length2() < 1e-12) u = {0, 0, 1};
  gp_Ax2 ax(pnt(o), gp_Dir(u.x, u.y, u.z));
  BRepBuilderAPI_MakeEdge e(gp_Circ(ax, r));
  TopoDS_Wire w = BRepBuilderAPI_MakeWire(e.Edge()).Wire();
  w.Closed(true);
  return w;
}

TopoDS_Edge line_edge(Vec3 a, Vec3 b) {
  BRepBuilderAPI_MakeEdge e(pnt(a), pnt(b));
  return e.IsDone() ? e.Edge() : TopoDS_Edge();
}

TopoDS_Edge arc_edge(const Segment& s) {
  Vec3 c = s.arc_center;
  if (s.radius <= 0 || (s.b - s.a).length2() < 1e-12) return line_edge(s.a, s.b);
  if ((c - s.a).length2() < 1e-12) return line_edge(s.a, s.b);
  Vec3 ca = (s.a - c), cb = (s.b - c);
  Vec3 mid_d = ca.normalized() + cb.normalized();
  if (mid_d.length2() < 1e-12) {
    Vec3 n = ca.cross(cb);
    if (n.length2() < 1e-12) n = ca.cross(Vec3{0, 0, 1});
    if (n.length2() < 1e-12) n = ca.cross(Vec3{1, 0, 0});
    mid_d = n.cross(ca);
  }
  Vec3 mid = c + mid_d.normalized() * s.radius;
  GC_MakeArcOfCircle mk(pnt(s.a), pnt(mid), pnt(s.b));
  if (!mk.IsDone()) return line_edge(s.a, s.b);
  BRepBuilderAPI_MakeEdge e(mk.Value());
  return e.IsDone() ? e.Edge() : line_edge(s.a, s.b);
}

TopoDS_Wire spine_of(const std::vector<Segment>& segs) {
  std::vector<TopoDS_Edge> edges;
  for (auto& s : segs) {
    if ((s.b - s.a).length2() < 1e-12) continue;
    TopoDS_Edge e = (s.kind == SegmentKind::arc && s.radius > 0) ? arc_edge(s) : line_edge(s.a, s.b);
    if (!e.IsNull()) edges.push_back(e);
  }
  if (edges.empty()) return {};
  BRepBuilderAPI_MakeWire mk(edges.front());
  for (size_t i = 1; i < edges.size(); ++i) mk.Add(edges[i]);
  if (!mk.IsDone()) return {};
  return mk.Wire();
}

// Elbow corner → circular arc so MakePipeShell of a round profile is a torus sector.
std::vector<Segment> fillet_elbow_spine(const std::vector<Segment>& segs) {
  if (segs.size() < 2) return segs;
  std::vector<Segment> out;
  out.reserve(segs.size() + 4);
  for (size_t i = 0; i < segs.size(); ++i) {
    if (i == 0 || segs[i].kind != SegmentKind::elbow) {
      Segment s = segs[i];
      if (s.kind == SegmentKind::elbow) s.kind = SegmentKind::line;
      out.push_back(s);
      continue;
    }
    if (out.empty()) {
      out.push_back(segs[i]);
      continue;
    }
    Segment& prev = out.back();
    Vec3 u = prev.b - prev.a;
    Vec3 v = segs[i].b - segs[i].a;
    double lu = u.length(), lv = v.length();
    if (lu < 1e-9 || lv < 1e-9) {
      out.push_back(segs[i]);
      continue;
    }
    u = u / lu;
    v = v / lv;
    double ang = std::acos(clampd(u.dot(v), -1, 1));
    if (ang < 0.05) {
      Segment s = segs[i];
      s.kind = SegmentKind::line;
      out.push_back(s);
      continue;
    }
    double R = segs[i].radius > 1 ? segs[i].radius : 30;
    double trim = R * std::tan(ang * 0.5);
    if (trim > lu * 0.45 || trim > lv * 0.45) {
      trim = std::min(lu, lv) * 0.45;
      double t = std::tan(ang * 0.5);
      R = t > 1e-9 ? trim / t : R;
    }
    if (R < 1e-3) {
      Segment s = segs[i];
      s.kind = SegmentKind::line;
      out.push_back(s);
      continue;
    }
    Vec3 corner = segs[i].a;
    Vec3 a = corner - u * trim;
    Vec3 b = corner + v * trim;
    prev.b = a;
    Segment arc;
    arc.kind = SegmentKind::arc;
    arc.a = a;
    arc.b = b;
    arc.radius = R;
    arc.arc_center = fillet_arc_center(corner, u, v, R);
    out.push_back(arc);
    Segment rest = segs[i];
    rest.kind = SegmentKind::line;
    rest.a = b;
    rest.radius = 0;
    rest.elbow_deg = 0;
    out.push_back(rest);
  }
  return out;
}

bool write_shape_step(const TopoDS_Shape& sh, const std::string& path, std::string* err) {
  STEPControl_Writer w;
  if (w.Transfer(sh, STEPControl_AsIs) != IFSelect_RetDone) {
    if (err) *err = "STEP transfer failed";
    return false;
  }
  if (w.Write(path.c_str()) != IFSelect_RetDone) {
    if (err) *err = "STEP write failed";
    return false;
  }
  return true;
}

TopoDS_Shape cut_through_x(const TopoDS_Shape& box, double y, double z, double r, double x0,
                           double h) {
  gp_Ax2 ax(gp_Pnt(x0, y, z), gp_Dir(1, 0, 0));
  BRepAlgoAPI_Cut cut(box, BRepPrimAPI_MakeCylinder(ax, r, h).Shape());
  cut.Build();
  if (cut.IsDone() && !cut.Shape().IsNull()) return cut.Shape();
  return {};
}

TopoDS_Shape try_pipe_shell(const TopoDS_Wire& spine, const TopoDS_Wire& profile,
                            BRepBuilderAPI_TransitionMode mode) {
  BRepOffsetAPI_MakePipeShell mk(spine);
  mk.SetMode(false);
  mk.SetTransitionMode(mode);
  mk.Add(profile, false, true);
  if (!mk.IsReady()) return {};
  mk.Build();
  if (!mk.IsDone()) return {};
  if (!mk.MakeSolid()) return {};
  TopoDS_Shape sh = mk.Shape();
  return sh.IsNull() ? TopoDS_Shape() : sh;
}

enum class DemoRole { structure, equipment, electrical, tank, wheel, furniture, duct,
                      hardware, glass };

// sRGB. Muted on purpose: saturated hues belong to the eight system colours of runs and ports.
std::array<double, 3> demo_role_rgb(DemoRole r) {
  switch (r) {
    case DemoRole::structure: return {0.76, 0.77, 0.79};
    case DemoRole::equipment: return {0.45, 0.54, 0.63};
    case DemoRole::electrical: return {0.33, 0.37, 0.43};
    case DemoRole::tank: return {0.64, 0.58, 0.48};
    case DemoRole::wheel: return {0.11, 0.11, 0.12};
    case DemoRole::furniture: return {0.68, 0.56, 0.42};
    case DemoRole::duct: return {0.58, 0.64, 0.68};
    case DemoRole::hardware: return {0.82, 0.83, 0.85};  // stainless furniture: levers, bolts, louvres
    case DemoRole::glass: return {0.60, 0.71, 0.78};     // vision panels, gauge glass
  }
  return {0.7, 0.7, 0.72};
}

struct DemoBuild {
  struct Part {
    TopoDS_Shape shape;
    std::string name;
    DemoRole role;
  };
  BRep_Builder bb;
  TopoDS_Compound c;
  // UI scene: upright wheels and a named XCAF STEP. The corpus (ui=false) keeps its geometry.
  bool ui = false;
  // A house door is a wooden leaf; a bulkhead door is painted steel. hull() sets which.
  DemoRole door_leaf = DemoRole::equipment;
  std::vector<Part> parts;
  std::string name;
  DemoRole role = DemoRole::structure;
  double ax0 = 1e9, ay0 = 1e9, az0 = 1e9, ax1 = -1e9, ay1 = -1e9, az1 = -1e9;
  DemoBuild() { bb.MakeCompound(c); }
  // Names every following primitive until the next as(); repeated names are numbered on write.
  DemoBuild& as(std::string n, DemoRole r = DemoRole::equipment) {
    name = std::move(n);
    role = r;
    return *this;
  }
  void add(const TopoDS_Shape& s) {
    bb.Add(c, s);
    parts.push_back({s, name, role});
  }
  void grow(double x0, double y0, double z0, double x1, double y1, double z1) {
    ax0 = std::min(ax0, std::min(x0, x1));
    ay0 = std::min(ay0, std::min(y0, y1));
    az0 = std::min(az0, std::min(z0, z1));
    ax1 = std::max(ax1, std::max(x0, x1));
    ay1 = std::max(ay1, std::max(y0, y1));
    az1 = std::max(az1, std::max(z0, z1));
  }
  void box(double x0, double y0, double z0, double x1, double y1, double z1) {
    if (blocked(x0, y0, z0, x1, y1, z1)) return;
    grow(x0, y0, z0, x1, y1, z1);
    add(BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape());
  }
  // Same keep-out as box(); the sink bowl is a cut, not a printed rectangle.
  void cut_rect(double x0, double y0, double z0, double x1, double y1, double z1, double cx0,
                double cy0, double cz0, double cx1, double cy1, double cz1) {
    if (blocked(x0, y0, z0, x1, y1, z1)) return;
    TopoDS_Shape sh = BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape();
    BRepAlgoAPI_Cut cut(sh, BRepPrimAPI_MakeBox(gp_Pnt(cx0, cy0, cz0), gp_Pnt(cx1, cy1, cz1)).Shape());
    cut.Build();
    if (cut.IsDone() && !cut.Shape().IsNull()) sh = cut.Shape();
    grow(x0, y0, z0, x1, y1, z1);
    add(sh);
  }
  void cyl_z(double x, double y, double z, double r, double h) {
    if (blocked(x - r, y - r, z, x + r, y + r, z + h)) return;
    grow(x - r, y - r, z, x + r, y + r, z + h);
    gp_Ax2 ax(gp_Pnt(x, y, z), gp_Dir(0, 0, 1));
    add(BRepPrimAPI_MakeCylinder(ax, r, h).Shape());
  }
  void cyl_x(double x, double y, double z, double r, double h) {
    if (blocked(x, y - r, z - r, x + h, y + r, z + r)) return;
    grow(x, y - r, z - r, x + h, y + r, z + r);
    gp_Ax2 ax(gp_Pnt(x, y, z), gp_Dir(1, 0, 0));
    add(BRepPrimAPI_MakeCylinder(ax, r, h).Shape());
  }
  void cyl_y(double x, double y, double z, double r, double h) {
    if (blocked(x - r, y, z - r, x + r, y + h, z + r)) return;
    grow(x - r, y, z - r, x + r, y + h, z + r);
    gp_Ax2 ax(gp_Pnt(x, y, z), gp_Dir(0, 1, 0));
    add(BRepPrimAPI_MakeCylinder(ax, r, h).Shape());
  }
  void row_x(double x0, double y0, double z0, double sx, double sy, double sz, double pitch, int n) {
    for (int i = 0; i < n; ++i)
      box(x0 + i * pitch, y0, z0, x0 + i * pitch + sx, y0 + sy, z0 + sz);
  }
  // A door: frame, stiles and rails, glazing, lever, hinges, kick plate. What "Door" means
  // when you look at it, rather than a rectangle missing from a plate. along_x: the wall runs
  // along X and is thin in Y; u is the wall's long axis, n its thickness.
  void doorway(bool along_x, double c, double n0, double n1, double w, double h, double sill,
               bool glazed) {
    // (u, v, n) -> world. v is always up.
    auto mk = [&](double ua, double va, double na, double ub, double vb, double nb) {
      if (along_x)
        box(ua, na, va, ub, nb, vb);
      else
        box(na, ua, va, nb, ub, vb);
    };
    const double a = c - w * 0.5, e = c + w * 0.5, top = sill + h;
    const double fr = 58;   // frame reveal across the opening
    const double pr = 20;   // frame proud of the wall, both faces
    const double lt = (n0 + n1) * 0.5, lh = 22;  // leaf mid-plane, half thickness
    as(glazed ? "Window frame" : "Door frame", DemoRole::structure);
    mk(a - fr, sill, n0 - pr, a, top + fr, n1 + pr);
    mk(e, sill, n0 - pr, e + fr, top + fr, n1 + pr);
    mk(a - fr, top, n0 - pr, e + fr, top + fr, n1 + pr);
    if (glazed) {
      as("Window mullion", DemoRole::structure);
      mk(c - 24, sill, lt - 24, c + 24, top, lt + 24);
      as("Window glass", DemoRole::glass);
      mk(a + 8, sill + 8, lt - 7, c - 24, top - 8, lt + 7);
      mk(c + 24, sill + 8, lt - 7, e - 8, top - 8, lt + 7);
      as("Window sill", DemoRole::structure);
      mk(a - fr, sill - 46, n0 - 76, e + fr, sill, n1 + 24);
      return;
    }
    // Stiles and rails around the vision panel: a flush slab reads as a filled hole, and the
    // rails are what tell you which way the leaf swings.
    const double st = 88;
    const double g0 = sill + h * 0.47, g1 = top - 128;
    as("Door leaf", door_leaf);
    mk(a + 6, sill + 12, lt - lh, a + 6 + st, top - 6, lt + lh);
    mk(e - 6 - st, sill + 12, lt - lh, e - 6, top - 6, lt + lh);
    mk(a + 6, g1, lt - lh, e - 6, top - 6, lt + lh);
    mk(a + 6, sill + 12, lt - lh, e - 6, g0, lt + lh);
    as("Door glass", DemoRole::glass);
    mk(a + 6 + st, g0, lt - 7, e - 6 - st, g1, lt + 7);
    as("Kick plate", DemoRole::hardware);
    mk(a + 6 + st, sill + 30, lt - lh - 4, e - 6 - st, sill + 260, lt - lh);
    // Lever on the lock stile, both faces, with the rose under it.
    as("Handle", DemoRole::hardware);
    const double hu = e - 6 - st * 0.5, hv = sill + 1020;
    mk(hu - 32, hv - 32, lt - lh - 14, hu + 32, hv + 32, lt - lh);
    mk(hu - 128, hv - 12, lt - lh - 40, hu + 18, hv + 12, lt - lh - 16);
    mk(hu - 32, hv - 32, lt + lh, hu + 32, hv + 32, lt + lh + 14);
    mk(hu - 128, hv - 12, lt + lh + 16, hu + 18, hv + 12, lt + lh + 40);
    as("Hinge", DemoRole::hardware);
    for (int i = 0; i < 3; ++i) {
      const double v = sill + 200 + (h - 400) * i * 0.5;
      mk(a - 10, v - 58, lt - lh - 7, a + 46, v + 58, lt + lh + 7);
    }
  }

  // A wall with the openings a room actually has, and the joinery that fills them. The corpus
  // never sees one: ui=false leaves the plain plate every G11 baseline was measured against.
  struct Opening {
    double c, w, h, sill;
    bool glazed;
  };
  void wall(bool along_x, double u0, double u1, double n0, double n1, double z1,
            std::initializer_list<Opening> ops) {
    if (!ui || ops.size() == 0) {
      if (along_x)
        box(u0, n0, 0, u1, n1, z1);
      else
        box(n0, u0, 0, n1, u1, z1);
      return;
    }
    const gp_Pnt lo = along_x ? gp_Pnt(u0, n0, 0) : gp_Pnt(n0, u0, 0);
    const gp_Pnt hi = along_x ? gp_Pnt(u1, n1, z1) : gp_Pnt(n1, u1, z1);
    TopoDS_Shape sh = BRepPrimAPI_MakeBox(lo, hi).Shape();
    for (const Opening& o : ops) {
      const gp_Pnt ca = along_x ? gp_Pnt(o.c - o.w * 0.5, n0 - 10, o.sill)
                                : gp_Pnt(n0 - 10, o.c - o.w * 0.5, o.sill);
      const gp_Pnt cb = along_x ? gp_Pnt(o.c + o.w * 0.5, n1 + 10, o.sill + o.h)
                                : gp_Pnt(n1 + 10, o.c + o.w * 0.5, o.sill + o.h);
      BRepAlgoAPI_Cut cut(sh, BRepPrimAPI_MakeBox(ca, cb).Shape());
      cut.Build();
      if (cut.IsDone() && !cut.Shape().IsNull()) sh = cut.Shape();
    }
    grow(lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z());
    add(sh);
    const std::string wn = name;
    const DemoRole wr = role;
    for (const Opening& o : ops) doorway(along_x, o.c, n0, n1, o.w, o.h, o.sill, o.glazed);
    as(wn, wr);
  }

  void hull(double x0, double x1, double y1, double z1, double w, bool building = false) {
    const DemoRole s = DemoRole::structure;
    const double L = x1 - x0;
    door_leaf = building ? DemoRole::furniture : DemoRole::equipment;
    as(building ? "Floor slab" : "Bottom plating", s).box(x0, 0, 0, x1, y1, w);
    // The way in. A building opens on its long wall and is glazed opposite; a hull is plating,
    // so its door goes in the end bulkhead where a watertight door actually sits.
    as(building ? "South wall" : "Port side shell", s);
    if (building)
      wall(true, x0, x1, 0, w, z1, {{x0 + L * 0.5, 1000, 2100, w, false}});
    else
      wall(true, x0, x1, 0, w, z1, {});
    as(building ? "North wall" : "Starboard side shell", s);
    if (building)
      wall(true, x0, x1, y1 - w, y1, z1,
           {{x0 + L * 0.28, 1300, 1100, 1000, true}, {x0 + L * 0.72, 1300, 1100, 1000, true}});
    else
      wall(true, x0, x1, y1 - w, y1, z1, {});
    as(building ? "East wall" : "Forward end bulkhead", s);
    if (building)
      wall(false, 0, y1, x1 - w, x1, z1, {});
    else
      wall(false, 0, y1, x1 - w, x1, z1, {{y1 * 0.5, 800, 1800, w, false}});
    as(building ? "Column" : "Aft pillar", s).box(x0, 0, 0, x0 + w, w, z1);
    box(x0, y1 - w, 0, x0 + w, y1, z1);
  }
  // Corpus: the flat disc it always had. UI: a tyre standing on its Y axle outside the body.
  void wheel(const char* n, double x, double y, double z, double r, double h, double ui_y,
             double ui_hub_z) {
    as(n, DemoRole::wheel);
    if (!ui)
      cyl_z(x, y, z, r, h);
    else
      cyl_y(x, ui_y - h * 0.5, ui_hub_z, r, h);
  }

  // ------------------------------ detail ------------------------------
  // A door is not a slab: it has a frame, a vision panel and a lever. A switchboard has
  // louvres, hinges and a nameplate; a tank has a manhole and a gauge glass. All of it is
  // UI-only. The corpus shape stream is what every G11 baseline was measured against, so none
  // of this may reach ui=false — the callers branch, the way wheel() already does.

  // Ports sit 6 mm off the face they serve, and runs ride inside the prefer trays. Decoration
  // landing on either would bury the thing the scene exists to show, so every primitive asks
  // first and the detail pass simply drops what does not fit.
  std::vector<std::array<double, 6>> keepout;
  bool detailing = false;
  bool blocked(double x0, double y0, double z0, double x1, double y1, double z1) const {
    if (!detailing) return false;
    for (const auto& k : keepout)
      if (x0 < k[3] && k[0] < x1 && y0 < k[4] && k[1] < y1 && z0 < k[5] && k[2] < z1) return true;
    return false;
  }
  void keep(double x0, double y0, double z0, double x1, double y1, double z1, double pad) {
    keepout.push_back({x0 - pad, y0 - pad, z0 - pad, x1 + pad, y1 + pad, z1 + pad});
  }

  // Which way a face looks. u runs across it, v up it, d out along its outward normal.
  enum class Face { xm, xp, ym, yp };
  Face toward(double x0, double y0, double x1, double y1, double rcx, double rcy) const {
    const double dx = x1 - x0, dy = y1 - y0;
    const double px = (x0 + x1) * 0.5, py = (y0 + y1) * 0.5;
    bool xface;
    if (dx >= dy * 1.5)
      xface = false;
    else if (dy >= dx * 1.5)
      xface = true;
    else
      xface = std::abs(rcx - px) > std::abs(rcy - py);
    return xface ? (rcx > px ? Face::xp : Face::xm) : (rcy > py ? Face::yp : Face::ym);
  }
  Face away(Face f) const {
    return f == Face::xp ? Face::xm : f == Face::xm ? Face::xp : f == Face::yp ? Face::ym : Face::yp;
  }
  void fbox(Face f, double p, double u0, double v0, double d0, double u1, double v1, double d1) {
    switch (f) {
      case Face::yp: box(u0, p + d0, v0, u1, p + d1, v1); return;
      case Face::ym: box(u0, p - d1, v0, u1, p - d0, v1); return;
      case Face::xp: box(p + d0, u0, v0, p + d1, u1, v1); return;
      case Face::xm: box(p - d1, u0, v0, p - d0, u1, v1); return;
    }
  }
  // Axis along the outward normal: a rose, a boss, a nozzle.
  void fcyl(Face f, double p, double u, double v, double d, double r, double h) {
    switch (f) {
      case Face::yp: cyl_y(u, p + d, v, r, h); return;
      case Face::ym: cyl_y(u, p - d - h, v, r, h); return;
      case Face::xp: cyl_x(p + d, u, v, r, h); return;
      case Face::xm: cyl_x(p - d - h, u, v, r, h); return;
    }
  }
  // Axis vertical, standing off the face: a hinge knuckle.
  void fcyl_up(Face f, double p, double u, double v, double d, double r, double h) {
    switch (f) {
      case Face::yp: cyl_z(u, p + d + r, v, r, h); return;
      case Face::ym: cyl_z(u, p - d - r, v, r, h); return;
      case Face::xp: cyl_z(p + d + r, u, v, r, h); return;
      case Face::xm: cyl_z(p - d - r, u, v, r, h); return;
    }
  }

  // A lever on its rose. reach is signed: the lever swings back across the leaf it opens.
  void lever(Face f, double p, double u, double v, double d, double reach) {
    as("Handle", DemoRole::hardware);
    fcyl(f, p, u, v, d, 26, 11);
    fcyl(f, p, u, v, d + 11, 10, 25);
    fbox(f, p, std::min(u, u + reach), v - 11, d + 26, std::max(u, u + reach), v + 11, d + 38);
  }
  void hinges(Face f, double p, double u, double v0, double v1, double d, int n) {
    as("Hinge", DemoRole::hardware);
    for (int i = 0; i < n; ++i)
      fcyl_up(f, p, u, v0 + (v1 - v0) * (i + 0.5) / n - 55, d, 15, 110);
  }
  // The slat bank a switchboard door vents through.
  void louvres(Face f, double p, double u0, double u1, double v0, double d, int n, double pitch) {
    if (u1 - u0 < 60) return;
    as("Ventilation louvre", DemoRole::hardware);
    for (int i = 0; i < n; ++i) fbox(f, p, u0, v0 + i * pitch, d, u1, v0 + i * pitch + 11, d + 7);
  }

  // The front of a switchboard, starter panel or distribution box. bolted: an enclosure nobody
  // opens while it is live — a transformer — is closed by a bolted panel over a deep convection
  // louvre, not by the lever and hinges an operator works every watch.
  void cabinet_face(double x0, double y0, double z0, double x1, double y1, double z1, Face f,
                    DemoRole body, bool bolted = false) {
    const bool xf = f == Face::xm || f == Face::xp;
    const double p = f == Face::xp ? x1 : f == Face::xm ? x0 : f == Face::yp ? y1 : y0;
    const double u0 = xf ? y0 : x0, u1 = xf ? y1 : x1;
    const double W = u1 - u0, H = z1 - z0;
    if (W < 150 || H < 190) return;
    const double m = std::min(34.0, W * 0.09);
    const double a = u0 + m, c = u1 - m;
    const double v0 = z0 + std::min(85.0, H * 0.08);
    const double v1 = z1 - std::min(44.0, H * 0.05);
    const bool twin = W > 760 && !bolted;
    const double mid = (a + c) * 0.5;
    // The leaf stands 12 mm proud and inset from the edges: that shadow line is what makes it
    // read as a door instead of a rectangle printed on a box.
    as(bolted ? "Panel" : "Cabinet door", body);
    if (twin) {
      fbox(f, p, a, v0, 0, mid - 7, v1, 12);
      fbox(f, p, mid + 7, v0, 0, c, v1, 12);
    } else {
      fbox(f, p, a, v0, 0, c, v1, 12);
    }
    // Only a cabinet that stands on the floor has a plinth; a meter box hangs on a wall.
    if (H >= 600) {
      as("Plinth", DemoRole::structure);
      fbox(f, p, u0 + 12, z0, -16, u1 - 12, v0 - 8, 2);
    }
    const bool vented = H >= 430;
    const int nl = std::max(3, std::min(7, int(H / 230)));
    const double lw = std::min(W * 0.32, 250.0);
    const double lv = v1 - 46 - nl * 24;
    if (bolted) {
      // Convection carries the heat out: cool air in low, hot air out high, so the louvre takes
      // most of the panel rather than the corner strip a switchboard can get away with.
      const int nb = std::max(3, std::min(8, int(H / 260)));
      louvres(f, p, a + 26, c - 26, v0 + 40, 12, nb, 26);
      louvres(f, p, a + 26, c - 26, v1 - 40 - nb * 26, 12, nb, 26);
      as("Panel bolt", DemoRole::hardware);
      const int nv = std::max(3, std::min(6, int(H / 330)));
      for (int i = 0; i < nv; ++i) {
        const double v = v0 + (v1 - v0) * (i + 0.5) / nv;
        fcyl(f, p, a + 16, v, 12, 9, 7);
        fcyl(f, p, c - 16, v, 12, 9, 7);
      }
      const int nh = std::max(2, std::min(5, int(W / 260)));
      for (int i = 0; i < nh; ++i) {
        const double u = a + 16 + (c - a - 32) * (i + 0.5) / nh;
        fcyl(f, p, u, v0 + 14, 12, 9, 7);
        fcyl(f, p, u, v1 - 14, 12, 9, 7);
      }
    } else if (twin) {
      if (vented) {
        louvres(f, p, mid - 35 - lw, mid - 35, lv, 12, nl, 24);
        louvres(f, p, mid + 35, mid + 35 + lw, lv, 12, nl, 24);
      }
      lever(f, p, mid - 46, z0 + H * 0.46, 12, -118);
      lever(f, p, mid + 46, z0 + H * 0.46, 12, 118);
      hinges(f, p, a + 14, v0, v1, 12, 3);
      hinges(f, p, c - 14, v0, v1, 12, 3);
    } else {
      if (vented) louvres(f, p, a + 26, std::min(a + 26 + lw, c - 130), lv, 12, nl, 24);
      lever(f, p, c - 46, z0 + H * 0.46, 12, -110);
      hinges(f, p, a + 14, v0, v1, 12, H > 900 ? 3 : 2);
    }
    // The circuit label, in the header band where a real panel carries it.
    if (W > 270 && H >= 430) {
      as("Nameplate", DemoRole::hardware);
      const double nw = std::min(W * 0.5, 240.0);
      fbox(f, p, (u0 + u1) * 0.5 - nw * 0.5, v1 + 9, 0, (u0 + u1) * 0.5 + nw * 0.5, v1 + 35, 4);
    }
  }

  // A tank reads as a tank from its top hatch and its gauge, not from its silhouette.
  void tank_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
    const double W = std::min(x1 - x0, y1 - y0), H = z1 - z0;
    if (W < 280 || H < 260) return;  // a 200 mm sump has no manhole to climb through
    const double r = std::min(W * 0.21, 220.0);
    as("Manhole", DemoRole::hardware);
    cyl_z(cx, cy, z1, r + 26, 14);
    cyl_z(cx, cy, z1 + 14, r, 20);
    as("Manhole bolt", DemoRole::hardware);
    for (int i = 0; i < 10; ++i) {
      const double t = 6.283185307179586 * i / 10;
      cyl_z(cx + (r + 13) * std::cos(t), cy + (r + 13) * std::sin(t), z1 + 14, 7, 11);
    }
    as("Nozzle", DemoRole::hardware);
    const double nx = x0 + (x1 - x0) * 0.2;
    cyl_z(nx, cy, z1, std::min(46.0, W * 0.1), 95);
    cyl_z(nx, cy, z1 + 95, std::min(74.0, W * 0.16), 16);
    // Gauge glass down the flank, valved top and bottom, as a level gauge is actually piped.
    as("Level gauge", DemoRole::glass);
    cyl_z(x1 + 32, cy, z0 + 78, 12, std::max(60.0, H - 156));
    as("Level gauge valve", DemoRole::hardware);
    box(x1, cy - 28, z0 + 44, x1 + 58, cy + 28, z0 + 78);
    box(x1, cy - 28, z1 - 78, x1 + 58, cy + 28, z1 - 44);
  }

  // A pump is a casing, the motor over it, the guard on the coupling between, and a baseplate.
  void pump_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
    const double r = std::min(x1 - x0, y1 - y0) * 0.5, H = z1 - z0;
    if (r < 60 || H < 220) return;
    as("Baseplate", DemoRole::structure);
    box(cx - r - 36, cy - r - 36, z0 - 24, cx + r + 36, cy + r + 36, z0);
    as("Coupling guard", DemoRole::hardware);
    cyl_z(cx, cy, z1 - 26, r * 0.82, 52);
    as("Motor", DemoRole::equipment);
    cyl_z(cx, cy, z1 + 26, r * 0.64, H * 0.36);
    as("Cooling fan cover", DemoRole::hardware);
    cyl_z(cx, cy, z1 + 26 + H * 0.36, r * 0.50, H * 0.09);
    as("Motor terminal box", DemoRole::electrical);
    box(cx + r * 0.42, cy - r * 0.32, z1 + 26 + H * 0.06, cx + r * 0.96, cy + r * 0.32,
        z1 + 26 + H * 0.26);
    as("Discharge flange", DemoRole::hardware);
    cyl_x(x1, cy, z0 + H * 0.34, std::min(58.0, r * 0.5), 86);
    cyl_x(x1 + 86, cy, z0 + H * 0.34, std::min(92.0, r * 0.8), 18);
  }

  // A handrail: top rail, knee rail, stanchions. What keeps a walkway from reading as a shelf.
  void railing(double x0, double y0, double x1, double y1, double z, double h) {
    const double len = std::hypot(x1 - x0, y1 - y0);
    if (len < 400) return;
    const bool along_x = std::abs(x1 - x0) >= std::abs(y1 - y0);
    as("Railing", DemoRole::hardware);
    for (double t : {1.0, 0.52}) {
      const double zz = z + h * t;
      if (along_x)
        box(x0, y0 - 18, zz - 18, x1, y0 + 18, zz + 18);
      else
        box(x0 - 18, y0, zz - 18, x0 + 18, y1, zz + 18);
    }
    as("Railing post", DemoRole::hardware);
    const int n = std::max(2, int(len / 900) + 1);
    for (int i = 0; i <= n; ++i) {
      const double t = double(i) / n;
      cyl_z(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, z, 20, h);
    }
  }

  // A desk is a place someone works: the screen and the keyboard are what say so, not the slab.
  // rcx/rcy is the room centre — the screen goes at the far edge so the person at it faces in,
  // which is the difference between an office and two rows of monitors staring at the wall.
  void desk_detail(double x0, double y0, double z0, double x1, double y1, double z1, double rcx,
                   double rcy) {
    const double dx = x1 - x0, dy = y1 - y0;
    if (std::min(dx, dy) < 260 || std::max(dx, dy) < 400 || z1 - z0 < 350) return;
    const bool wide = dx >= dy;
    const double across = wide ? dy : dx;              // depth, front to back
    const double mid = wide ? (x0 + x1) * 0.5 : (y0 + y1) * 0.5;
    const bool far_hi = wide ? rcy < (y0 + y1) * 0.5 : rcx < (x0 + x1) * 0.5;
    const double edge = wide ? (far_hi ? y1 : y0) : (far_hi ? x1 : x0);
    const double sgn = far_hi ? 1.0 : -1.0;
    // t is measured inward from that far edge; u runs across the desk.
    auto band = [&](double t0, double t1, double u0, double u1, double a, double c) {
      const double p = edge - sgn * t1, q = edge - sgn * t0;
      if (wide)
        box(u0, std::min(p, q), a, u1, std::max(p, q), c);
      else
        box(std::min(p, q), u0, a, std::max(p, q), u1, c);
    };
    const double sw = std::min(wide ? dx : dy, 620.0) * 0.72;
    as("Monitor base", DemoRole::hardware);
    band(60, 150, mid - 90, mid + 90, z1, z1 + 18);
    as("Monitor stand", DemoRole::hardware);
    band(90, 120, mid - 26, mid + 26, z1 + 18, z1 + 150);
    as("Monitor", DemoRole::glass);
    band(92, 118, mid - sw * 0.5, mid + sw * 0.5, z1 + 150, z1 + 150 + sw * 0.56);
    as("Keyboard", DemoRole::hardware);
    band(across - 240, across - 90, mid - sw * 0.5, mid + sw * 0.5, z1, z1 + 20);
  }

  // A seat is a pan, a back you lean on, and a headrest. A block is a crate.
  void seat_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0;
    if (std::min(dx, dy) < 260 || z1 - z0 < 240) return;
    const bool wide = dx >= dy;
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
    const double bh = (z1 - z0) * 1.15;  // the back rises about as far again as the pan
    as("Backrest", DemoRole::furniture);
    if (wide) box(x0 + 30, y1 - 120, z1, x1 - 30, y1 - 20, z1 + bh);
    else box(x1 - 120, y0 + 30, z1, x1 - 20, y1 - 30, z1 + bh);
    as("Headrest", DemoRole::furniture);
    if (wide) box(cx - 150, y1 - 120, z1 + bh, cx + 150, y1 - 20, z1 + bh + 180);
    else box(x1 - 120, cy - 150, z1 + bh, x1 - 20, cy + 150, z1 + bh + 180);
    as("Armrest", DemoRole::hardware);
    if (wide) {
      box(x0 + 20, y0 + 40, z1, x0 + 70, y1 - 120, z1 + 190);
      box(x1 - 70, y0 + 40, z1, x1 - 20, y1 - 120, z1 + 190);
    } else {
      box(x0 + 40, y0 + 20, z1, x1 - 120, y0 + 70, z1 + 190);
      box(x0 + 40, y1 - 70, z1, x1 - 120, y1 - 20, z1 + 190);
    }
  }

  // A bunk is a frame, a mattress that overhangs it, and a pillow at one end.
  void bunk_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double W = std::min(x1 - x0, y1 - y0), L = std::max(x1 - x0, y1 - y0);
    if (W < 300 || L < 900) return;
    const bool along_x = (x1 - x0) >= (y1 - y0);
    as("Mattress", DemoRole::furniture);
    box(x0 + 22, y0 + 22, z1, x1 - 22, y1 - 22, z1 + 110);
    as("Pillow", DemoRole::furniture);
    if (along_x)
      box(x0 + 60, y0 + 70, z1 + 110, x0 + 330, y1 - 70, z1 + 175);
    else
      box(x0 + 70, y0 + 60, z1 + 110, x1 - 70, y0 + 330, z1 + 175);
  }

  void duct_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    const double L = std::max(std::max(dx, dy), dz);
    if (L < 160 || std::min(std::min(dx, dy), dz) < 36) return;
    const bool eq_xy = std::abs(dx - dy) <= 8, eq_yz = std::abs(dy - dz) <= 8,
               eq_xz = std::abs(dx - dz) <= 8;
    const int ax = (eq_yz && dx >= dy) ? 0 : (eq_xz && dy >= dx) ? 1 : (eq_xy && dz >= dx) ? 2
                   : (dx >= dy && dx >= dz)                   ? 0
                   : (dy >= dz)                               ? 1
                                                              : 2;
    const bool circ = (ax == 0 && eq_yz) || (ax == 1 && eq_xz) || (ax == 2 && eq_xy);
    const double grow = 12.5, half = 10;
    auto at = [&](double t) {
      as("Duct flange", DemoRole::hardware);
      if (ax == 0) {
        const double x = x0 + t;
        if (circ) cyl_x(x - half, (y0 + y1) * 0.5, (z0 + z1) * 0.5, dy * 0.5 + grow, 20);
        else box(x - half, y0 - grow, z0 - grow, x + half, y1 + grow, z1 + grow);
      } else if (ax == 1) {
        const double y = y0 + t;
        if (circ) cyl_y((x0 + x1) * 0.5, y - half, (z0 + z1) * 0.5, dx * 0.5 + grow, 20);
        else box(x0 - grow, y - half, z0 - grow, x1 + grow, y + half, z1 + grow);
      } else {
        const double z = z0 + t;
        if (circ) cyl_z((x0 + x1) * 0.5, (y0 + y1) * 0.5, z - half, dx * 0.5 + grow, 20);
        else box(x0 - grow, y0 - grow, z - half, x1 + grow, y1 + grow, z + half);
      }
      as("Flange bolt", DemoRole::hardware);
      if (ax == 0) {
        const double x = x0 + t - 8, cy = (y0 + y1) * 0.5, cz = (z0 + z1) * 0.5;
        if (circ) {
          const double r = dy * 0.5 + 6;
          for (int i = 0; i < 4; ++i) {
            const double a = 0.7853981633974483 + i * 1.5707963267948966;
            cyl_x(x, cy + r * std::cos(a), cz + r * std::sin(a), 7, 16);
          }
        } else {
          cyl_x(x, y0 - 4, z0 - 4, 7, 16);
          cyl_x(x, y1 + 4, z0 - 4, 7, 16);
          cyl_x(x, y0 - 4, z1 + 4, 7, 16);
          cyl_x(x, y1 + 4, z1 + 4, 7, 16);
        }
      } else if (ax == 1) {
        const double y = y0 + t - 8, cx = (x0 + x1) * 0.5, cz = (z0 + z1) * 0.5;
        if (circ) {
          const double r = dx * 0.5 + 6;
          for (int i = 0; i < 4; ++i) {
            const double a = 0.7853981633974483 + i * 1.5707963267948966;
            cyl_y(cx + r * std::cos(a), y, cz + r * std::sin(a), 7, 16);
          }
        } else {
          cyl_y(x0 - 4, y, z0 - 4, 7, 16);
          cyl_y(x1 + 4, y, z0 - 4, 7, 16);
          cyl_y(x0 - 4, y, z1 + 4, 7, 16);
          cyl_y(x1 + 4, y, z1 + 4, 7, 16);
        }
      } else {
        const double z = z0 + t - 8, cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
        if (circ) {
          const double r = dx * 0.5 + 6;
          for (int i = 0; i < 4; ++i) {
            const double a = 0.7853981633974483 + i * 1.5707963267948966;
            cyl_z(cx + r * std::cos(a), cy + r * std::sin(a), z, 7, 16);
          }
        } else {
          cyl_z(x0 - 4, y0 - 4, z, 7, 16);
          cyl_z(x1 + 4, y0 - 4, z, 7, 16);
          cyl_z(x0 - 4, y1 + 4, z, 7, 16);
          cyl_z(x1 + 4, y1 + 4, z, 7, 16);
        }
      }
    };
    at(0);
    for (double s = 900; s < L - 80; s += 900) at(s);
    if (L > 20) at(L);
  }

  void engine_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::min(dx, dy) < 200 || dz < 220) return;
    const bool lx = dx >= dy;
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
    as("Oil pan", DemoRole::hardware);
    box(x0 + dx * 0.06, y0 + dy * 0.06, z0 - 28, x1 - dx * 0.06, y1 - dy * 0.06, z0);
    as("Cylinder head", DemoRole::equipment);
    const double hx0 = x0 + dx * 0.12, hx1 = x1 - dx * 0.12;
    const double hy0 = y0 + dy * 0.16, hy1 = y1 - dy * 0.16;
    box(hx0, hy0, z1, hx1, hy1, z1 + dz * 0.15);
    as("Head cover", DemoRole::hardware);
    box(hx0 + 14, hy0 + 12, z1 + dz * 0.15, hx1 - 14, hy1 - 12, z1 + dz * 0.21);
    as("Head bolt", DemoRole::hardware);
    if (lx) {
      const int n = std::max(4, std::min(10, int(dx / 140)));
      const double pitch = (hx1 - hx0 - 24) / std::max(1, n - 1);
      row_x(hx0 + 12, hy0 + 2, z1 + dz * 0.21, 10, 10, 12, pitch, n);
      row_x(hx0 + 12, hy1 - 12, z1 + dz * 0.21, 10, 10, 12, pitch, n);
    } else {
      const int n = std::max(4, std::min(10, int(dy / 140)));
      for (int i = 0; i < n; ++i) {
        const double y = hy0 + 12 + (hy1 - hy0 - 24) * i / std::max(1, n - 1);
        box(hx0 + 2, y, z1 + dz * 0.21, hx0 + 12, y + 10, z1 + dz * 0.21 + 12);
        box(hx1 - 12, y, z1 + dz * 0.21, hx1 - 2, y + 10, z1 + dz * 0.21 + 12);
      }
    }
    as("Exhaust manifold", DemoRole::hardware);
    const int nb = std::max(3, std::min(6, int((lx ? dx : dy) / 220)));
    if (lx) {
      box(x0 + dx * 0.16, y1, z0 + dz * 0.42, x1 - dx * 0.16, y1 + 46, z0 + dz * 0.55);
      for (int i = 0; i < nb; ++i)
        cyl_y(x0 + dx * (i + 0.5) / nb, y1 + 6, z0 + dz * 0.55, 16, 42);
    } else {
      box(x1, y0 + dy * 0.16, z0 + dz * 0.42, x1 + 46, y1 - dy * 0.16, z0 + dz * 0.55);
      for (int i = 0; i < nb; ++i)
        cyl_x(x1 + 6, y0 + dy * (i + 0.5) / nb, z0 + dz * 0.55, 16, 42);
    }
    const double hr = std::min(lx ? dy : dx, dz) * 0.28;
    as("Flywheel housing", DemoRole::hardware);
    if (lx) cyl_x(x0 - 34, cy, z0 + dz * 0.36, hr, 34);
    else cyl_y(cx, y0 - 34, z0 + dz * 0.36, hr, 34);
    as("Crank pulley", DemoRole::hardware);
    if (lx) {
      cyl_x(x1, cy, z0 + dz * 0.18, hr * 0.62, 20);
      as("Belt", DemoRole::hardware);
      box(x1 + 6, cy - 7, z0 + 8, x1 + 14, cy + 7, z0 + dz * 0.18);
    } else {
      cyl_y(cx, y1, z0 + dz * 0.30, hr * 0.62, 20);
      as("Belt", DemoRole::hardware);
      box(cx - 7, y1 + 6, z0 + dz * 0.10, cx + 7, y1 + 14, z0 + dz * 0.30);
    }
  }

  void genset_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::min(dx, dy) < 180 || dz < 240) return;
    const bool lx = dx >= dy;
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
    const double split = lx ? x0 + dx * 0.6 : y0 + dy * 0.6;
    as("Common bedplate", DemoRole::structure);
    box(x0 - 20, y0 - 20, z0 - 28, x1 + 20, y1 + 20, z0);
    as("Vibration mount", DemoRole::hardware);
    cyl_z(x0 + 24, y0 + 24, z0 - 48, 16, 20);
    cyl_z(x1 - 24, y0 + 24, z0 - 48, 16, 20);
    cyl_z(x0 + 24, y1 - 24, z0 - 48, 16, 20);
    cyl_z(x1 - 24, y1 - 24, z0 - 48, 16, 20);
    as("Engine body", DemoRole::equipment);
    if (lx) box(x0 + 16, y0 + 20, z1, split - 20, y1 - 20, z1 + dz * 0.18);
    else box(x0 + 20, y0 + 16, z1, x1 - 20, split - 20, z1 + dz * 0.18);
    as("Alternator", DemoRole::equipment);
    // Horizontal and coaxial with the crankshaft, because that is what it is bolted to. Stood
    // on end it reads as a tank, and the coupling below would not reach it.
    const double ar = std::min(dz * 0.13, (lx ? dy : dx) * 0.35);
    const double alen = (lx ? x1 - split : y1 - split) - 24;
    if (lx) cyl_x(split + 12, cy, z1 + ar, ar, alen);
    else cyl_y(cx, split + 12, z1 + ar, ar, alen);
    as("Coupling housing", DemoRole::hardware);
    if (lx) cyl_x(split - 28, cy, z1 + ar, ar * 0.55, 40);
    else cyl_y(cx, split - 28, z1 + ar, ar * 0.55, 40);
    const Face end = lx ? Face::xp : Face::yp;
    const double ep = lx ? x1 : y1;
    const double eu0 = lx ? y0 + 28 : x0 + 28, eu1 = lx ? y1 - 28 : x1 - 28;
    louvres(end, ep, eu0, eu1, z0 + dz * 0.28, 4, 5, 22);
    as("Terminal box", DemoRole::electrical);
    if (lx) box(x0 + dx * 0.22, y0 - 46, z0 + dz * 0.55, x0 + dx * 0.42, y0, z0 + dz * 0.82);
    else box(x0 - 46, y0 + dy * 0.22, z0 + dz * 0.55, x0, y0 + dy * 0.42, z0 + dz * 0.82);
    as("Terminal box lid", DemoRole::hardware);
    if (lx) box(x0 + dx * 0.24, y0 - 52, z0 + dz * 0.58, x0 + dx * 0.40, y0 - 46, z0 + dz * 0.78);
    else box(x0 - 52, y0 + dy * 0.24, z0 + dz * 0.58, x0 - 46, y0 + dy * 0.40, z0 + dz * 0.78);
  }

  void motor_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::max(std::max(dx, dy), dz) < 160 || std::min(std::min(dx, dy), dz) < 70) return;
    const bool eq_yz = std::abs(dy - dz) <= 12, eq_xz = std::abs(dx - dz) <= 12;
    const int ax = (eq_yz && dx >= dy) ? 0 : (eq_xz && dy >= dx) ? 1 : 2;
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5, cz = (z0 + z1) * 0.5;
    as("End bell", DemoRole::hardware);
    if (ax == 0) {
      const double r = std::min(dy, dz) * 0.42;
      cyl_x(x0 - 16, cy, cz, r, 16);
      cyl_x(x1, cy, cz, r, 16);
      as("Shaft", DemoRole::hardware);
      cyl_x(x1 + 16, cy, cz, r * 0.28, 36);
      as("Cooling fin", DemoRole::hardware);
      const int n = 10;
      for (int i = 0; i < n; ++i) {
        const double t = (i + 0.5) / n;
        const double x = x0 + dx * t;
        box(x, y1, cz - 8, x + 6, y1 + 14, cz + 8);
        box(x, y0 - 14, cz - 8, x + 6, y0, cz + 8);
      }
      as("Terminal box", DemoRole::electrical);
      box(cx - 28, cy + std::min(dy, dz) * 0.2, z1, cx + 28, cy + std::min(dy, dz) * 0.2 + 36,
          z1 + 32);
    } else if (ax == 1) {
      const double r = std::min(dx, dz) * 0.42;
      cyl_y(cx, y0 - 16, cz, r, 16);
      cyl_y(cx, y1, cz, r, 16);
      as("Shaft", DemoRole::hardware);
      cyl_y(cx, y1 + 16, cz, r * 0.28, 36);
      as("Cooling fin", DemoRole::hardware);
      for (int i = 0; i < 10; ++i) {
        const double y = y0 + dy * (i + 0.5) / 10;
        box(x1, y, cz - 8, x1 + 14, y + 6, cz + 8);
        box(x0 - 14, y, cz - 8, x0, y + 6, cz + 8);
      }
      as("Terminal box", DemoRole::electrical);
      box(cx - 28, cy - 20, z1, cx + 28, cy + 20, z1 + 32);
    } else {
      const double r = std::min(dx, dy) * 0.42;
      cyl_z(cx, cy, z0 - 16, r, 16);
      cyl_z(cx, cy, z1, r, 16);
      as("Shaft", DemoRole::hardware);
      cyl_z(cx, cy, z1 + 16, r * 0.28, 36);
      as("Cooling fin", DemoRole::hardware);
      for (int i = 0; i < 10; ++i) {
        const double a = 6.283185307179586 * i / 10;
        // axis-aligned flats, not a revolved fin
        box(cx + (r + 2) * std::cos(a) - 3, cy + (r + 2) * std::sin(a) - 8, z0 + 10,
            cx + (r + 2) * std::cos(a) + 3, cy + (r + 2) * std::sin(a) + 8, z1 - 10);
      }
      as("Terminal box", DemoRole::electrical);
      box(cx + r * 0.4, cy - 22, z0 + dz * 0.4, cx + r + 36, cy + 22, z0 + dz * 0.7);
    }
  }

  void compressor_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::min(dx, dy) < 280 || dz < 400) return;
    const double cy = (y0 + y1) * 0.5;
    as("Air receiver", DemoRole::tank);
    const double rr = std::min(dy, dz) * 0.16;
    cyl_x(x0 + 40, y0 - rr, z0 + dz * 0.22, rr, dx - 80);
    as("Motor", DemoRole::equipment);
    cyl_z(x0 + dx * 0.22, cy, z1, std::min(dx, dy) * 0.12, dz * 0.16);
    as("Compression cylinder", DemoRole::equipment);
    cyl_z(x0 + dx * 0.55, y0 + dy * 0.32, z1, std::min(dx, dy) * 0.10, dz * 0.22);
    cyl_z(x0 + dx * 0.78, y0 + dy * 0.32, z1, std::min(dx, dy) * 0.10, dz * 0.22);
    as("Cooling pipe", DemoRole::hardware);
    cyl_x(x0 + dx * 0.28, y0 + dy * 0.32, z1 + dz * 0.10, 12, dx * 0.52);
    cyl_y(x0 + dx * 0.55, y0 + dy * 0.32, z1 + dz * 0.10, 12, dy * 0.18);
    cyl_y(x0 + dx * 0.78, y0 + dy * 0.32, z1 + dz * 0.10, 12, dy * 0.18);
  }

  void fridge_detail(double x0, double y0, double z0, double x1, double y1, double z1, Face f) {
    const bool xf = f == Face::xm || f == Face::xp;
    const double p = f == Face::xp ? x1 : f == Face::xm ? x0 : f == Face::yp ? y1 : y0;
    const double u0 = xf ? y0 : x0, u1 = xf ? y1 : x1, W = u1 - u0, H = z1 - z0;
    if (W < 200 || H < 600) return;
    const double mid = z0 + H * 0.42;
    as("Cabinet door", DemoRole::equipment);
    fbox(f, p, u0 + 12, mid + 6, 0, u1 - 12, z1 - 18, 20);
    fbox(f, p, u0 + 12, z0 + 72, 0, u1 - 12, mid - 6, 20);
    as("Handle", DemoRole::hardware);
    fbox(f, p, u1 - 36, mid + 36, 20, u1 - 20, z1 - 46, 36);
    fbox(f, p, u1 - 36, z0 + 100, 20, u1 - 20, mid - 36, 36);
    hinges(f, p, u0 + 16, z0 + 72, z1 - 18, 20, 3);
    louvres(f, p, u0 + 22, u1 - 22, z0 + 14, 20, 4, 12);
    as("Hinge cover", DemoRole::hardware);
    fbox(f, p, u0 + 8, z1 - 16, 0, u1 - 8, z1 + 10, 16);
  }

  void washer_detail(double x0, double y0, double z0, double x1, double y1, double z1, Face f) {
    const bool xf = f == Face::xm || f == Face::xp;
    const double p = f == Face::xp ? x1 : f == Face::xm ? x0 : f == Face::yp ? y1 : y0;
    const double u0 = xf ? y0 : x0, u1 = xf ? y1 : x1, W = u1 - u0, H = z1 - z0;
    if (W < 240 || H < 500) return;
    const double um = (u0 + u1) * 0.5, r = std::min(W, H) * 0.28;
    as("Door ring", DemoRole::hardware);
    fcyl(f, p, um, z0 + H * 0.46, 0, r + 12, 10);
    as("Door window", DemoRole::glass);
    fcyl(f, p, um, z0 + H * 0.46, 10, r, 6);
    as("Control panel", DemoRole::hardware);
    fbox(f, p, u0 + 16, z1 - 90, 0, u1 - 16, z1 - 8, 18);
    as("Dial", DemoRole::hardware);
    fcyl(f, p, u1 - 50, z1 - 48, 18, 16, 12);
    as("Detergent drawer", DemoRole::hardware);
    fbox(f, p, u0 + 22, z1 - 78, 18, u0 + 110, z1 - 22, 46);
  }

  void dishwasher_detail(double x0, double y0, double z0, double x1, double y1, double z1, Face f) {
    const bool xf = f == Face::xm || f == Face::xp;
    const double p = f == Face::xp ? x1 : f == Face::xm ? x0 : f == Face::yp ? y1 : y0;
    const double u0 = xf ? y0 : x0, u1 = xf ? y1 : x1, W = u1 - u0, H = z1 - z0;
    if (W < 200 || H < 220) return;
    as("Cabinet door", DemoRole::equipment);
    fbox(f, p, u0 + 12, z0 + 16, 0, u1 - 12, z1 - 44, 14);
    as("Handle", DemoRole::hardware);
    fbox(f, p, (u0 + u1) * 0.5 - 70, z1 - 80, 14, (u0 + u1) * 0.5 + 70, z1 - 58, 26);
    as("Control strip", DemoRole::hardware);
    fbox(f, p, u0 + 16, z1 - 40, 0, u1 - 16, z1 - 8, 10);
    as("Button", DemoRole::hardware);
    fcyl(f, p, u1 - 40, z1 - 24, 10, 6, 6);
    fcyl(f, p, u1 - 60, z1 - 24, 10, 6, 6);
  }

  void mfp_detail(double x0, double y0, double z0, double x1, double y1, double z1, Face f) {
    const bool xf = f == Face::xm || f == Face::xp;
    const double p = f == Face::xp ? x1 : f == Face::xm ? x0 : f == Face::yp ? y1 : y0;
    const double u0 = xf ? y0 : x0, u1 = xf ? y1 : x1, W = u1 - u0, H = z1 - z0;
    if (W < 280 || H < 360) return;
    as("Paper feed tray", DemoRole::hardware);
    fbox(f, p, u0 + 40, z0 + 16, 0, u1 - 40, z0 + 52, 78);
    fbox(f, p, u0 + 48, z0 + 64, 0, u1 - 48, z0 + 98, 64);
    as("Paper output tray", DemoRole::hardware);
    fbox(f, p, u0 + 50, z1 - 200, 0, u1 - 50, z1 - 160, 88);
    as("Control panel", DemoRole::hardware);
    fbox(f, p, u0 + 28, z1 - 140, 0, u1 - 28, z1 - 90, 36);
    fbox(f, p, u0 + 28, z1 - 90, 20, u1 - 28, z1 - 44, 64);
    as("Screen", DemoRole::glass);
    fbox(f, p, (u0 + u1) * 0.5 - 90, z1 - 84, 64, (u0 + u1) * 0.5 + 90, z1 - 50, 70);
    as("Scanner glass", DemoRole::glass);
    box(x0 + 50, y0 + 50, z1, x1 - 90, y1 - 90, z1 + 8);
  }

  void boiler_detail(double x0, double y0, double z0, double x1, double y1, double z1, Face f,
                     bool flue) {
    const bool xf = f == Face::xm || f == Face::xp;
    const double p = f == Face::xp ? x1 : f == Face::xm ? x0 : f == Face::yp ? y1 : y0;
    const double u0 = xf ? y0 : x0, u1 = xf ? y1 : x1, W = u1 - u0, H = z1 - z0;
    if (W < 160 || H < 180) return;
    as("Front cover", DemoRole::equipment);
    fbox(f, p, u0 + 14, z0 + 70, 0, u1 - 14, z1 - 48, 10);
    as("Control panel", DemoRole::hardware);
    fbox(f, p, u0 + 22, z1 - 44, 0, u1 - 22, z1 - 10, 8);
    as("Button", DemoRole::hardware);
    fcyl(f, p, u1 - 36, z1 - 27, 8, 7, 6);
    as("Pipe connection", DemoRole::hardware);
    const double v = z0 + 36, du = W / 5;
    for (int i = 0; i < 4; ++i) fcyl(f, p, u0 + du * (i + 1), v, 0, 12, 28);
    if (flue) {
      as("Exhaust flue", DemoRole::hardware);
      cyl_z(x0 + (x1 - x0) * 0.22, y0 + (y1 - y0) * 0.22, z1, 28, 130);
    } else {
      as("Safety valve", DemoRole::hardware);
      cyl_z(x0 + (x1 - x0) * 0.28, y0 + (y1 - y0) * 0.28, z1, 14, 46);
    }
  }

  void cook_detail(double x0, double y0, double z0, double x1, double y1, double z1, Face f) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::min(dx, dy) < 280 || dz < 280) return;
    const bool xf = f == Face::xm || f == Face::xp;
    const double p = f == Face::xp ? x1 : f == Face::xm ? x0 : f == Face::yp ? y1 : y0;
    const double u0 = xf ? y0 : x0, u1 = xf ? y1 : x1;
    as("Worktop", DemoRole::furniture);
    const double sx0 = x0 + dx * 0.16, sy0 = y0 + dy * 0.18, sx1 = x0 + dx * 0.62, sy1 = y1 - dy * 0.18;
    cut_rect(x0 - 8, y0 - 8, z1, x1 + 8, y1 + 8, z1 + 24, sx0, sy0, z1 - 2, sx1, sy1, z1 + 26);
    as("Sink bowl", DemoRole::hardware);
    box(sx0 + 8, sy0 + 8, z1 - 46, sx1 - 8, sy1 - 8, z1);
    as("Faucet", DemoRole::hardware);
    const double fx = sx1 + 18, fy = (sy0 + sy1) * 0.5;
    cyl_z(fx, fy, z1 + 24, 12, 130);
    box(std::min(fx, (sx0 + sx1) * 0.5), fy - 8, z1 + 140, std::max(fx, (sx0 + sx1) * 0.5), fy + 8,
        z1 + 154);
    as("Cabinet door", DemoRole::furniture);
    const double mid = (u0 + u1) * 0.5;
    fbox(f, p, u0 + 12, z0 + 16, 0, mid - 6, z1 - 20, 12);
    fbox(f, p, mid + 6, z0 + 16, 0, u1 - 12, z1 - 20, 12);
    hinges(f, p, u0 + 16, z0 + 16, z1 - 20, 12, 2);
    hinges(f, p, u1 - 16, z0 + 16, z1 - 20, 12, 2);
    as("Handle", DemoRole::hardware);
    fbox(f, p, mid - 28, z0 + dz * 0.48, 12, mid - 12, z0 + dz * 0.48 + 70, 22);
    fbox(f, p, mid + 12, z0 + dz * 0.48, 12, mid + 28, z0 + dz * 0.48 + 70, 22);
  }

  void cooler_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::max(std::max(dx, dy), dz) < 160) return;
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
    if (std::abs(dx - dy) <= 8 && dz > dx) {
      const double r = dx * 0.5;
      if (r < 28) return;
      as("Header tank", DemoRole::hardware);
      cyl_z(cx, cy, z0 - 12, r + 8, 14);
      cyl_z(cx, cy, z1, r + 8, 14);
      as("Nozzle", DemoRole::hardware);
      cyl_x(x1, cy, z0 + dz * 0.25, 12, 28);
      cyl_x(x1, cy, z0 + dz * 0.75, 12, 28);
      as("Mounting bracket", DemoRole::hardware);
      box(x0 - 12, y0 + 8, z0, x0, y1 - 8, z0 + 20);
      box(x0 - 12, y0 + 8, z1 - 20, x0, y1 - 8, z1);
      return;
    }
    const bool tall = dz >= 150;
    as("Header tank", DemoRole::hardware);
    if (tall) {
      box(x0 - 8, y0 + 8, z1 - 20, x1 + 8, y1 - 8, z1 + 10);
      box(x0 - 8, y0 + 8, z0 - 10, x1 + 8, y1 - 8, z0 + 20);
    } else if (dx >= dy) {
      box(x0 - 10, y0 + 8, z0 - 6, x0 + 22, y1 - 8, z1 + 6);
      box(x1 - 22, y0 + 8, z0 - 6, x1 + 10, y1 - 8, z1 + 6);
    } else {
      box(x0 + 8, y0 - 10, z0 - 6, x1 - 8, y0 + 22, z1 + 6);
      box(x0 + 8, y1 - 22, z0 - 6, x1 - 8, y1 + 10, z1 + 6);
    }
    as("Core tube", DemoRole::hardware);
    const bool thin_x = dx <= dy;
    const double span = (thin_x ? dy : dx) - 40;
    int n = std::max(6, std::min(20, int(span / 26)));
    if (span >= 260) n = std::max(12, n);
    const double pitch = span / std::max(1, n);
    const double tw = std::min(12.0, pitch * 0.35);
    const double z_lo = tall ? z0 + 22 : z0 + 8, z_hi = tall ? z1 - 22 : z1 - 8;
    if (thin_x) {
      for (int i = 0; i < n; ++i) {
        const double y = y0 + 20 + i * pitch;
        box(x1, y, z_lo, x1 + tw + 4, y + tw, z_hi);
      }
    } else {
      row_x(x0 + 20, y1, z_lo, tw, tw + 4, z_hi - z_lo, pitch, n);
    }
    as("Nozzle", DemoRole::hardware);
    fcyl(Face::xp, x1, (y0 + y1) * 0.5, tall ? z1 - 8 : (z0 + z1) * 0.5, 0, 14, 26);
    fcyl(Face::xm, x0, (y0 + y1) * 0.5, tall ? z0 + 8 : (z0 + z1) * 0.5, 0, 14, 26);
    as("Mounting bracket", DemoRole::hardware);
    box(x0, y0 - 14, z0, x0 + 28, y0, z0 + 18);
    box(x1 - 28, y1, z0, x1, y1 + 14, z0 + 18);
  }

  void cnc_detail(double x0, double y0, double z0, double x1, double y1, double z1, Face f) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::min(dx, dy) < 360 || dz < 400) return;
    const bool xf = f == Face::xm || f == Face::xp;
    const double p = f == Face::xp ? x1 : f == Face::xm ? x0 : f == Face::yp ? y1 : y0;
    const double u0 = xf ? y0 : x0, u1 = xf ? y1 : x1;
    const Face bck = away(f);
    const double bp = bck == Face::xp ? x1 : bck == Face::xm ? x0 : bck == Face::yp ? y1 : y0;
    as("Machine column", DemoRole::equipment);
    fbox(bck, bp, u0 + 20, z0 + 40, 0, u1 - 20, z1 + dz * 0.18, 90);
    as("Spindle head", DemoRole::hardware);
    fbox(bck, bp, (u0 + u1) * 0.5 - 70, z1 - 40, 90, (u0 + u1) * 0.5 + 70, z1 + dz * 0.12, 200);
    as("Sliding door", DemoRole::hardware);
    fbox(f, p, u0 + 16, z0 + 80, 0, u1 - 16, z1 - 20, 20);
    as("Viewing window", DemoRole::glass);
    fbox(f, p, u0 + 40, z0 + 140, 20, u1 - 40, z1 - 70, 28);
    as("Control panel", DemoRole::hardware);
    fbox(f, p, u1 - 150, z0 + dz * 0.35, 12, u1 - 24, z0 + dz * 0.35 + 90, 40);
    fbox(f, p, u1 - 150, z0 + dz * 0.35 + 90, 28, u1 - 24, z0 + dz * 0.35 + 150, 70);
    as("Screen", DemoRole::glass);
    fbox(f, p, u1 - 138, z0 + dz * 0.35 + 98, 70, u1 - 36, z0 + dz * 0.35 + 142, 76);
    as("Chip conveyor", DemoRole::hardware);
    fbox(f, p, u0 + 30, z0, 0, u0 + 160, z0 + 50, 90);
  }

  void hyd_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::min(dx, dy) < 220 || dz < 280) return;
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
    as("Oil tank", DemoRole::tank);
    box(x0 + 10, y0 + 10, z0, x1 - 10, y1 - 10, z0 + dz * 0.42);
    as("Oil level gauge", DemoRole::glass);
    cyl_z(x1 + 16, cy, z0 + 36, 10, dz * 0.32);
    as("Motor", DemoRole::equipment);
    cyl_z(x0 + dx * 0.28, cy, z1, std::min(dx, dy) * 0.14, dz * 0.18);
    as("Pump", DemoRole::equipment);
    cyl_z(x0 + dx * 0.62, cy, z1, std::min(dx, dy) * 0.11, dz * 0.14);
    as("Manifold", DemoRole::hardware);
    box(x0 + dx * 0.18, y1 - 8, z0 + dz * 0.48, x1 - dx * 0.18, y1 + 40, z0 + dz * 0.72);
    as("Valve coil", DemoRole::hardware);
    for (int i = 0; i < 4; ++i)
      box(x0 + dx * 0.22 + i * dx * 0.16, y1 + 40, z0 + dz * 0.52,
          x0 + dx * 0.22 + i * dx * 0.16 + 28, y1 + 62, z0 + dz * 0.68);
    as("Pressure gauge", DemoRole::glass);
    cyl_y(cx, y1 + 40, z0 + dz * 0.78, 18, 10);
  }

  void gearbox_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::min(dx, dy) < 140 || std::max(std::max(dx, dy), dz) < 200) return;
    const bool lx = dx >= dy;
    const double cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5;
    const double r = std::min(lx ? dy : dx, dz) * 0.36;
    as("Bell housing", DemoRole::hardware);
    if (lx) cyl_x(x0 - 22, cy, z0 + dz * 0.45, r, 24);
    else cyl_y(cx, y0 - 22, z0 + dz * 0.45, r, 24);
    as("Output flange", DemoRole::hardware);
    if (lx) {
      cyl_x(x1, cy, z0 + dz * 0.40, r * 0.55, 18);
      cyl_x(x1 + 18, cy, z0 + dz * 0.40, r * 0.78, 12);
    } else {
      cyl_y(cx, y1, z0 + dz * 0.40, r * 0.55, 18);
      cyl_y(cx, y1 + 18, z0 + dz * 0.40, r * 0.78, 12);
    }
    as("Side cover", DemoRole::hardware);
    if (lx) box(x0 + dx * 0.28, y1, z0 + dz * 0.22, x0 + dx * 0.72, y1 + 12, z0 + dz * 0.72);
    else box(x1, y0 + dy * 0.28, z0 + dz * 0.22, x1 + 12, y0 + dy * 0.72, z0 + dz * 0.72);
  }

  void purifier_detail(double x0, double y0, double z0, double x1, double y1, double z1) {
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    if (std::min(dx, dy) < 140 || dz < 180) return;
    const double cy = (y0 + y1) * 0.5, r = std::min(dx, dy) * 0.22;
    as("Filter bowl", DemoRole::hardware);
    cyl_z(x0 + dx * 0.32, cy, z1, r, 70);
    cyl_z(x0 + dx * 0.68, cy, z1, r, 70);
    as("Connecting pipe", DemoRole::hardware);
    cyl_x(x0 + dx * 0.32, cy, z1 + 48, 10, dx * 0.36);
    as("Frame", DemoRole::structure);
    box(x0 + 8, y0 + 8, z0 - 16, x1 - 8, y1 - 8, z0);
  }
};

bool write_named_step(const DemoBuild& b, const std::string& path, std::string* err) {
  occ::handle<XCAFApp_Application> app = XCAFApp_Application::GetApplication();
  occ::handle<TDocStd_Document> doc;
  app->NewDocument("MDTV-XCAF", doc);
  occ::handle<XCAFDoc_ShapeTool> shapes = XCAFDoc_DocumentTool::ShapeTool(doc->Main());
  occ::handle<XCAFDoc_ColorTool> colors = XCAFDoc_DocumentTool::ColorTool(doc->Main());
  std::unordered_map<std::string, int> total, seen;
  for (const auto& p : b.parts) ++total[p.name];
  for (const auto& p : b.parts) {
    TDF_Label l = shapes->AddShape(p.shape, false);
    std::string n = p.name.empty() ? std::string("Part") : p.name;
    if (total[p.name] > 1) n += " " + std::to_string(++seen[p.name]);
    TDataStd_Name::Set(l, TCollection_ExtendedString(n.c_str(), true));
    const auto rgb = demo_role_rgb(p.role);
    colors->SetColor(l, Quantity_Color(rgb[0], rgb[1], rgb[2], Quantity_TOC_sRGB),
                     XCAFDoc_ColorSurf);
  }
  STEPCAFControl_Writer w;
  w.SetNameMode(true);
  w.SetColorMode(true);
  bool ok = w.Transfer(doc, STEPControl_AsIs);
  if (!ok) {
    if (err) *err = "STEP transfer failed";
  } else if (w.Write(path.c_str()) != IFSelect_RetDone) {
    ok = false;
    if (err) *err = "STEP write failed";
  }
  app->Close(doc);
  return ok;
}

// Detail is applied by role over the finished scene, so all thirteen named scenes gain it at
// once and none of them carries a hand-placed copy of the same lever.
// A word of a part's name, whatever its case: the detail rules below pick parts by it.
bool has_word(const std::string& name, const char* word) {
  std::string low(name);
  for (char& c : low)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return low.find(word) != std::string::npos;
}

void detail_pass(DemoBuild& b, const std::string& kind) {
  if (!b.ui) return;
  using R = DemoRole;
  // The ports and the trays are what the scene exists to show. Fence them first: past this
  // point a solid that would land on one is dropped rather than placed.
  if (const DemoSceneUi* u = find_demo_ui(kind)) {
    for (int i = 0; i < u->nport; ++i) {
      const DemoUiPort& q = u->ports[i];
      // The stub leaves along the port axis, so fence its run and not just the point.
      const double ex = q.x + q.ax * 430, ey = q.y + q.ay * 430, ez = q.z + q.az * 430;
      b.keep(std::min(q.x, ex), std::min(q.y, ey), std::min(q.z, ez), std::max(q.x, ex),
             std::max(q.y, ey), std::max(q.z, ez), 120);
    }
    for (int i = 0; i < u->ntray; ++i) {
      const DemoUiTray& t = u->trays[i];
      b.keep(t.x0, t.y0, t.z0, t.x1, t.y1, t.z1, 80);
    }
  }
  struct Item {
    double lo[3], hi[3];
    std::string name;
    R role;
  };
  std::vector<Item> items;
  items.reserve(b.parts.size());
  for (const auto& part : b.parts) {
    Bnd_Box bb;
    BRepBndLib::Add(part.shape, bb);
    if (bb.IsVoid()) continue;
    Item it;
    bb.Get(it.lo[0], it.lo[1], it.lo[2], it.hi[0], it.hi[1], it.hi[2]);
    it.name = part.name;
    it.role = part.role;
    items.push_back(std::move(it));
  }
  // A cabinet door faces the space you stand in, not the wall it backs onto.
  const double cx = (b.ax0 + b.ax1) * 0.5, cy = (b.ay0 + b.ay1) * 0.5;
  // {keyword or role, min size, handler}. First match wins. Existing seven first.
  struct Rule {
    const char* key;
    bool (*ok)(const Item&, double, double, double);
    void (*go)(DemoBuild&, const Item&, double, double, double, double, double, double, double,
               double);
  };
  static const Rule kRules[] = {
      {"pump",
       [](const Item& it, double dx, double dy, double dz) {
         return has_word(it.name, "pump") && dz > 240 && std::min(dx, dy) > 120;
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1,
          double z1, double, double) { b.pump_detail(x0, y0, z0, x1, y1, z1); }},
      {"tank",
       [](const Item& it, double, double, double) { return it.role == R::tank; },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1,
          double z1, double, double) { b.tank_detail(x0, y0, z0, x1, y1, z1); }},
      {"bunk",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "bunk");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1,
          double z1, double, double) { b.bunk_detail(x0, y0, z0, x1, y1, z1); }},
      {"desk|dining table",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "desk") || has_word(it.name, "dining table");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1,
          double z1, double cx, double cy) { b.desk_detail(x0, y0, z0, x1, y1, z1, cx, cy); }},
      {"seat|chair",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "seat") || has_word(it.name, "chair");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1,
          double z1, double, double) { b.seat_detail(x0, y0, z0, x1, y1, z1); }},
      {"floor step",
       [](const Item& it, double, double, double dz) {
         return it.role == R::structure && has_word(it.name, "floor step") && dz < 300;
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double, double x1, double y1, double z1,
          double, double) {
         if ((x1 - x0) >= (y1 - y0))
           b.railing(x0, y1, x1, y1, z1, 1050);
         else
           b.railing(x1, y0, x1, y1, z1, 1050);
       }},
      // Anything that opens: switchboards, starters, meter cabinets, valve and terminal boxes.
      {"electrical|cabinet",
       [](const Item& it, double dx, double dy, double dz) {
         const bool cab =
             it.role == R::electrical || (it.role != R::structure && has_word(it.name, "cabinet"));
         return cab && dz >= 190 && dx > 140 && dy > 140;
       },
       [](DemoBuild& b, const Item& it, double x0, double y0, double z0, double x1, double y1,
          double z1, double cx, double cy) {
         b.cabinet_face(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy), it.role,
                        has_word(it.name, "transformer"));
       }},
      {"duct",
       [](const Item& it, double, double, double) { return it.role == R::duct; },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.duct_detail(x0, y0, z0, x1, y1, z1); }},
      {"main engine|engine",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "main engine") || has_word(it.name, "engine");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.engine_detail(x0, y0, z0, x1, y1, z1); }},
      {"generator",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "generator");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.genset_detail(x0, y0, z0, x1, y1, z1); }},
      {"motor",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "motor");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.motor_detail(x0, y0, z0, x1, y1, z1); }},
      {"compressor",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "compressor");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.compressor_detail(x0, y0, z0, x1, y1, z1); }},
      {"refrigerator",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "refrigerator");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double cx, double cy) {
         b.fridge_detail(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy));
       }},
      {"washing machine",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "washing machine") && !has_word(it.name, "stand");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double cx, double cy) {
         b.washer_detail(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy));
       }},
      {"dishwasher",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "dishwasher");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double cx, double cy) {
         b.dishwasher_detail(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy));
       }},
      {"printer",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "printer");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double cx, double cy) {
         b.mfp_detail(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy));
       }},
      {"boiler",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "boiler");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double cx, double cy) {
         b.boiler_detail(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy), true);
       }},
      {"water heater",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "water heater");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double cx, double cy) {
         b.boiler_detail(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy), false);
       }},
      {"kitchen counter",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "kitchen counter");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double cx, double cy) {
         b.cook_detail(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy));
       }},
      {"radiator|cooler|cooling unit|dryer",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "radiator") ||
                has_word(it.name, "cooler") ||
                has_word(it.name, "cooling unit") ||
                has_word(it.name, "dryer");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.cooler_detail(x0, y0, z0, x1, y1, z1); }},
      {"machining|cnc",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "machining") || has_word(it.name, "cnc");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double cx, double cy) {
         b.cnc_detail(x0, y0, z0, x1, y1, z1, b.toward(x0, y0, x1, y1, cx, cy));
       }},
      {"hydraulic",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "hydraulic");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.hyd_detail(x0, y0, z0, x1, y1, z1); }},
      {"purifier",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "purifier");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.purifier_detail(x0, y0, z0, x1, y1, z1); }},
      {"transmission",
       [](const Item& it, double, double, double) {
         return has_word(it.name, "transmission");
       },
       [](DemoBuild& b, const Item&, double x0, double y0, double z0, double x1, double y1, double z1,
          double, double) { b.gearbox_detail(x0, y0, z0, x1, y1, z1); }},
  };
  b.detailing = true;
  for (const Item& it : items) {
    const double x0 = it.lo[0], y0 = it.lo[1], z0 = it.lo[2];
    const double x1 = it.hi[0], y1 = it.hi[1], z1 = it.hi[2];
    const double dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    for (const Rule& r : kRules) {
      if (!r.ok(it, dx, dy, dz)) continue;
      r.go(b, it, x0, y0, z0, x1, y1, z1, cx, cy);
      break;
    }
  }
  b.detailing = false;
}

}  // namespace
#endif

bool occ_available() {
#ifdef OBRUSSA_HAS_OCCT
  return true;
#else
  return false;
#endif
}

ImportResult import_step(Document* d, const std::string& path, const RulePack& pack) {
  ImportResult r;
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)pack;
  r.ok = false;
  r.fails.push_back({"step", "OCCT_DISABLED", "STEP import requires OCCT: " + path});
  return r;
#else
  ensure_occt_env();
  if (resolve_occt_resources().empty()) {
    r.ok = false;
    r.fails.push_back({path, "OCCT_RESOURCES", "OCCT resource dir missing"});
    return r;
  }
  double t0 = now_s();
  // XCAF reader: same shape transfer as STEPControl_Reader, plus product names and surface
  // colours. Everything else (layers, props, GD&T, materials, views) stays off.
  STEPCAFControl_Reader reader;
  reader.SetNameMode(true);
  reader.SetColorMode(true);
  reader.SetLayerMode(false);
  reader.SetPropsMode(false);
  reader.SetMetaMode(false);
  reader.SetProductMetaMode(false);
  reader.SetSHUOMode(false);
  reader.SetGDTMode(false);
  reader.SetMatMode(false);
  reader.SetViewMode(false);
  IFSelect_ReturnStatus st = reader.ReadFile(path.c_str());
  const double t_read = now_s() - t0;
  if (st != IFSelect_RetDone) {
    r.ok = false;
    r.fails.push_back({path, "STEP_READ", "ReadFile failed"});
    return r;
  }
  const double defl = pack.tess_deflection(pack.min_positive_clearance() > 0
                                               ? pack.min_positive_clearance()
                                               : 1e9);
  IngestAcc acc;
  std::unordered_map<const void*, TessMesh> proto;
  occ::handle<TDocStd_Document> xdoc;
  occ::handle<XCAFApp_Application> app = XCAFApp_Application::GetApplication();
  app->NewDocument("MDTV-XCAF", xdoc);
  t0 = now_s();
  const bool xfer_ok = reader.Transfer(xdoc);
  double t_xfer = now_s() - t0;
  if (!xfer_ok) {
    r.fails.push_back({path, "STEP_TRANSFER", "root transfer failed"});
  } else {
    int leaf = 0;
    for (XCAFPrs_DocumentExplorer ex(xdoc, XCAFPrs_DocumentExplorerFlags_OnlyLeafNodes);
         ex.More(); ex.Next(), ++leaf) {
      const XCAFPrs_DocumentNode& node = ex.Current();
      TopoDS_Shape sh;
      if (!XCAFDoc_ShapeTool::GetShape(node.RefLabel, sh) || sh.IsNull()) {
        r.fails.push_back({std::to_string(leaf), "STEP_EMPTY", "leaf label has no shape"});
        continue;
      }
      sh.Location(node.Location, false);
      std::vector<TopoDS_Shape> parts;
      collect_shapes(sh, &parts);
      if (parts.empty()) {
        r.fails.push_back({std::to_string(leaf), "STEP_EMPTY", "no solids in leaf"});
        continue;
      }
      std::string name = xcaf_label_name(node.RefLabel);
      if (name.empty()) name = xcaf_label_name(node.Label);
      float col[3];
      const bool has_col = node.Style.IsSetColorSurf();
      if (has_col) {
        double cr = 0, cg = 0, cb = 0;
        node.Style.GetColorSurf().Values(cr, cg, cb, Quantity_TOC_sRGB);
        col[0] = static_cast<float>(cr);
        col[1] = static_cast<float>(cg);
        col[2] = static_cast<float>(cb);
      }
      for (size_t k = 0; k < parts.size(); ++k) {
        std::string nk = name;
        if (!name.empty() && parts.size() > 1) nk += " #" + std::to_string(k + 1);
        ingest_shape(d, parts[k], defl, &r, &acc, &proto, nk, has_col ? col : nullptr);
      }
    }
  }
  app->Close(xdoc);
  r.ok = !r.body_ids.empty();
  if (!r.ok && r.fails.empty()) r.fails.push_back({path, "STEP_EMPTY", "no shapes"});
  if (r.instance_ids.size() >= 100)
    std::fprintf(stderr,
                 "import_step read=%.3f xfer=%.3f bbox+faces=%.3f brep_live=%.3f tess=%.3f n_inst=%zu n_face=%d\n",
                 t_read, t_xfer, acc.bbox, acc.brep, acc.tess, r.instance_ids.size(), r.n_face);
  return r;
#endif
}

TessMesh tess_prim(const SolidBody& body, const Xform& xf) {
  if (body.cyl_r > 0) return tess_cyl(body.cyl_r, body.box_size.z, xf);
  return tess_box(body.box_size, xf, body.tess_rev);
}

namespace {
TessMesh tessellate_body_raw(const Document& d, const SolidBody& body, const Instance& inst,
                             double deflection_mm) {
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)deflection_mm;
  return tess_prim(body, inst.xform);
#else
  auto bit = d.brep.find(body.id);
  if (bit == d.brep.end() || bit->second.empty()) {
    auto it = d.tess.find(inst.id);
    if (it != d.tess.end() && !it->second.xyz.empty()) return it->second;
    return tess_prim(body, inst.xform);
  }
  TopoDS_Shape sh = brep_to_shape(bit->second);
  if (sh.IsNull()) return tess_prim(body, inst.xform);
  return tess_shape(sh, body_shape_xform(body, inst.xform), deflection_mm);
#endif
}
}  // namespace

TessMesh tessellate_body(const Document& d, const SolidBody& body, const Instance& inst,
                         double deflection_mm) {
  TessMesh m = tessellate_body_raw(d, body, inst, deflection_mm);
  if (inst.has_color) m.color = inst.color;
  return m;
}

void rebuild_display_tess(Document* d, const RulePack& pack, bool replace_existing) {
  if (!d) return;
  const double defl = pack.tess_deflection(pack.min_positive_clearance() > 0
                                               ? pack.min_positive_clearance()
                                               : 1e9);
  auto keep = [&](const std::string& id) {
    if (replace_existing) return false;
    auto it = d->tess.find(id);
    return it != d->tess.end() && !it->second.xyz.empty();
  };
  for (auto& kv : d->instances) {
    if (keep(kv.first)) continue;
    auto b = d->bodies.find(kv.second.body_id);
    if (b == d->bodies.end()) continue;
    TessMesh mesh;
#ifdef OBRUSSA_HAS_OCCT
    if (d->brep.count(b->first) && !d->brep[b->first].empty())
      mesh = tessellate_body(*d, b->second, kv.second, defl);
    else
#endif
      mesh = tess_prim(b->second, kv.second.xform);
    mesh.entity_id = kv.first;
    if (kv.second.has_color) mesh.color = kv.second.color;
    d->tess[kv.first] = std::move(mesh);
  }
  for (auto& kv : d->runs) {
    if (keep(kv.first)) continue;
    auto sit = d->specs.find(kv.second.spec_id);
    double od = sit == d->specs.end() ? 6 : sit->second.od_mm;
    TessMesh mesh;
#ifdef OBRUSSA_HAS_OCCT
    if (d->brep.count(kv.first) && !d->brep[kv.first].empty())
      mesh = tessellate_brep_id(*d, kv.first, defl);
    else
#endif
      mesh = tess_capsule_run(run_segments(*d, kv.first), od);
    mesh.entity_id = kv.first;
    tint_sys(&mesh, kv.second.sys);
    d->tess[kv.first] = std::move(mesh);
  }
}

void ensure_display_tess(Document* d, const RulePack& pack) {
  if (!d) return;
  for (auto& kv : d->tess)
    if (!kv.second.xyz.empty()) return;
  rebuild_display_tess(d, pack, false);
}

TessMesh tessellate_brep_id(const Document& d, const std::string& id, double deflection_mm) {
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)id;
  (void)deflection_mm;
  return {};
#else
  auto it = d.brep.find(id);
  if (it == d.brep.end() || it->second.empty()) return {};
  TopoDS_Shape sh = brep_to_shape(it->second);
  if (sh.IsNull()) return {};
  return tess_shape(sh, {}, deflection_mm);
#endif
}

bool write_box_step(const std::string& path, Vec3 size, std::string* err) {
#ifndef OBRUSSA_HAS_OCCT
  (void)path;
  (void)size;
  if (err) *err = "OCCT_DISABLED";
  return false;
#else
  ensure_occt_env();
  if (size.x <= 0 || size.y <= 0 || size.z <= 0) {
    if (err) *err = "box size must be > 0";
    return false;
  }
  BRepPrimAPI_MakeBox mk(size.x, size.y, size.z);
  return write_shape_step(mk.Shape(), path, err);
#endif
}

bool write_compound_step(const std::string& path, std::string* err) {
#ifndef OBRUSSA_HAS_OCCT
  (void)path;
  if (err) *err = "OCCT_DISABLED";
  return false;
#else
  ensure_occt_env();
  // Shared TShape + location: STEP writer keeps one box/cyl, not 8k unique solids.
  BRep_Builder bb;
  TopoDS_Compound c;
  bb.MakeCompound(c);
  const TopoDS_Shape box = BRepPrimAPI_MakeBox(18, 18, 18).Shape();
  for (int iz = 0; iz < kG10GridNz; ++iz)
    for (int iy = 0; iy < kG10GridNy; ++iy)
      for (int ix = 0; ix < kG10GridNx; ++ix) {
        gp_Trsf tr;
        tr.SetTranslation(gp_Vec(200 + ix * 22, iy * 22, iz * 22));
        bb.Add(c, box.Moved(TopLoc_Location(tr)));
      }
  const TopoDS_Shape cyl = BRepPrimAPI_MakeCylinder(6, 40).Shape();
  for (int i = 0; i < 8; ++i) {
    gp_Trsf tr;
    tr.SetTranslation(gp_Vec(480, 20 + i * 22, 0));
    bb.Add(c, cyl.Moved(TopLoc_Location(tr)));
  }
  TopoDS_Shape wall =
      BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), kCompartmentWallX, kCompartmentWallYZ, kCompartmentWallYZ)
          .Shape();
  TopoDS_Shape holed =
      cut_through_x(wall, kCompartmentWallYZ * 0.5, kCompartmentWallYZ * 0.5, kCompartmentHoleR, -5,
                    kCompartmentWallX + 10);
  if (holed.IsNull()) {
    if (err) *err = "holed bulkhead cut failed";
    return false;
  }
  bb.Add(c, holed);
  return write_shape_step(c, path, err);
#endif
}

bool write_demo_compartment_step(const std::string& path, std::string* err, bool ui) {
#ifndef OBRUSSA_HAS_OCCT
  (void)path;
  (void)ui;
  if (err) *err = "OCCT_DISABLED";
  return false;
#else
  ensure_occt_env();
  DemoBuild b;
  b.ui = ui;
  using R = DemoRole;
  const double Ly = kDemoLy, Lz = kDemoLz, w = kDemoWall, Sx = kDemoShipX;
  // NOTE: hull is per-room; bulkhead wings/lintel keep a 40 mm gap so occupancy
  // flood cannot reassemble a full YZ plate (8 m × 2.4 m × 1.8 m). Upgrade: customer STEP.
  auto split_bh = [&](double x0, double x1, const char* n) {
    const double g = 40;
    b.as(n, R::structure);
    b.box(x0, 0, 0, x1, kDemoOpenY0 - g, kDemoOpenZ1 - g);
    b.box(x0, kDemoOpenY1 + g, 0, x1, kDemoLy, kDemoOpenZ1 - g);
    b.box(x0, kDemoOpenY0 + g, kDemoOpenZ1 + g, x1, kDemoOpenY1 - g, kDemoLz);
  };
  auto room = [&](double x0, double x1, const std::string& n) {
    b.as(n + " floor", R::structure).box(x0, 0, 0, x1, kDemoLy, w);
    b.as(n + " port side shell", R::structure).box(x0, 0, 0, x1, w, kDemoLz);
    b.as(n + " starboard side shell", R::structure).box(x0, kDemoLy - w, 0, x1, kDemoLy, kDemoLz);
    b.as(n + " ceiling beam", R::structure).box(x0, 0, kDemoLz - 60, x1, 180, kDemoLz);
    b.box(x0, kDemoLy - 180, kDemoLz - 60, x1, kDemoLy, kDemoLz);
  };
  room(0, 3120, "Machinery space");
  room(3280, 4520, "Corridor");
  room(4640, 5920, "Switchboard room");
  room(6080, Sx, "Accommodation");
  b.as("Forward bulkhead", R::structure).box(Sx - w, 0, 0, Sx, Ly, Lz);
  TopoDS_Shape fwd = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), gp_Pnt(w, Ly, Lz)).Shape();
  TopoDS_Shape holed =
      cut_through_x(fwd, kDemoAisleY, kDemoHoleZ, kDemoHoleR, -20, w + 40);
  if (holed.IsNull()) {
    if (err) *err = "demo bulkhead cut failed";
    return false;
  }
  b.as("Aft bulkhead (penetrated)", R::structure).add(holed);
  split_bh(3160, 3200, "Bulkhead 1");
  split_bh(4560, 4600, "Bulkhead 2");
  split_bh(5960, 6000, "Bulkhead 3");
  // ER — aisle y≈1100 kept clear
  b.as("Main engine").box(200, 80, w, 1600, 780, 940);
  b.as("Exhaust pipe", R::duct).cyl_z(900, 430, 940, 55, 420);
  b.as("Generator").box(1900, 80, w, 2500, 620, 640);
  b.as("Generator control cabinet", R::electrical).box(2520, 80, w, 2680, 280, 220);
  b.as("Fresh water tank", R::tank).box(200, 1400, w, 1000, 2100, 740);
  b.as("Fresh water pump").cyl_z(1600, 1750, w, 90, 280);
  b.as("Sea water pump").cyl_z(2000, 1900, w, 70, 240);
  b.as("Fuel purifier").box(2100, 1400, w, 2700, 1680, 520);
  b.as("Fuel transfer pump").cyl_z(2500, 1900, w, 80, 360);
  b.as("Fuel service tank", R::tank).box(1680, 2080, w, 2100, 2340, 480);
  b.as("Machinery control panel", R::electrical).box(2700, 80, w, 3140, 520, 900);
  b.as("Compressed air tank", R::tank).box(2700, 540, w, 2920, 720, 620);
  b.as("Fire extinguisher").row_x(260, 1980, w, 70, 80, 400, 110, 4);
  b.as("Bilge pump").box(40, 1880, w, 260, 2140, 320);
  b.as("Machinery space ceiling girder", R::structure).box(200, 80, 1520, 3100, 200, 1600);
  b.box(200, 1680, 1520, 3100, 1800, 1600);
  b.as("Battery bank", R::electrical).box(2920, 200, w, 3140, 360, 200);
  b.box(2920, 200, 200, 3140, 360, 360);
  b.box(2920, 200, 360, 3140, 360, 520);
  b.as("Charger", R::electrical).box(2920, 380, w, 3140, 500, 200);
  b.as("Lube oil tank", R::tank).box(1800, 640, w, 2100, 760, 180);
  b.as("Lube oil cooler").box(2200, 640, 200, 2480, 760, 380);
  b.as("Fuel filter").cyl_z(300, 200, w, 35, 180);
  b.cyl_z(420, 200, w, 35, 180);
  b.as("Emergency stop cabinet", R::electrical).box(80, 600, w, 180, 760, 900);
  b.as("Lighting distribution board", R::electrical).box(80, 1400, 900, 180, 1560, 1500);
  // alley — trays on the sides, not y=1040–1160
  b.as("Corridor shelf", R::structure).box(3280, 720, 780, 4520, 860, 860);
  b.box(3280, 720, 1380, 4520, 860, 1480);
  b.box(3280, 1540, 480, 4520, 1680, 560);
  b.box(3280, 1540, 1380, 4520, 1680, 1480);
  b.as("Fire valve cabinet").row_x(3320, 80, w, 140, 220, 360, 280, 4);
  b.as("Tool cabinet", R::furniture).row_x(3360, 2000, w, 120, 280, 420, 260, 4);
  b.as("Corridor lighting cabinet", R::electrical).box(4000, 80, 800, 4120, 200, 1100);
  b.as("Ventilation damper", R::duct).box(4200, 2160, 800, 4360, 2320, 1200);
  b.as("Pipe support", R::structure).row_x(3300, 600, 200, 80, 80, 80, 200, 6);
  // MSB
  b.as("Switchboard panel", R::electrical).row_x(4700, 1760, w, 220, 600, 1560, 300, 4);
  b.as("Transformer", R::electrical).box(4700, 80, w, 5120, 500, 820);
  b.as("UPS", R::electrical).box(5200, 80, w, 5640, 400, 420);
  b.as("Emergency switchboard", R::electrical).box(5680, 80, w, 5900, 360, 1100);
  b.as("Switchboard room ceiling girder", R::structure).box(4700, 80, 1520, 5920, 200, 1600);
  b.as("Battery cabinet", R::electrical).box(4800, 520, w, 5050, 700, 240);
  b.as("Breaker cabinet", R::electrical).row_x(5100, 520, w, 140, 180, 300, 180, 4);
  b.as("Control console", R::electrical).box(5400, 1400, w, 5880, 1680, 600);
  // cabins / galley / WC
  b.as("Bunk A", R::furniture).box(6080, 80, w, 6900, 920, 180);
  b.as("Wardrobe A", R::furniture).box(6080, 80, 180, 6240, 420, 900);
  b.as("Partition A", R::furniture).row_x(6280, 80, 180, 80, 280, 720, 140, 4);
  b.as("Desk A", R::furniture).box(6080, 700, 180, 6400, 880, 420);
  b.as("Bunk B", R::furniture).box(6080, 1480, w, 6900, 2320, 180);
  b.as("Wardrobe B", R::furniture).box(6080, 1980, 180, 6240, 2320, 900);
  b.as("Partition B", R::furniture).row_x(6280, 2040, 180, 80, 280, 720, 140, 4);
  b.as("Desk B", R::furniture).box(6500, 1480, 180, 6780, 1660, 420);
  b.as("Kitchen counter", R::furniture).box(7040, 80, w, 7480, 520, 480);
  b.as("Exhaust hood", R::duct).box(7040, 80, 480, 7200, 280, 1100);
  b.as("Cupboard", R::furniture).row_x(7260, 80, 480, 70, 200, 600, 120, 2);
  b.as("Toilet floor step", R::structure).box(7100, 1480, w, 7800, 2320, 180);
  b.as("Shower booth", R::furniture).box(7100, 2000, 180, 7280, 2320, 860);
  b.as("Toilet partition", R::furniture).row_x(7320, 2040, 180, 70, 260, 700, 130, 3);
  b.as("Refrigerator").box(7600, 80, w, 7920, 400, 1100);
  b.as("Dishwasher").box(7600, 420, w, 7920, 700, 360);
  b.as("Kitchen partition wall", R::structure).box(6920, 80, w, 7020, 700, 900);
  b.box(6920, 1680, w, 7020, 2320, 900);
  b.as("Dining table", R::furniture).box(6980, 960, w, 7480, 1440, 120);
  b.as("Chair", R::furniture).box(7520, 1000, 120, 7800, 1400, 420);
  b.as("Ventilation duct", R::duct).box(6080, 960, 1400, 6400, 1440, 1600);
  if (ui) {
    detail_pass(b, "demo");
    return write_named_step(b, path, err);
  }
  return write_shape_step(b.c, path, err);
#endif
}

#ifdef OBRUSSA_HAS_OCCT
namespace {
using R = DemoRole;

void fill_ship_tanker(DemoBuild& b) {
  b.hull(0, 4600, 2200, 1800, 40);
  b.as("Cargo oil pump").cyl_z(400, 400, 40, 180, 800);
  b.cyl_z(1200, 400, 40, 180, 800);
  b.cyl_z(2000, 400, 40, 180, 800);
  b.as("Stripping pump").cyl_z(2800, 400, 40, 160, 720);
  b.as("Ballast pump").box(200, 1760, 40, 700, 2100, 520);
  b.as("Fire pump").box(1800, 1760, 40, 2300, 2100, 480);
  b.as("Hydraulic unit").box(3200, 1760, 40, 3800, 2100, 600);
  b.as("Pipe support port side", R::structure).row_x(200, 80, 900, 200, 160, 80, 400, 8);
  b.as("Pipe support starboard side", R::structure).row_x(200, 1960, 900, 200, 160, 80, 400, 8);
  b.as("Starter panel A", R::electrical).box(4000, 80, 40, 4440, 500, 1400);
  b.as("Starter panel B", R::electrical).box(4000, 1700, 40, 4440, 2120, 1400);
  b.as("Control stand", R::electrical).box(3600, 960, 40, 3720, 1240, 900);
  b.as("Gauge stand", R::electrical).box(4360, 960, 40, 4480, 1240, 900);
}
void fill_ship_ferry(DemoBuild& b) {
  b.hull(0, 5600, 2200, 2000, 40);
  b.as("Cabin 1 bunk", R::furniture).box(80, 80, 40, 1600, 900, 180);
  b.as("Cabin 1 wardrobe", R::furniture).box(80, 80, 180, 280, 420, 900);
  b.as("Cabin 1 partition", R::furniture).row_x(320, 80, 180, 80, 260, 700, 140, 8);
  b.as("Cabin 2 bunk", R::furniture).box(80, 1300, 40, 1600, 2120, 180);
  b.as("Cabin 2 wardrobe", R::furniture).box(80, 1780, 180, 280, 2120, 900);
  b.as("Cabin 2 partition", R::furniture).row_x(320, 1780, 180, 80, 260, 700, 140, 8);
  b.as("Cabin 3 bunk", R::furniture).box(1800, 80, 40, 3200, 900, 180);
  b.as("Cabin 3 partition", R::furniture).row_x(1840, 80, 180, 80, 260, 700, 140, 8);
  b.as("Cabin 4 bunk", R::furniture).box(1800, 1300, 40, 3200, 2120, 180);
  b.as("Cabin 4 partition", R::furniture).row_x(1840, 1780, 180, 80, 260, 700, 140, 8);
  b.as("Cabin 5 bunk", R::furniture).box(3400, 80, 40, 4800, 900, 180);
  b.as("Cabin 6 bunk", R::furniture).box(3400, 1300, 40, 4800, 2120, 180);
  b.as("Water supply tank", R::tank).box(500, 1680, 40, 900, 2120, 520);
  b.as("Water heater").box(1400, 1680, 40, 1750, 1900, 280);
  b.as("Corridor ceiling beam", R::structure).box(200, 1040, 1600, 5400, 1160, 1680);
  if (b.ui) {  // UI: the signal pair demo_ui routes; the corpus never had them
    b.as("Corridor terminal cabinet A", R::electrical).box(300, 1180, 40, 460, 1300, 1100);
    b.as("Corridor terminal cabinet B", R::electrical).box(3500, 1180, 40, 3660, 1300, 1100);
  }
}
void fill_ship_workboat(DemoBuild& b) {
  b.hull(0, 2400, 1600, 1400, 40);
  b.as("Main engine").box(200, 80, 40, 1400, 780, 800);
  b.as("Exhaust pipe", R::duct).cyl_z(800, 430, 800, 50, 280);
  b.as("Switchboard", R::electrical).box(1680, 80, 40, 2280, 520, 1100);
  b.as("Generator").box(1680, 1000, 40, 2280, 1520, 900);
  b.as("Fuel tank", R::tank).cyl_z(400, 1200, 40, 70, 240);
  b.as("Shelf", R::structure).box(80, 1400, 900, 2200, 1520, 1000);
}
void fill_ship_naval(DemoBuild& b) {
  b.hull(0, 3200, 1800, 1600, 40);
  b.as("Aft bulkhead", R::structure).box(0, 0, 0, 40, 700, 1600);
  b.box(0, 1100, 0, 40, 1800, 1600);
  b.as("Middle bulkhead", R::structure).box(1560, 0, 0, 1600, 700, 1600);
  b.box(1560, 1100, 0, 1600, 1800, 1600);
  b.as("Radar signal processor", R::electrical).box(200, 80, 40, 1200, 700, 800);
  b.as("Power converter", R::electrical).box(200, 1200, 40, 900, 1720, 700);
  b.as("Switchboard", R::electrical).box(1800, 80, 40, 3000, 600, 900);
  b.as("Cooling unit").box(1800, 1200, 40, 2500, 1720, 600);
  b.as("UPS", R::electrical).box(2600, 700, 40, 3100, 1100, 1200);
  b.as("Cable hanger", R::structure).row_x(200, 80, 1200, 160, 80, 80, 280, 6);
}
void fill_car_sedan(DemoBuild& b) {
  b.as("Lower frame", R::structure).box(0, 0, 0, 1800, 1400, 30);
  b.as("Engine block").box(400, 400, 30, 1300, 1000, 480);
  b.as("Oil filler").cyl_z(850, 700, 480, 40, 200);
  b.as("Radiator").box(40, 400, 30, 280, 1000, 220);
  b.as("Transmission").box(1520, 450, 30, 1760, 950, 280);
  b.as("Fuse box", R::electrical).box(80, 80, 30, 220, 220, 160);
  b.as("Battery", R::electrical).box(80, 1180, 30, 220, 1320, 160);
  b.wheel("Left front wheel", 200, 80, 0, 90, 80, -50, 60);
  b.wheel("Right front wheel", 200, 1320, 0, 90, 80, 1450, 60);
  b.wheel("Left rear wheel", 1600, 80, 0, 90, 80, -50, 60);
  b.wheel("Right rear wheel", 1600, 1320, 0, 90, 80, 1450, 60);
  b.as("Left suspension tower", R::structure).box(800, 40, 30, 1000, 180, 280);
  b.as("Right suspension tower", R::structure).box(800, 1220, 30, 1000, 1360, 280);
  b.as("Left side member", R::structure).box(40, 40, 400, 1760, 160, 480);
  b.as("Right side member", R::structure).box(40, 1240, 400, 1760, 1360, 480);
  if (b.ui) {
    b.as("HV inverter", R::electrical).box(80, 560, 220, 280, 840, 330);
    b.as("Engine ECU", R::electrical).box(1300, 80, 30, 1500, 240, 200);
  }
}
void fill_car_ev(DemoBuild& b) {
  b.as("Lower floor", R::structure).box(0, 0, 0, 4000, 1800, 30);
  b.as("Battery pack", R::electrical).box(500, 300, 30, 3500, 1500, 180);
  b.as("Front motor").cyl_x(80, 800, 140, 90, 280);
  b.as("Rear motor").cyl_x(3640, 800, 140, 90, 280);
  b.as("Front inverter", R::electrical).box(200, 200, 30, 380, 500, 260);
  b.as("Charger (OBC)", R::electrical).box(3600, 1300, 30, 3840, 1600, 240);
  b.wheel("Left front wheel", 300, 80, 0, 100, 70, -45, 70);
  b.wheel("Right front wheel", 300, 1720, 0, 100, 70, 1845, 70);
  b.wheel("Left rear wheel", 3700, 80, 0, 100, 70, -45, 70);
  b.wheel("Right rear wheel", 3700, 1720, 0, 100, 70, 1845, 70);
  b.as("BMS", R::electrical).box(1800, 1660, 30, 2200, 1780, 200);
  b.as("Side sill bracket", R::structure).row_x(600, 80, 200, 180, 80, 40, 400, 7);
  if (b.ui) b.as("VCU", R::electrical).box(2900, 1660, 30, 3100, 1780, 200);
}
void fill_car_truck(DemoBuild& b) {
  b.as("Left frame rail", R::structure).box(0, 200, 200, 4800, 360, 320);
  b.as("Right frame rail", R::structure).box(0, 1840, 200, 4800, 2000, 320);
  b.as("Engine").box(200, 700, 40, 1400, 1500, 800);
  b.as("Fuel tank", R::tank).box(3000, 80, 40, 4000, 400, 480);
  b.as("Radiator").box(80, 900, 40, 360, 1300, 1100);
  b.as("Transmission").box(1680, 900, 40, 2000, 1300, 900);
  b.wheel("Left front wheel", 400, 80, 0, 120, 90, 80, 160);
  b.wheel("Right front wheel", 400, 2120, 0, 120, 90, 2120, 160);
  b.wheel("Left rear wheel", 4200, 80, 0, 120, 90, 80, 160);
  b.wheel("Right rear wheel", 4200, 2120, 0, 120, 90, 2120, 160);
  b.as("Battery box", R::electrical).box(2200, 400, 40, 2600, 800, 360);
  b.as("Crossmember bracket", R::structure).row_x(1600, 80, 400, 200, 100, 80, 350, 6);
}
void fill_car_bus(DemoBuild& b) {
  b.as("Floor", R::structure).box(0, 0, 0, 7000, 2500, 40);
  b.as("Left side panel", R::structure).box(0, 0, 0, 7000, 40, 2400);
  b.as("Right side panel", R::structure).box(0, 2460, 0, 7000, 2500, 2400);
  b.as("Rear engine").box(6200, 700, 40, 6900, 1800, 1200);
  b.as("Left seat", R::furniture).row_x(400, 80, 40, 400, 500, 400, 700, 8);
  b.as("Right seat", R::furniture).row_x(400, 1920, 40, 400, 500, 400, 700, 8);
  b.as("Ceiling duct", R::duct).box(200, 1000, 2000, 6800, 1500, 2200);
  b.as("Left wheel housing", R::structure).box(600, 80, 40, 900, 360, 800);
  b.as("Right wheel housing", R::structure).box(600, 2140, 40, 900, 2420, 800);
  b.wheel("Left front wheel", 800, 80, 0, 110, 80, -50, 70);
  b.wheel("Right front wheel", 800, 2420, 0, 110, 80, 2550, 70);
  b.wheel("Left rear wheel", 6200, 80, 0, 110, 80, -50, 70);
  b.wheel("Right rear wheel", 6200, 2420, 0, 110, 80, 2550, 70);
  if (b.ui) b.as("Ceiling HV junction box", R::electrical).box(4500, 1150, 1500, 4700, 1350, 2000);
}
void fill_bld_house(DemoBuild& b) {
  b.hull(0, 3600, 3200, 2400, 40, true);
  b.as("Boiler").box(80, 80, 40, 480, 480, 900);
  b.as("Circulation pump").box(80, 80, 40, 400, 240, 400);
  b.as("Hot water tank", R::tank).box(1480, 80, 40, 2000, 480, 700);
  b.as("Distribution board", R::electrical).box(80, 2400, 40, 280, 3120, 1800);
  b.as("Storage shelf", R::furniture).box(1880, 2400, 40, 2400, 3120, 1600);
  b.as("Water supply pump").box(600, 80, 40, 1000, 360, 500);
  b.as("Sewage sump", R::tank).box(700, 2080, 40, 900, 2280, 400);
  b.as("Washing machine stand", R::structure).box(2000, 80, 40, 2800, 900, 180);
  b.as("Storage floor step", R::structure).box(2000, 1800, 40, 3400, 3100, 180);
  b.as("Ceiling beam", R::structure).box(80, 2800, 2000, 3400, 3120, 2200);
  if (b.ui) b.as("Washing machine").box(1500, 1700, 40, 1850, 2300, 900);
}
void fill_bld_apt(DemoBuild& b) {
  b.as("Foundation slab", R::structure).box(0, 0, 0, 1500, 1500, 40);
  b.as("Shaft west wall", R::structure).box(0, 0, 0, 40, 1500, 5000);
  b.as("Shaft east wall", R::structure).box(1460, 0, 0, 1500, 1500, 5000);
  b.as("Shaft south wall", R::structure).box(0, 0, 0, 1500, 40, 5000);
  b.as("Shaft north wall", R::structure).box(0, 1460, 0, 1500, 1500, 5000);
  for (int i = 0; i < 5; ++i) {
    double z = 40 + i * 900;
    const std::string fl = "Level " + std::to_string(i + 1) + " ";
    b.as(fl + "meter cabinet", R::electrical).box(80, 80, z, 400, 400, z + 200);
    b.as(fl + "fire hydrant cabinet").box(80, 1100, z, 400, 1420, z + 200);
    b.as(fl + "electrical cabinet", R::electrical).box(1100, 80, z, 1420, 400, z + 200);
    b.as(fl + "valve cabinet").box(400, 80, z + 400, 700, 200, z + 800);
  }
  b.as("Existing sewage riser", R::duct).cyl_z(500, 500, 40, 40, 4800);
  b.as("Existing water supply riser", R::duct).cyl_z(900, 750, 40, 25, 4800);
}
void fill_bld_factory(DemoBuild& b) {
  b.hull(0, 4400, 3600, 2800, 40, true);
  b.as("Transformer", R::electrical).box(80, 80, 40, 900, 900, 1600);
  b.as("Air compressor").box(1200, 80, 40, 2200, 900, 1400);
  b.as("High voltage switchboard", R::electrical).box(2500, 80, 40, 3400, 700, 1800);
  b.as("Air tank", R::tank).box(80, 2400, 40, 800, 3400, 1200);
  b.as("CNC machining centre").box(3000, 1500, 40, 4200, 2100, 900);
  b.as("Distribution board A", R::electrical).box(80, 1600, 40, 360, 2000, 800);
  b.as("Distribution board B", R::electrical).box(2920, 1600, 40, 3200, 2000, 800);
  b.as("Air dryer").cyl_z(600, 400, 40, 60, 400);
  b.cyl_z(600, 2200, 40, 60, 400);
  b.as("Pipe hanger", R::structure).row_x(400, 3200, 1800, 300, 200, 80, 500, 7);
  if (b.ui) b.as("HV cable entry cabinet", R::electrical).box(2600, 300, 1800, 2800, 500, 2250);
}
void fill_bld_office(DemoBuild& b) {
  b.hull(0, 4800, 3600, 2800, 40, true);
  b.as("Desk row A", R::furniture).row_x(200, 200, 40, 500, 400, 700, 700, 6);
  b.as("Desk row B", R::furniture).row_x(200, 3000, 40, 500, 400, 700, 700, 6);
  b.as("Ceiling HVAC duct", R::duct).box(200, 1700, 2200, 4600, 2100, 2400);
  b.as("Ceiling beam", R::structure).box(200, 200, 2200, 4600, 600, 2400);
  b.as("Communication rack", R::electrical).box(80, 1400, 40, 400, 2200, 1200);
  b.as("Printer").box(2000, 1400, 40, 2800, 2200, 900);
  if (b.ui) {
    b.as("Distribution board", R::electrical).box(300, 40, 1100, 500, 200, 1900);
    b.as("Wall lighting", R::electrical).box(4300, 40, 2110, 4500, 200, 2190);
  }
}

uint64_t xs64_demo(uint64_t* s) {
  uint64_t x = *s;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return *s = x;
}

void shake_demo(DemoBuild& b, uint64_t seed) {
  if (b.ax1 < b.ax0) return;
  uint64_t s = seed ^ 0x9E3779B97F4A7C15ULL;
  if (!s) s = 1;
  auto u = [&]() { return (xs64_demo(&s) >> 11) * (1.0 / 9007199254740992.0); };
  const int n_eq = 1 + static_cast<int>(xs64_demo(&s) % 3);
  for (int i = 0; i < n_eq; ++i) {
    double sx = 50 + u() * 90, sy = 50 + u() * 90, sz = 40 + u() * 80;
    double span_x = std::max(1.0, b.ax1 - b.ax0 - sx - 80);
    double span_y = std::max(1.0, b.ay1 - b.ay0 - sy - 80);
    double span_z = std::max(1.0, b.az1 - b.az0 - sz - 80);
    double x = b.ax0 + 40 + u() * span_x;
    double y = b.ay0 + 40 + u() * span_y;
    double z = b.az0 + 40 + u() * span_z;
    b.box(x, y, z, x + sx, y + sy, z + sz);
  }
  // NOTE: extra slabs stand in for tray/hole jitter; boolean cut if C-ZONE misses penetrations
  const int n_tray = 1 + static_cast<int>(xs64_demo(&s) % 2);
  for (int i = 0; i < n_tray; ++i) {
    double y = b.ay0 + 80 + u() * std::max(1.0, b.ay1 - b.ay0 - 160);
    double z = b.az0 + 40 + u() * std::max(1.0, b.az1 - b.az0 - 120);
    b.box(b.ax0 + 40, y, z, b.ax1 - 40, y + 40, z + 40);
  }
}
}  // namespace
#endif

bool write_demo_scene_step(const std::string& path, const std::string& kind, std::string* err,
                          uint64_t seed, bool ui) {
#ifndef OBRUSSA_HAS_OCCT
  (void)path;
  (void)kind;
  (void)seed;
  (void)ui;
  if (err) *err = "OCCT_DISABLED";
  return false;
#else
  if (kind.empty() || kind == "demo") return write_demo_compartment_step(path, err, ui);
  if (!find_demo_scene(kind.c_str())) {
    if (err) *err = "unknown demo kind";
    return false;
  }
  ensure_occt_env();
  DemoBuild b;
  b.ui = ui;
  if (kind == "ship_tanker")
    fill_ship_tanker(b);
  else if (kind == "ship_ferry")
    fill_ship_ferry(b);
  else if (kind == "ship_workboat")
    fill_ship_workboat(b);
  else if (kind == "ship_naval")
    fill_ship_naval(b);
  else if (kind == "car_sedan")
    fill_car_sedan(b);
  else if (kind == "car_ev")
    fill_car_ev(b);
  else if (kind == "car_truck")
    fill_car_truck(b);
  else if (kind == "car_bus")
    fill_car_bus(b);
  else if (kind == "bld_house")
    fill_bld_house(b);
  else if (kind == "bld_apt")
    fill_bld_apt(b);
  else if (kind == "bld_factory")
    fill_bld_factory(b);
  else if (kind == "bld_office")
    fill_bld_office(b);
  else {
    if (err) *err = "unknown demo kind";
    return false;
  }
  if (ui) {
    detail_pass(b, kind);
    return write_named_step(b, path, err);
  }
  shake_demo(b, seed);
  return write_shape_step(b.c, path, err);
#endif
}

bool write_holed_box_step(const std::string& path, std::string* err) {
#ifndef OBRUSSA_HAS_OCCT
  (void)path;
  if (err) *err = "OCCT_DISABLED";
  return false;
#else
  ensure_occt_env();
  TopoDS_Shape box =
      BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), kHoledBoxLen, kHoledBoxWid, kHoledBoxWid).Shape();
  TopoDS_Shape holed = cut_through_x(box, kHoledBoxWid * 0.5, kHoledBoxWid * 0.5, kHoledBoxHoleR, -10,
                                     kHoledBoxLen + 20);
  if (holed.IsNull()) {
    if (err) *err = "holed box cut failed";
    return false;
  }
  return write_shape_step(holed, path, err);
#endif
}

bool write_cavity_box_step(const std::string& path, std::string* err) {
#ifndef OBRUSSA_HAS_OCCT
  (void)path;
  if (err) *err = "OCCT_DISABLED";
  return false;
#else
  ensure_occt_env();
  TopoDS_Shape outer =
      BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), kCavityOuter, kCavityOuter, kCavityOuter).Shape();
  TopoDS_Shape inner =
      BRepPrimAPI_MakeBox(gp_Pnt(kCavityPad, kCavityPad, kCavityPad),
                          gp_Pnt(kCavityPad + kCavityInner, kCavityPad + kCavityInner,
                                 kCavityPad + kCavityInner))
          .Shape();
  BRepAlgoAPI_Cut cut(outer, inner);
  cut.Build();
  if (!cut.IsDone() || cut.Shape().IsNull()) {
    if (err) *err = "cavity cut failed";
    return false;
  }
  return write_shape_step(cut.Shape(), path, err);
#endif
}

std::string box_brep_local(Vec3 size) {
#ifndef OBRUSSA_HAS_OCCT
  (void)size;
  return {};
#else
  if (size.x <= 0 || size.y <= 0 || size.z <= 0) return {};
  try {
    Vec3 h = size * 0.5;
    BRepPrimAPI_MakeBox mk(gp_Pnt(-h.x, -h.y, -h.z), gp_Pnt(h.x, h.y, h.z));
    return shape_to_brep(mk.Shape());
  } catch (...) {
    return {};
  }
#endif
}

std::string cyl_brep_local(double r, double h) {
#ifndef OBRUSSA_HAS_OCCT
  (void)r;
  (void)h;
  return {};
#else
  if (r <= 0 || h <= 0) return {};
  try {
    gp_Ax2 ax(gp_Pnt(0, 0, -h * 0.5), gp_Dir(0, 0, 1));
    BRepPrimAPI_MakeCylinder mk(ax, r, h);
    return shape_to_brep(mk.Shape());
  } catch (...) {
    return {};
  }
#endif
}

CapsuleBrepDist capsule_brep_dist(const Document& d, const Instance& inst, Vec3 a, Vec3 b,
                                  double radius_mm) {
  CapsuleBrepDist out;
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)inst;
  (void)a;
  (void)b;
  (void)radius_mm;
  return out;
#else
  try {
    TopoDS_Shape body = body_world_shape(d, inst);
    if (body.IsNull()) return out;
    TopoDS_Shape probe;
    if ((b - a).length2() < kEpsGeom) {
      probe = BRepBuilderAPI_MakeVertex(gp_Pnt(a.x, a.y, a.z)).Shape();
    } else {
      BRepBuilderAPI_MakeEdge mk(gp_Pnt(a.x, a.y, a.z), gp_Pnt(b.x, b.y, b.z));
      if (!mk.IsDone()) return out;
      probe = mk.Edge();
    }
    if (probe.IsNull()) return out;
    // NOTE: edge vs BRep (no MakePipeShell); InnerSolution covers in-solid
    auto h = extrema_hit(probe, body);
    if (h.timed_out) {
      out.timed_out = true;
      return out;
    }
    if (!h.done) return out;
    if (h.inner) {
      out.ok = true;
      out.surface_mm = -radius_mm;
      return out;
    }
    if (h.nsol < 1) return out;
    out.ok = true;
    out.surface_mm = h.value - radius_mm;
    return out;
  } catch (...) {
    return out;
  }
#endif
}

SweepResult sweep_run_solid(const std::vector<Segment>& segs, double od_mm) {
  SweepResult r;
#ifndef OBRUSSA_HAS_OCCT
  (void)segs;
  (void)od_mm;
  r.code = "OCCT_DISABLED";
  return r;
#else
  if (od_mm <= 0) {
    r.code = "SWEEP";
    return r;
  }
  std::vector<Segment> use;
  for (auto& s : segs)
    if ((s.b - s.a).length2() >= 1e-12) use.push_back(s);
  if (use.empty()) {
    r.code = "SWEEP_EMPTY";
    return r;
  }
  try {
    const double rad = od_mm / 2.0;
    auto mk_solid = [&](const std::vector<Segment>& sp) -> TopoDS_Shape {
      if (sp.empty()) return {};
      Vec3 dir0 = sp.front().b - sp.front().a;
      TopoDS_Wire spine = spine_of(sp);
      if (spine.IsNull()) return {};
      TopoDS_Wire profile = circle_profile(sp.front().a, dir0, rad);
      if (profile.IsNull()) return {};
      const BRepBuilderAPI_TransitionMode modes[] = {
          BRepBuilderAPI_RoundCorner, BRepBuilderAPI_RightCorner, BRepBuilderAPI_Transformed};
      for (auto mode : modes) {
        TopoDS_Shape sh = try_pipe_shell(spine, profile, mode);
        if (!sh.IsNull()) return sh;
      }
      BRepOffsetAPI_MakePipe pipe(spine, profile);
      if (pipe.IsDone() && !pipe.Shape().IsNull()) return pipe.Shape();
      return {};
    };
    TopoDS_Shape solid;
    try {
      solid = mk_solid(use);
    } catch (...) {
    }
    if (solid.IsNull()) {
      try {
        solid = mk_solid(fillet_elbow_spine(use));
      } catch (...) {
      }
    } else {
      bool want_torus = false;
      for (auto& s : use)
        if (s.kind == SegmentKind::elbow && std::abs(s.elbow_deg - 90) < 1) want_torus = true;
      if (want_torus) {
        try {
          auto blob0 = shape_to_brep(solid);
          if (!brep_has_torus(blob0)) {
            TopoDS_Shape tor = mk_solid(fillet_elbow_spine(use));
            if (!tor.IsNull() && brep_has_torus(shape_to_brep(tor))) solid = std::move(tor);
          }
        } catch (...) {
        }
      }
    }
    if (solid.IsNull()) {
      r.code = "SWEEP";
      return r;
    }
    r.brep = shape_to_brep(solid);
    r.ok = !r.brep.empty();
    if (!r.ok) r.code = "SWEEP";
    return r;
  } catch (...) {
    r.code = "SWEEP";
    return r;
  }
#endif
}

bool brep_has_geom_torus(const std::string& blob) {
#ifndef OBRUSSA_HAS_OCCT
  (void)blob;
  return false;
#else
  if (blob.empty()) return false;
  try {
    TopoDS_Shape sh = brep_to_shape(blob);
    if (sh.IsNull()) return false;
    for (TopExp_Explorer ex(sh, TopAbs_FACE); ex.More(); ex.Next()) {
      BRepAdaptor_Surface s(TopoDS::Face(ex.Current()));
      if (s.GetType() == GeomAbs_Torus) return true;
    }
  } catch (...) {
  }
  return false;
#endif
}

bool brep_has_torus(const std::string& blob) {
#ifndef OBRUSSA_HAS_OCCT
  (void)blob;
  return false;
#else
  if (blob.empty()) return false;
  try {
    TopoDS_Shape sh = brep_to_shape(blob);
    if (sh.IsNull()) return false;
    for (TopExp_Explorer ex(sh, TopAbs_FACE); ex.More(); ex.Next()) {
      BRepAdaptor_Surface s(TopoDS::Face(ex.Current()));
      // NOTE: PipeShell 90° is SurfaceOfRevolution, not GeomAbs_Torus (elbow_torus.log).
      if (s.GetType() == GeomAbs_Torus || s.GetType() == GeomAbs_SurfaceOfRevolution) return true;
    }
  } catch (...) {
  }
  return false;
#endif
}

BrepBrepDist brep_brep_dist(const Document& d, const std::string& id_a, const std::string& id_b) {
  BrepBrepDist out;
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)id_a;
  (void)id_b;
  return out;
#else
  auto ia = d.brep.find(id_a), ib = d.brep.find(id_b);
  if (ia == d.brep.end() || ib == d.brep.end() || ia->second.empty() || ib->second.empty())
    return out;
  try {
    TopoDS_Shape a = brep_to_shape(ia->second);
    TopoDS_Shape b = brep_to_shape(ib->second);
    if (a.IsNull() || b.IsNull()) return out;
    auto h = extrema_hit(a, b);
    if (h.timed_out) {
      out.timed_out = true;
      return out;
    }
    if (!h.done) return out;
    if (h.inner) {
      out.ok = true;
      out.inner = true;
      out.mm = 0;
      return out;
    }
    if (h.nsol < 1) return out;
    out.ok = true;
    out.mm = h.value;
    return out;
  } catch (...) {
    return out;
  }
#endif
}

BrepBrepDist brep_inst_dist(const Document& d, const std::string& shape_id, const Instance& inst) {
  BrepBrepDist out;
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)shape_id;
  (void)inst;
  return out;
#else
  auto ia = d.brep.find(shape_id);
  if (ia == d.brep.end() || ia->second.empty()) return out;
  try {
    TopoDS_Shape a = brep_to_shape(ia->second);
    TopoDS_Shape b = body_world_shape(d, inst);
    if (a.IsNull() || b.IsNull()) return out;
    auto h = extrema_hit(a, b);
    if (h.timed_out) {
      out.timed_out = true;
      return out;
    }
    if (!h.done) return out;
    if (h.inner) {
      out.ok = true;
      out.inner = true;
      out.mm = 0;
      return out;
    }
    if (h.nsol < 1) return out;
    out.ok = true;
    out.mm = h.value;
    return out;
  } catch (...) {
    return out;
  }
#endif
}

BrepBrepDist inst_inst_dist(const Document& d, const Instance& a, const Instance& b) {
  BrepBrepDist out;
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)a;
  (void)b;
  return out;
#else
  try {
    TopoDS_Shape sa = body_world_shape(d, a);
    TopoDS_Shape sb = body_world_shape(d, b);
    if (sa.IsNull() || sb.IsNull()) return out;
    auto h = extrema_hit(sa, sb);
    if (h.timed_out) {
      out.timed_out = true;
      return out;
    }
    if (!h.done) return out;
    if (h.inner) {
      out.ok = true;
      out.inner = true;
      out.mm = 0;
      return out;
    }
    if (h.nsol < 1) return out;
    out.ok = true;
    out.mm = h.value;
    return out;
  } catch (...) {
    return out;
  }
#endif
}

bool brep_contains_point(const Document& d, const Instance& inst, Vec3 p) {
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)inst;
  (void)p;
  return false;
#else
  // A primitive's BRep is the centred box or z-cylinder inside box_size (box_brep_local,
  // cyl_brep_local), so a point clear of that local box is outside without building the shape. The
  // margin covers the classifier tolerance and a rotation rigid only to xform_rigid's 1e-6.
  if (auto b = d.bodies.find(inst.body_id);
      b != d.bodies.end() && b->second.origin == BodyOrigin::primitive) {
    const Vec3 h = b->second.box_size * 0.5, q = inst.xform.inverse_apply(p);
    const double m = 1e-3 + 1e-5 * q.length();
    if (h.x > 0 && h.y > 0 && h.z > 0 &&
        (std::abs(q.x) > h.x + m || std::abs(q.y) > h.y + m || std::abs(q.z) > h.z + m))
      return false;
  }
  try {
    TopoDS_Shape sh = body_world_shape(d, inst);
    if (sh.IsNull()) return false;
    BRepClass3d_SolidClassifier cls(sh);
    cls.Perform(gp_Pnt(p.x, p.y, p.z), 1.0e-6);
    return cls.State() == TopAbs_IN || cls.State() == TopAbs_ON;
  } catch (...) {
    return false;
  }
#endif
}

AxisSolid brep_axis_solid(const Document& d, const Instance& inst) {
  AxisSolid out;
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)inst;
  return out;
#else
  // The world axis a direction lies on, when it leaves the other two components at zero.
  auto on_axis = [](const gp_Dir& n) {
    const double c[3] = {std::abs(n.X()), std::abs(n.Y()), std::abs(n.Z())};
    int k = 0;
    for (int i = 1; i < 3; ++i)
      if (c[i] > c[k]) k = i;
    for (int i = 0; i < 3; ++i)
      if (i != k && c[i] > 1e-12) return -1;
    return k;
  };
  try {
    TopoDS_Shape sh = body_world_shape(d, inst);
    if (sh.IsNull()) return out;
    int nsol = 0;
    for (TopExp_Explorer ex(sh, TopAbs_SOLID); ex.More(); ex.Next()) ++nsol;
    if (nsol != 1) return out;
    std::vector<double> off[3];
    int nface = 0, ncyl = 0;
    gp_Cylinder cyl;
    for (TopExp_Explorer ex(sh, TopAbs_FACE); ex.More(); ex.Next()) {
      ++nface;
      BRepAdaptor_Surface s(TopoDS::Face(ex.Current()));
      if (s.GetType() == GeomAbs_Cylinder) {
        cyl = s.Cylinder();
        ++ncyl;
        continue;
      }
      if (s.GetType() != GeomAbs_Plane) return out;
      const gp_Pln pl = s.Plane();
      const int k = on_axis(pl.Axis().Direction());
      if (k < 0) return out;
      const gp_Pnt o = pl.Location();
      off[k].push_back(k == 0 ? o.X() : k == 1 ? o.Y() : o.Z());
    }
    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    // Two parallel planes a positive distance apart bound the solid along axis k.
    auto slab = [&](int k) {
      if (off[k].size() != 2 || std::abs(off[k][0] - off[k][1]) <= 1e-9) return false;
      lo[k] = std::min(off[k][0], off[k][1]);
      hi[k] = std::max(off[k][0], off[k][1]);
      return true;
    };
    if (nface == 6 && ncyl == 0) {
      // One closed shell of six faces, a pair of planes on each axis: the box between them.
      for (int k = 0; k < 3; ++k)
        if (!slab(k)) return out;
      out.kind = 1;
    } else if (nface == 3 && ncyl == 1) {
      // The lateral face and two caps across its axis: a full turn, or the shell would not close.
      const int k = on_axis(cyl.Axis().Direction());
      if (k < 0 || !slab(k)) return out;
      const gp_Pnt p = cyl.Axis().Location();
      const double pc[3] = {p.X(), p.Y(), p.Z()};
      out.r = cyl.Radius();
      for (int i = 0; i < 3; ++i) {
        if (i == k) continue;
        lo[i] = pc[i] - out.r;
        hi[i] = pc[i] + out.r;
      }
      out.kind = 2;
      out.axis = k;
      out.c = Vec3{pc[0], pc[1], pc[2]};
    } else {
      return out;
    }
    out.box.mn = Vec3{lo[0], lo[1], lo[2]};
    out.box.mx = Vec3{hi[0], hi[1], hi[2]};
    return out;
  } catch (...) {
    return AxisSolid{};
  }
#endif
}

bool paint_occupancy_brep(const Document& d, const Instance& inst, Occupancy* g, double inflate,
                          uint16_t cheap_milli) {
#ifndef OBRUSSA_HAS_OCCT
  (void)d;
  (void)inst;
  (void)g;
  (void)inflate;
  (void)cheap_milli;
  return false;
#else
  if (!g) return false;
  try {
    TopoDS_Shape sh = body_world_shape(d, inst);
    if (sh.IsNull()) return false;
    Aabb box = instance_aabb(d, inst);
    if (!box.valid()) return false;
    int nface = 0;
    for (TopExp_Explorer ex(sh, TopAbs_FACE); ex.More(); ex.Next()) ++nface;
    // 6-face box: AABB in/out == B-Rep. Class3d on G10×8k boxes was ~180s/Recommend.
    const bool boxish = nface == 6;
    BRepClass3d_SolidClassifier cls;
    if (!boxish) cls.Load(sh);
    const int rad = inflate <= 0 ? 0 : static_cast<int>(std::ceil(inflate / g->cell - 1e-12));
    int x0, y0, z0, x1, y1, z1;
    g->world_to_cell(box.mn, &x0, &y0, &z0);
    g->world_to_cell(box.mx, &x1, &y1, &z1);
    x0 = std::max(0, x0);
    y0 = std::max(0, y0);
    z0 = std::max(0, z0);
    x1 = std::min(g->nx - 1, x1);
    y1 = std::min(g->ny - 1, y1);
    z1 = std::min(g->nz - 1, z1);
    if (x0 > x1 || y0 > y1 || z0 > z1) return false;
    std::vector<int> cores;
    std::vector<uint8_t> tess_solid;
    std::vector<uint8_t> tess_surf;
    if (!boxish) {
      auto bit = d.bodies.find(inst.body_id);
      TessMesh mesh;
      if (bit != d.bodies.end())
        mesh = tessellate_body(d, bit->second, inst, std::max(g->cell, 0.5));
      if (mesh.idx.size() >= 3) {
        const int w = x1 - x0 + 1, h = y1 - y0 + 1, dpth = z1 - z0 + 1;
        tess_solid.assign(static_cast<size_t>(w) * h * dpth, 1);
        std::vector<uint8_t> surf(tess_solid.size(), 0), reach(tess_solid.size(), 0);
        auto tidx = [&](int x, int y, int z) {
          return (x - x0) + w * ((y - y0) + h * (z - z0));
        };
        for (size_t t = 0; t + 2 < mesh.idx.size(); t += 3) {
          auto vert = [&](uint32_t i) -> Vec3 {
            size_t o = static_cast<size_t>(i) * 3;
            if (o + 2 >= mesh.xyz.size()) return {};
            return {mesh.xyz[o], mesh.xyz[o + 1], mesh.xyz[o + 2]};
          };
          Aabb tri;
          tri.expand(vert(mesh.idx[t]));
          tri.expand(vert(mesh.idx[t + 1]));
          tri.expand(vert(mesh.idx[t + 2]));
          int tx0, ty0, tz0, tx1, ty1, tz1;
          g->world_to_cell(tri.mn, &tx0, &ty0, &tz0);
          g->world_to_cell(tri.mx, &tx1, &ty1, &tz1);
          tx0 = std::max(x0, tx0);
          ty0 = std::max(y0, ty0);
          tz0 = std::max(z0, tz0);
          tx1 = std::min(x1, tx1);
          ty1 = std::min(y1, ty1);
          tz1 = std::min(z1, tz1);
          for (int z = tz0; z <= tz1; ++z)
            for (int y = ty0; y <= ty1; ++y)
              for (int x = tx0; x <= tx1; ++x)
                surf[static_cast<size_t>(tidx(x, y, z))] = 1;
        }
        std::vector<int> q;
        auto seed = [&](int x, int y, int z) {
          if (x < x0 || x > x1 || y < y0 || y > y1 || z < z0 || z > z1) return;
          size_t i = static_cast<size_t>(tidx(x, y, z));
          if (surf[i] || reach[i]) return;
          reach[i] = 1;
          q.push_back(static_cast<int>(i));
        };
        for (int y = y0; y <= y1; ++y)
          for (int x = x0; x <= x1; ++x) {
            seed(x, y, z0);
            seed(x, y, z1);
          }
        for (int z = z0; z <= z1; ++z)
          for (int x = x0; x <= x1; ++x) {
            seed(x, y0, z);
            seed(x, y1, z);
          }
        for (int z = z0; z <= z1; ++z)
          for (int y = y0; y <= y1; ++y) {
            seed(x0, y, z);
            seed(x1, y, z);
          }
        while (!q.empty()) {
          int i = q.back();
          q.pop_back();
          int x = x0 + i % w;
          int y = y0 + (i / w) % h;
          int z = z0 + i / (w * h);
          seed(x - 1, y, z);
          seed(x + 1, y, z);
          seed(x, y - 1, z);
          seed(x, y + 1, z);
          seed(x, y, z - 1);
          seed(x, y, z + 1);
        }
        tess_surf = surf;
        for (size_t i = 0; i < tess_solid.size(); ++i)
          tess_solid[i] = static_cast<uint8_t>(surf[i] || !reach[i]);
      }
    }
    for (int z = z0; z <= z1; ++z)
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
          if (boxish) {
            cores.push_back(g->idx(x, y, z));
            continue;
          }
          if (!tess_solid.empty()) {
            int w = x1 - x0 + 1, h = y1 - y0 + 1;
            size_t ti = static_cast<size_t>((x - x0) + w * ((y - y0) + h * (z - z0)));
            if (!tess_solid[ti]) continue;
            // NOTE: full-grid Class3d at 2 mm × holed box misses 8s; surf + 2-stride interior, inflate fills gaps.
            const bool on_surf = !tess_surf.empty() && tess_surf[ti];
            if (!on_surf && ((x - x0) % 2 || (y - y0) % 2 || (z - z0) % 2)) continue;
          }
          Vec3 p = g->cell_center(x, y, z);
          cls.Perform(gp_Pnt(p.x, p.y, p.z), 1.0e-6);
          auto st = cls.State();
          if (st == TopAbs_IN || st == TopAbs_ON) cores.push_back(g->idx(x, y, z));
        }
    const int nxn = g->nx * g->ny;
    for (int i : cores) {
      int x = i % g->nx;
      int y = (i / g->nx) % g->ny;
      int z = i / nxn;
      if (cheap_milli) {
        size_t ii = static_cast<size_t>(i);
        if (g->blocked[ii]) continue;
        if (cheap_milli < g->cost_milli[ii]) g->cost_milli[ii] = cheap_milli;
        if (cheap_milli < g->min_cost_milli) g->min_cost_milli = cheap_milli;
        continue;
      }
      if (rad <= 0) {
        g->blocked[static_cast<size_t>(i)] = 1;
        continue;
      }
      for (int dz = -rad; dz <= rad; ++dz)
        for (int dy = -rad; dy <= rad; ++dy)
          for (int dx = -rad; dx <= rad; ++dx) {
            int xx = x + dx, yy = y + dy, zz = z + dz;
            if (!g->in(xx, yy, zz)) continue;
            g->blocked[static_cast<size_t>(g->idx(xx, yy, zz))] = 1;
          }
    }
    return true;
  } catch (...) {
    return false;
  }
#endif
}

int count_brep_faces(const std::string& blob) {
#ifndef OBRUSSA_HAS_OCCT
  (void)blob;
  return 0;
#else
  if (blob.empty()) return 0;
  try {
    TopoDS_Shape sh = brep_to_shape(blob);
    if (sh.IsNull()) return 0;
    int n = 0;
    for (TopExp_Explorer ex(sh, TopAbs_FACE); ex.More(); ex.Next()) ++n;
    return n;
  } catch (...) {
    return 0;
  }
#endif
}

int count_doc_faces(const Document& d) {
  int n = 0;
  for (auto& kv : d.brep) n += count_brep_faces(kv.second);
  return n;
}

std::string persist_brep_blob(const std::string& blob) {
#ifdef OBRUSSA_HAS_OCCT
  return persist_live(blob);
#else
  return blob;
#endif
}

void persist_doc_breps(Document* d) {
#ifdef OBRUSSA_HAS_OCCT
  if (!d) return;
  for (auto& kv : d->brep) kv.second = persist_live(kv.second);
  g_live.clear();
#else
  (void)d;
#endif
}

void release_live_breps() {
#ifdef OBRUSSA_HAS_OCCT
  g_live.clear();
#endif
}

bool scale_brep_blob(std::string* blob, double k) {
  if (!blob || blob->empty()) return true;
  if (std::abs(k - 1.0) < 1e-15) return true;
#ifdef OBRUSSA_HAS_OCCT
  try {
    TopoDS_Shape sh = brep_to_shape(*blob);
    if (sh.IsNull()) return false;
    gp_Trsf tr;
    tr.SetScale(gp_Pnt(0, 0, 0), k);
    BRepBuilderAPI_Transform xf(sh, tr, true);
    if (!xf.IsDone() || xf.Shape().IsNull()) return false;
    *blob = shape_to_brep(xf.Shape());
    return true;
  } catch (...) {
    return false;
  }
#else
  (void)k;
  return false;
#endif
}

}  // namespace obrussa
