#pragma once
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace obrussa {

struct Json {
  enum Kind { NIL, BOOL, NUM, STR, ARR, OBJ } kind = NIL;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::map<std::string, Json> o;

  static Json nil() { return {}; }
  static Json boolean(bool v) {
    Json j;
    j.kind = BOOL;
    j.b = v;
    return j;
  }
  static Json number(double v) {
    Json j;
    j.kind = NUM;
    j.n = v;
    return j;
  }
  static Json str(std::string v) {
    Json j;
    j.kind = STR;
    j.s = std::move(v);
    return j;
  }
  static Json arr(std::vector<Json> v = {}) {
    Json j;
    j.kind = ARR;
    j.a = std::move(v);
    return j;
  }
  static Json obj(std::map<std::string, Json> v = {}) {
    Json j;
    j.kind = OBJ;
    j.o = std::move(v);
    return j;
  }

  bool is_null() const { return kind == NIL; }
  bool has(const std::string& k) const { return kind == OBJ && o.count(k); }
  const Json& at(const std::string& k) const {
    static Json none;
    auto it = o.find(k);
    return it == o.end() ? none : it->second;
  }
  std::string as_str(const std::string& d = {}) const {
    return kind == STR ? s : d;
  }
  double as_num(double d = 0) const { return kind == NUM ? n : d; }
  bool as_bool(bool d = false) const { return kind == BOOL ? b : d; }
};

Json parse_json(std::string_view src, std::string* err = nullptr);
// Every number reads back to the same double (shortest text that does).
std::string dump_json(const Json& j, bool pretty = false);

}  // namespace obrussa
