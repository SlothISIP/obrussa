#include "obrussa/json.h"
#include <cctype>
#include <charconv>
#include <cmath>
#include <sstream>

namespace obrussa {
namespace {

struct Parser {
  std::string_view s;
  size_t i = 0;
  std::string* err = nullptr;
  void fail(const char* m) {
    if (err && err->empty()) *err = m;
  }
  void skip() {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  }
  bool eat(char c) {
    skip();
    if (i < s.size() && s[i] == c) {
      ++i;
      return true;
    }
    return false;
  }
  Json parse_value();
  Json parse_object();
  Json parse_array();
  Json parse_string();
  Json parse_number();
};

Json Parser::parse_string() {
  if (!eat('"')) {
    fail("string: expected quote");
    return {};
  }
  std::string out;
  while (i < s.size()) {
    char c = s[i++];
    if (c == '"') return Json::str(out);
    if (c == '\\' && i < s.size()) {
      char e = s[i++];
      switch (e) {
        case '"':
        case '\\':
        case '/':
          out.push_back(e);
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'r':
          out.push_back('\r');
          break;
        default:
          out.push_back(e);
          break;
      }
    } else {
      out.push_back(c);
    }
  }
  fail("unterminated string");
  return {};
}

Json Parser::parse_number() {
  skip();
  size_t start = i;
  if (i < s.size() && s[i] == '-') ++i;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
  if (i < s.size() && s[i] == '.') {
    ++i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
  }
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
  }
  try {
    return Json::number(std::stod(std::string(s.substr(start, i - start))));
  } catch (...) {
    fail("bad number");
    return {};
  }
}

Json Parser::parse_array() {
  if (!eat('[')) {
    fail("array: expected [");
    return {};
  }
  Json j = Json::arr();
  skip();
  if (eat(']')) return j;
  for (;;) {
    j.a.push_back(parse_value());
    skip();
    if (eat(']')) return j;
    if (!eat(',')) {
      fail("array: expected comma");
      return j;
    }
  }
}

Json Parser::parse_object() {
  if (!eat('{')) {
    fail("object: expected {");
    return {};
  }
  Json j = Json::obj();
  skip();
  if (eat('}')) return j;
  for (;;) {
    Json k = parse_string();
    if (!eat(':')) fail("object: expected colon");
    j.o[k.s] = parse_value();
    skip();
    if (eat('}')) return j;
    if (!eat(',')) {
      fail("object: expected comma");
      return j;
    }
  }
}

Json Parser::parse_value() {
  skip();
  if (i >= s.size()) {
    fail("unexpected end");
    return {};
  }
  char c = s[i];
  if (c == '"') return parse_string();
  if (c == '{') return parse_object();
  if (c == '[') return parse_array();
  if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
  if (s.substr(i, 4) == "true") {
    i += 4;
    return Json::boolean(true);
  }
  if (s.substr(i, 5) == "false") {
    i += 5;
    return Json::boolean(false);
  }
  if (s.substr(i, 4) == "null") {
    i += 4;
    return Json::nil();
  }
  fail("bad value");
  return {};
}

// A number that is not an integer is written as the shortest text that reads back to the same double. The stream default keeps six
// significant digits, which moved a stored coordinate by up to 5e-3 mm: through the saved document, the journal that undo and redo
// replay, and the IPC answers the UI's replica is built from.
void dump_impl(const Json& j, std::ostringstream& o) {
  switch (j.kind) {
    case Json::NIL:
      o << "null";
      break;
    case Json::BOOL:
      o << (j.b ? "true" : "false");
      break;
    case Json::NUM: {
      if (std::isfinite(j.n) && std::floor(j.n) == j.n && std::abs(j.n) < 1e15) {
        o << static_cast<long long>(j.n);
      } else if (std::isfinite(j.n)) {
        char buf[40];
        const auto r = std::to_chars(buf, buf + sizeof buf, j.n);
        o.write(buf, r.ptr - buf);
      } else {
        o << j.n;
      }
      break;
    }
    case Json::STR: {
      o << '"';
      for (char c : j.s) {
        if (c == '"' || c == '\\') {
          o << '\\' << c;
        } else if (c == '\n') {
          o << "\\n";
        } else if (c == '\r') {
          o << "\\r";
        } else if (c == '\t') {
          o << "\\t";
        } else {
          o << c;
        }
      }
      o << '"';
      break;
    }
    case Json::ARR: {
      o << '[';
      for (size_t i = 0; i < j.a.size(); ++i) {
        if (i) o << ',';
        dump_impl(j.a[i], o);
      }
      o << ']';
      break;
    }
    case Json::OBJ: {
      o << '{';
      bool first = true;
      for (auto& kv : j.o) {
        if (!first) o << ',';
        first = false;
        o << '"';
        o << kv.first;
        o << "\":";
        dump_impl(kv.second, o);
      }
      o << '}';
      break;
    }
  }
}

}  // namespace

Json parse_json(std::string_view src, std::string* err) {
  Parser p;
  p.s = src;
  p.err = err;
  Json j = p.parse_value();
  p.skip();
  if (p.i != src.size()) p.fail("trailing junk");
  return j;
}

std::string dump_json(const Json& j, bool) {
  std::ostringstream o;
  dump_impl(j, o);
  return o.str();
}

}  // namespace obrussa
