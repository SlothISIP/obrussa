#pragma once
#include "obrussa/document.h"
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace obrussa {

struct NlRef {
  std::string role;   // "a_port" "b_port" "port" "spec" "run" "solid"
  std::string id;
  std::string label;  // port/part name, or "A name → B name" for a run
};
struct NlCmd {
  std::string cmd;  // key of nl_whitelist()
  Json payload;     // keys ⊆ nl_whitelist().at(cmd)
};
struct NlAlt {
  std::string label;
  std::vector<NlRef> refs;  // one binding: a port, or an a_port + b_port pair
};
struct NlContext {
  std::string selected_id;  // UI selection; empty = none
};
struct NlParse {
  bool ok = false;
  std::string intent;  // §3.3 name, or ""
  bool mutates = false;
  std::vector<NlCmd> cmds;          // non-empty only when ok
  std::vector<NlRef> refs;
  std::vector<NlAlt> alternatives;  // error_code == "NL_AMBIGUOUS", size >= 2
  std::string error_code;           // "" when ok
  std::string message;              // never empty
};

const std::map<std::string, std::vector<std::string>>& nl_whitelist();
NlParse parse_nl(const Document& doc, std::string_view utf8, const NlContext& ctx = {});
Json nl_to_json(const NlParse& p);

}  // namespace obrussa
