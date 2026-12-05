#include "obrussa/nl_command.h"
#include <algorithm>
#include <cstring>
#include <utility>

namespace obrussa {
namespace {

// The command window reads English sentences. A sentence is cut into words, the words of port and part names
// are found first, and a command word is looked for among the rest. No word is ever read as a length or a
// position: a word with a digit is an id, a word of a name ("pump 1"), an ordinal ("3rd"), or an error.

struct Mark {
  const char* w;
  int role;  // 1: the mention after it is A. 2: the mention after it is B. 3: the mention before it pairs with the next.
};
const Mark kMark[] = {{"from", 1},  {"to", 2},   {"into", 2}, {"onto", 2},
                      {"until", 2}, {"till", 2}, {"and", 3},  {"with", 3}};
// Words inside or before a mention that carry no name: "the outlet of the tank".
const char* const kJoin[] = {"the", "of"};
// An article before a mention. A name's own "A" ("panel A") counts only after another word of that name.
const char* const kArticle[] = {"a", "an"};

struct SysWord {
  const char* w;
  const char* w2;  // the second word of a two-word entry, else nullptr
  SystemKind sys;
};
// Two-word entries first: "waste water" is not "water".
const SysWord kSys[] = {
    {"high", "voltage", SystemKind::hv},
    {"cargo", "oil", SystemKind::fuel},
    {"waste", "water", SystemKind::water_waste},
    {"hv", nullptr, SystemKind::hv},
    {"high-voltage", nullptr, SystemKind::hv},
    {"signal", nullptr, SystemKind::lv_signal},
    {"communication", nullptr, SystemKind::lv_signal},
    {"comms", nullptr, SystemKind::lv_signal},
    {"power", nullptr, SystemKind::lv_power},
    {"fuel", nullptr, SystemKind::fuel},
    {"water", nullptr, SystemKind::water_potable},
    {"freshwater", nullptr, SystemKind::water_potable},
    {"seawater", nullptr, SystemKind::water_potable},
    {"potable", nullptr, SystemKind::water_potable},
    {"waste", nullptr, SystemKind::water_waste},
    {"wastewater", nullptr, SystemKind::water_waste},
    {"sewage", nullptr, SystemKind::water_waste},
    {"drain", nullptr, SystemKind::water_waste},
    {"drainage", nullptr, SystemKind::water_waste},
    {"air", nullptr, SystemKind::air},
    {"pneumatic", nullptr, SystemKind::air},
};

struct OrdWord {
  const char* w;
  int n;
};
const OrdWord kOrd[] = {{"first", 1}, {"second", 2},  {"third", 3},  {"fourth", 4}, {"fifth", 5},
                        {"sixth", 6}, {"seventh", 7}, {"eighth", 8}, {"ninth", 9},  {"tenth", 10}};

const char* const kLatest[] = {"last", "latest", "newest", "recent"};

// With a queue word, "do" stands in for the connect verb ("do all", "do them all"). Alone, or with a port
// name and no queue word, it is no command.
const char* const kDo[] = {"do"};

// The noun a prefer or forbid word describes ("preferred corridor", "forbidden zone") belongs to the command,
// also where a part's name holds the same word ("Corridor shelf").
const char* const kZone[] = {"corridor", "zone", "area", "region", "route", "path"};

struct IntentRow {
  const char* name;
  const char* cmd;
  bool mutates;
  bool queue;
  const char* words[14];  // whole words
};
// The first row that matches wins. The queue row also needs a recommend word or "do"; the reverify row also
// matches a verify word with "again".
const IntentRow kIntent[] = {
    {"redo", "Redo", true, false, {"redo", "re-do"}},
    {"undo", "Undo", true, false, {"undo", "revert", "cancel", "rollback"}},
    {"reverify", "Reverify", true, false, {"reverify", "re-verify", "recheck", "re-check"}},
    {"list", "ListRuns", false, false, {"list"}},
    {"why", "VerifyReport", false, false, {"why", "reason", "cause"}},
    {"verify", "VerifyReport", false, false, {"check", "verify", "inspect"}},
    {"score", "ScoreRun", false, false, {"score", "rate"}},
    {"commit", "CommitRun", true, false, {"commit", "confirm", "accept", "finalize", "finalise"}},
    {"forbid", "SetCorridor", true, false, {"forbid", "forbidden", "ban", "prohibit", "keep-out", "no-go", "exclude"}},
    {"prefer", "SetCorridor", true, false, {"prefer", "preferred", "favor", "favour"}},
    {"group", "SetRunGroup", true, false, {"redundant", "redundancy"}},
    {"queue", "RecommendQueue", true, true, {"all", "every", "everything", "each"}},
    {"recommend", "RecommendRun", true, false,
     {"recommend", "recommendation", "connect", "connection", "route", "routing", "wire", "wiring", "pipe", "piping",
      "link", "join"}},
};

struct Ent {
  std::string id;
  std::string role;
  std::string label;
  std::string spec_id;
  std::string a_port;
  std::string b_port;
  std::string redundancy_group;
  SystemKind sys = SystemKind::other;
  std::vector<std::string> toks;
};

struct Ix {
  std::vector<Ent> ports, specs, runs, solids;
  std::vector<std::string> name_vocab;
};

struct Tok {
  std::string raw;
  std::string fold;
  bool digit = false;
  bool idref = false;
  std::string id;
  std::string role;
  int ord_n = -1;
  int mark = 0;          // a kMark role when the word is one
  bool join = false;     // the, of
  bool article = false;  // a, an
  bool sys = false;      // a system word, alone or as half of a two-word one
  SystemKind sysk = SystemKind::other;
  bool name = false;  // a word of some port or part name
  bool used = false;  // taken as the command word or its noun: never part of a mention
};

struct Span {
  int lo = 0;
  int hi = 0;
  bool filter = false;
  bool idref = false;
  std::string id;
  int mark = 0;
  std::string raw;
  std::vector<std::string> stems;
};

struct Scan {
  std::vector<Span> spans;
  std::vector<SystemKind> f;
};

std::string fold_ascii(std::string_view s) {
  std::string o(s);
  for (char& c : o)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return o;
}

size_t utf8_len(const std::string& s) {
  size_t n = 0;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if ((c & 0x80) == 0) i += 1;
    else if ((c & 0xE0) == 0xC0) i += 2;
    else if ((c & 0xF0) == 0xE0) i += 3;
    else if ((c & 0xF8) == 0xF0) i += 4;
    else i += 1;
    ++n;
  }
  return n;
}

bool has_digit(const std::string& s) {
  for (unsigned char c : s)
    if (c >= '0' && c <= '9') return true;
  return false;
}

template <size_t N>
bool one_of(const char* const (&list)[N], const std::string& s) {
  for (const char* w : list)
    if (s == w) return true;
  return false;
}

int mark_role(const std::string& fold) {
  for (const auto& m : kMark)
    if (fold == m.w) return m.role;
  return 0;
}

// first … tenth, or 1st 2nd 3rd 4th … 99th.
int ordinal_token(const std::string& fold) {
  for (const auto& w : kOrd)
    if (fold == w.w) return w.n;
  const size_t n = fold.size();
  if (n < 3 || n > 4) return -1;
  const std::string suf = fold.substr(n - 2);
  if (suf != "st" && suf != "nd" && suf != "rd" && suf != "th") return -1;
  int v = 0;
  for (size_t i = 0; i + 2 < n; ++i) {
    const unsigned char c = static_cast<unsigned char>(fold[i]);
    if (c < '0' || c > '9') return -1;
    v = v * 10 + (c - '0');
  }
  return v;
}

bool vocab_has(const std::vector<std::string>& v, const std::string& s) {
  return std::binary_search(v.begin(), v.end(), s);
}

// The name word a sentence word stands for: itself, or its singular ("pumps", "boxes") when only that is a name word.
bool stem_of(const std::string& fold, const std::vector<std::string>& vocab, std::string* stem) {
  if (vocab_has(vocab, fold)) {
    *stem = fold;
    return true;
  }
  // Only a singular of three letters or more: "as" is not the plural of a name's "A".
  if (fold.size() > 3 && fold.back() == 's') {
    std::string one = fold.substr(0, fold.size() - 1);
    if (vocab_has(vocab, one)) {
      *stem = one;
      return true;
    }
    if (one.size() > 3 && one.back() == 'e') {
      one.pop_back();
      if (vocab_has(vocab, one)) {
        *stem = one;
        return true;
      }
    }
  }
  return false;
}

bool row_word(const IntentRow& in, const std::string& fold) {
  for (const char* w : in.words)
    if (w && fold == w) return true;
  return false;
}

const IntentRow* row_named(const char* name) {
  for (const auto& in : kIntent)
    if (std::strcmp(in.name, name) == 0) return &in;
  return nullptr;
}

template <class Map>
std::vector<std::string> sorted_keys(const Map& m) {
  std::vector<std::string> ids;
  ids.reserve(m.size());
  for (auto& kv : m) ids.push_back(kv.first);
  std::sort(ids.begin(), ids.end());
  return ids;
}

bool delim_at(std::string_view s, size_t i, size_t* n) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
    *n = 1;
    return true;
  }
  if (c < 128 && std::strchr(",.?!;:()[]{}\"'", c)) {
    *n = 1;
    return true;
  }
  if (i + 3 <= s.size()) {
    const unsigned char a = static_cast<unsigned char>(s[i]);
    const unsigned char b = static_cast<unsigned char>(s[i + 1]);
    const unsigned char d = static_cast<unsigned char>(s[i + 2]);
    if ((a == 0xE3 && b == 0x80 && (d == 0x81 || d == 0x82)) ||
        (a == 0xEF && b == 0xBC && (d == 0x8C || d == 0x9F || d == 0x81))) {
      *n = 3;
      return true;
    }
  }
  return false;
}

// A sentence and a name are cut the same way: at white space and at , . ? ! ; : ( ) [ ] { } " '.
std::vector<std::string> split_words(std::string_view s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    size_t n = 0;
    if (delim_at(s, i, &n)) {
      i += n;
      continue;
    }
    const size_t b = i;
    while (i < s.size() && !delim_at(s, i, &n)) ++i;
    out.emplace_back(s.substr(b, i - b));
  }
  return out;
}

// The words of a name, without the words that only tie names together ("Top of the tank" is top, tank).
std::vector<std::string> name_toks(const std::string& name) {
  std::vector<std::string> o;
  for (const std::string& w : split_words(name)) {
    std::string f = fold_ascii(w);
    if (mark_role(f) == 0 && !one_of(kJoin, f)) o.push_back(std::move(f));
  }
  std::sort(o.begin(), o.end());
  o.erase(std::unique(o.begin(), o.end()), o.end());
  return o;
}

std::string port_label(const Document& d, const std::string& id) {
  auto it = d.ports.find(id);
  if (it == d.ports.end() || it->second.name.empty()) return id;
  return it->second.name;
}

Ix build_ix(const Document& d) {
  Ix ix;
  std::vector<std::string> vocab;
  for (const auto& id : sorted_keys(d.ports)) {
    const Port& p = d.ports.find(id)->second;
    Ent e;
    e.id = id;
    e.role = "port";
    e.label = p.name.empty() ? id : p.name;
    e.spec_id = p.spec_id;
    e.sys = p.sys;
    e.toks = name_toks(p.name);
    for (auto& t : e.toks) vocab.push_back(t);
    ix.ports.push_back(std::move(e));
  }
  for (const auto& id : sorted_keys(d.specs)) {
    const Spec& s = d.specs.find(id)->second;
    Ent e;
    e.id = id;
    e.role = "spec";
    e.label = id;
    e.sys = s.sys;
    ix.specs.push_back(std::move(e));
  }
  for (const auto& id : sorted_keys(d.runs)) {
    const Run& r = d.runs.find(id)->second;
    Ent e;
    e.id = id;
    e.role = "run";
    e.label = port_label(d, r.a_port) + " → " + port_label(d, r.b_port);
    e.sys = r.sys;
    e.a_port = r.a_port;
    e.b_port = r.b_port;
    e.redundancy_group = r.redundancy_group;
    ix.runs.push_back(std::move(e));
  }
  for (const auto& id : sorted_keys(d.instances)) {
    const Instance& in = d.instances.find(id)->second;
    Ent e;
    e.id = id;
    e.role = "solid";
    e.label = in.name.empty() ? id : in.name;
    e.toks = name_toks(in.name);
    for (auto& t : e.toks) vocab.push_back(t);
    ix.solids.push_back(std::move(e));
  }
  std::sort(vocab.begin(), vocab.end());
  vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
  ix.name_vocab = std::move(vocab);
  return ix;
}

const Ent* find_ent(const std::vector<Ent>& v, const std::string& id) {
  for (auto& e : v)
    if (e.id == id) return &e;
  return nullptr;
}

std::vector<Tok> tokenize(std::string_view utf8) {
  std::vector<Tok> out;
  for (std::string& w : split_words(utf8)) {
    Tok t;
    t.fold = fold_ascii(w);
    t.raw = std::move(w);
    t.digit = has_digit(t.raw);
    t.ord_n = ordinal_token(t.fold);
    t.mark = mark_role(t.fold);
    t.join = one_of(kJoin, t.fold);
    t.article = one_of(kArticle, t.fold);
    out.push_back(std::move(t));
  }
  for (size_t i = 0; i < out.size(); ++i) {
    bool two = false;
    for (const auto& w : kSys) {
      if (!w.w2 || i + 1 >= out.size() || out[i].fold != w.w || out[i + 1].fold != w.w2) continue;
      out[i].sys = out[i + 1].sys = true;
      out[i].sysk = out[i + 1].sysk = w.sys;
      two = true;
      break;
    }
    if (two) {
      ++i;
      continue;
    }
    for (const auto& w : kSys)
      if (!w.w2 && out[i].fold == w.w) {
        out[i].sys = true;
        out[i].sysk = w.sys;
        break;
      }
  }
  return out;
}

// A word that is an id of the document, whole or as the only id that starts with it (six characters or more),
// is that id. Every other word that is a word of some name is a name word.
void annotate(std::vector<Tok>& toks, const Ix& ix) {
  struct Hit {
    std::string id;
    std::string role;
  };
  std::vector<Hit> all;
  auto add = [&](const std::vector<Ent>& v) {
    for (auto& e : v) all.push_back({fold_ascii(e.id), e.role});
  };
  add(ix.ports);
  add(ix.specs);
  add(ix.runs);
  add(ix.solids);
  auto id_of = [&](const std::string& folded) -> const Ent* {
    for (auto& e : ix.ports)
      if (fold_ascii(e.id) == folded) return &e;
    for (auto& e : ix.specs)
      if (fold_ascii(e.id) == folded) return &e;
    for (auto& e : ix.runs)
      if (fold_ascii(e.id) == folded) return &e;
    for (auto& e : ix.solids)
      if (fold_ascii(e.id) == folded) return &e;
    return nullptr;
  };
  for (auto& t : toks) {
    int n_eq = 0, n_pre = 0;
    Hit one;
    for (auto& h : all) {
      if (h.id == t.fold) ++n_eq;
      if (h.id.size() >= t.fold.size() && h.id.compare(0, t.fold.size(), t.fold) == 0) {
        ++n_pre;
        one = h;
      }
    }
    const Ent* e = nullptr;
    if (n_eq == 1) e = id_of(t.fold);
    else if (utf8_len(t.fold) >= 6 && n_pre == 1) e = id_of(one.id);
    if (e) {
      t.idref = true;
      t.id = e->id;
      t.role = e->role;
      continue;
    }
    std::string stem;
    t.name = t.mark == 0 && !t.join && stem_of(t.fold, ix.name_vocab, &stem);
  }
}

bool bad_number(const std::vector<Tok>& toks) {
  for (const Tok& t : toks)
    if (t.digit && !t.idref && t.ord_n < 0 && !t.name) return true;
  return false;
}

// The first word of the row. pass 0 looks only at words that are in no name, pass 1 at every word.
int find_word(const IntentRow& in, const std::vector<Tok>& toks, int pass) {
  for (size_t i = 0; i < toks.size(); ++i) {
    const Tok& t = toks[i];
    if (t.idref || (pass == 0 && t.name)) continue;
    if (row_word(in, t.fold)) return static_cast<int>(i);
  }
  return -1;
}

int find_do(const std::vector<Tok>& toks, int pass) {
  for (size_t i = 0; i < toks.size(); ++i) {
    const Tok& t = toks[i];
    if (t.idref || (pass == 0 && t.name)) continue;
    if (one_of(kDo, t.fold)) return static_cast<int>(i);
  }
  return -1;
}

bool has_again(const std::vector<Tok>& toks) {
  for (const Tok& t : toks)
    if (!t.idref && t.fold == "again") return true;
  return false;
}

const IntentRow* match_pass(std::vector<Tok>& toks, int pass) {
  const IntentRow* rec = row_named("recommend");
  const IntentRow* ver = row_named("verify");
  for (const auto& in : kIntent) {
    int at = find_word(in, toks, pass);
    int at2 = -1;
    if (in.queue) {
      if (at < 0) continue;
      at2 = find_word(*rec, toks, pass);
      if (at2 < 0) at2 = find_do(toks, pass);
      if (at2 < 0) continue;
    } else if (at < 0 && std::strcmp(in.name, "reverify") == 0 && has_again(toks)) {
      at = find_word(*ver, toks, pass);  // "check it again"
    }
    if (at < 0) continue;
    toks[static_cast<size_t>(at)].used = true;
    if (at2 >= 0) toks[static_cast<size_t>(at2)].used = true;
    if (std::strcmp(in.name, "prefer") == 0 || std::strcmp(in.name, "forbid") == 0)
      for (size_t i = 0; i + 1 < toks.size(); ++i)
        if (!toks[i].idref && row_word(in, toks[i].fold) && !toks[i + 1].idref && one_of(kZone, toks[i + 1].fold))
          toks[i + 1].used = true;
    return &in;
  }
  return nullptr;
}

// Names first: a command word that is also a word of a name is the command only when no other word is.
const IntentRow* match_intent(std::vector<Tok>& toks) {
  if (const IntentRow* r = match_pass(toks, 0)) return r;
  return match_pass(toks, 1);
}

// A queue word outside every name, in a sentence that has no command.
bool free_queue_word(const std::vector<Tok>& toks) {
  const IntentRow* q = row_named("queue");
  for (const Tok& t : toks)
    if (!t.idref && !t.name && row_word(*q, t.fold)) return true;
  return false;
}

NlParse bad_parse(const IntentRow* it, const char* code, std::string msg, std::vector<NlAlt> alts = {}) {
  NlParse p;
  if (it) {
    p.intent = it->name;
    p.mutates = it->mutates;
  }
  p.error_code = code;
  p.message = std::move(msg);
  p.alternatives = std::move(alts);
  return p;
}

NlParse ok_parse(const IntentRow& it, std::vector<NlCmd> cmds, std::string msg, std::vector<NlRef> refs = {}) {
  NlParse p;
  p.ok = true;
  p.intent = it.name;
  p.mutates = it.mutates;
  p.cmds = std::move(cmds);
  p.message = std::move(msg);
  p.refs = std::move(refs);
  return p;
}

NlParse amb(const IntentRow& it, std::vector<NlAlt> alts, std::string msg) {
  // NOTE: fewer than 2 alternatives cannot be NL_AMBIGUOUS (fuzz invariant). Callers that
  // expected AMBIGUOUS on a 1-id union get NL_NO_MATCH. Upgrade when a golden needs that case.
  if (alts.size() < 2) return bad_parse(&it, "NL_NO_MATCH", "Nothing matches. Add more of the name.");
  return bad_parse(&it, "NL_AMBIGUOUS", std::move(msg), std::move(alts));
}

NlAlt alt_one(const Ent& e, const std::string& role) {
  NlAlt a;
  a.label = e.label.empty() ? e.id : e.label;
  NlRef r;
  r.role = role.empty() ? e.role : role;
  r.id = e.id;
  r.label = a.label;
  a.refs.push_back(std::move(r));
  return a;
}

NlAlt alt_pair(const Ent& a, const Ent& b) {
  NlAlt alt;
  alt.label = a.label + " → " + b.label;
  NlRef ra;
  ra.role = "a_port";
  ra.id = a.id;
  ra.label = a.label;
  NlRef rb;
  rb.role = "b_port";
  rb.id = b.id;
  rb.label = b.label;
  alt.refs.push_back(std::move(ra));
  alt.refs.push_back(std::move(rb));
  return alt;
}

Json rr_payload(const std::string& a, const std::string& b, const std::string& spec) {
  Json j = Json::obj();
  j.o["a_port"] = Json::str(a);
  j.o["b_port"] = Json::str(b);
  j.o["seed"] = Json::number(0);
  j.o["spec_id"] = Json::str(spec);
  return j;
}

void add_sys(std::vector<SystemKind>& f, SystemKind s) {
  if (std::find(f.begin(), f.end(), s) == f.end()) f.push_back(s);
}

bool sys_ok(const std::vector<SystemKind>& f, SystemKind s) {
  return f.empty() || std::find(f.begin(), f.end(), s) != f.end();
}

bool contains_all(const std::vector<std::string>& name, const std::vector<std::string>& stems) {
  for (auto& s : stems)
    if (!std::binary_search(name.begin(), name.end(), s)) return false;
  return true;
}

// The marker of a mention: "from" or "to" before it (past the, a, an), else "and" or "with" right after it.
int mark_at(const std::vector<Tok>& toks, int lo, int hi) {
  int k = lo - 1;
  while (k >= 0 && (toks[static_cast<size_t>(k)].article || toks[static_cast<size_t>(k)].fold == "the")) --k;
  if (k >= 0) {
    const Tok& t = toks[static_cast<size_t>(k)];
    if (!t.used && !t.idref && (t.mark == 1 || t.mark == 2)) return t.mark;
  }
  if (hi < static_cast<int>(toks.size())) {
    const Tok& t = toks[static_cast<size_t>(hi)];
    if (!t.used && !t.idref && t.mark == 3) return 3;
  }
  return 0;
}

// Mentions are runs of name words of `ents`; "the" and "of" join the words of one mention. A run whose words
// are all system words is a filter, not a mention. F is every system word outside the mentions.
Scan scan_names(const std::vector<Tok>& toks, const std::vector<Ent>& ents, bool allow_filter,
                const char* id_role) {
  std::vector<std::string> vocab;
  for (auto& e : ents)
    for (auto& t : e.toks) vocab.push_back(t);
  std::sort(vocab.begin(), vocab.end());
  vocab.erase(std::unique(vocab.begin(), vocab.end()), vocab.end());
  auto held = [&](std::vector<std::string> stems) {
    std::sort(stems.begin(), stems.end());
    stems.erase(std::unique(stems.begin(), stems.end()), stems.end());
    for (auto& e : ents)
      if (contains_all(e.toks, stems)) return true;
    return false;
  };

  Scan sc;
  const int n = static_cast<int>(toks.size());
  int i = 0;
  while (i < n) {
    const Tok& t = toks[static_cast<size_t>(i)];
    if (t.used) {
      ++i;
      continue;
    }
    if (t.idref) {
      if (t.role == id_role) {
        Span sp;
        sp.lo = i;
        sp.hi = i + 1;
        sp.idref = true;
        sp.id = t.id;
        sp.mark = mark_at(toks, sp.lo, sp.hi);
        sp.raw = t.raw;
        sc.spans.push_back(std::move(sp));
      }
      ++i;
      continue;
    }
    std::string stem;
    if (t.mark != 0 || t.join || t.article || !stem_of(t.fold, vocab, &stem)) {
      ++i;
      continue;
    }
    Span sp;
    sp.lo = i;
    sp.stems.push_back(stem);
    std::vector<int> at{i};
    int j = i + 1;
    for (;;) {
      int k = j;
      while (k < n && toks[static_cast<size_t>(k)].join && !toks[static_cast<size_t>(k)].used) ++k;
      if (k >= n) break;
      const Tok& u = toks[static_cast<size_t>(k)];
      if (u.used || u.idref || u.mark != 0) break;
      if (u.article) {
        // "panel A": the name's own A, only while some name holds every word so far and this one.
        if (!vocab_has(vocab, u.fold)) break;
        std::vector<std::string> trial = sp.stems;
        trial.push_back(u.fold);
        if (!held(trial)) break;
        sp.stems.push_back(u.fold);
      } else {
        if (!stem_of(u.fold, vocab, &stem)) break;
        sp.stems.push_back(stem);
      }
      at.push_back(k);
      j = k + 1;
    }
    sp.hi = at.back() + 1;
    for (int k = sp.lo; k < sp.hi; ++k) {
      if (k != sp.lo) sp.raw.push_back(' ');
      sp.raw += toks[static_cast<size_t>(k)].raw;
    }
    bool all_kw = true;
    for (int k : at)
      if (!toks[static_cast<size_t>(k)].sys) all_kw = false;
    sp.filter = allow_filter && all_kw;
    sp.mark = mark_at(toks, sp.lo, sp.hi);
    i = sp.hi;
    sc.spans.push_back(std::move(sp));
  }
  if (allow_filter) {
    std::vector<char> in_m(toks.size(), 0);
    for (auto& sp : sc.spans)
      if (!sp.filter)
        for (int k = sp.lo; k < sp.hi; ++k) in_m[static_cast<size_t>(k)] = 1;
    for (size_t k = 0; k < toks.size(); ++k) {
      if (in_m[k] || toks[k].used || toks[k].idref) continue;
      if (toks[k].sys) add_sys(sc.f, toks[k].sysk);
    }
  }
  return sc;
}

std::vector<const Ent*> cands_of(const Span& sp, const std::vector<Ent>& ents,
                                const std::vector<SystemKind>& f) {
  std::vector<const Ent*> hit, exact;
  if (sp.idref) {
    for (auto& e : ents)
      if (e.id == sp.id && sys_ok(f, e.sys)) hit.push_back(&e);
    return hit;
  }
  std::vector<std::string> stems = sp.stems;
  std::sort(stems.begin(), stems.end());
  stems.erase(std::unique(stems.begin(), stems.end()), stems.end());
  for (auto& e : ents) {
    if (!contains_all(e.toks, stems)) continue;
    hit.push_back(&e);
    if (e.toks == stems) exact.push_back(&e);
  }
  const auto& src = exact.empty() ? hit : exact;
  std::vector<const Ent*> out;
  for (auto* e : src)
    if (sys_ok(f, e->sys)) out.push_back(e);
  return out;
}

std::vector<Span> mentions_of(const Scan& sc) {
  std::vector<Span> m;
  for (auto& sp : sc.spans)
    if (!sp.filter) m.push_back(sp);
  return m;
}

// A sentence with no command word reads as a recommendation when one port mention is marked "from" and
// another "to" ("from A to B"), or when a "to" mention follows an unmarked one ("A to B").
bool from_to(const Ix& ix, const std::vector<Tok>& toks) {
  const auto m = mentions_of(scan_names(toks, ix.ports, true, "port"));
  bool a = false, b = false;
  for (const auto& sp : m) {
    a = a || sp.mark == 1;
    b = b || sp.mark == 2;
  }
  if (a && b) return true;
  for (size_t j = 1; j < m.size(); ++j)
    if (m[j].mark == 2)
      for (size_t i = 0; i < j; ++i)
        if (m[i].mark == 0) return true;
  return false;
}

// ... or when a port mention is followed by "and" or "with" and another mention ("A and B").
bool pair_of(const Ix& ix, const std::vector<Tok>& toks) {
  const auto m = mentions_of(scan_names(toks, ix.ports, true, "port"));
  for (size_t i = 0; i + 1 < m.size(); ++i)
    if (m[i].mark == 3) return true;
  return false;
}

bool pick_spec(const Ix& ix, const std::string& port_spec, SystemKind sys, const IntentRow& it,
               std::string* sid, NlParse* err) {
  if (!port_spec.empty() && find_ent(ix.specs, port_spec)) {
    *sid = port_spec;
    return true;
  }
  std::vector<const Ent*> hit;
  for (auto& s : ix.specs)
    if (s.sys == sys) hit.push_back(&s);
  if (hit.size() == 1) {
    *sid = hit[0]->id;
    return true;
  }
  if (hit.empty()) {
    *err = bad_parse(&it, "NL_NO_SPEC", "The document has no spec for this system. Define the spec first.");
    return false;
  }
  std::vector<NlAlt> alts;
  for (auto* e : hit) alts.push_back(alt_one(*e, "spec"));
  *err = amb(it, std::move(alts), "There are several specs. Say which spec.");
  return false;
}

NlCmd one_rr(const std::string& a, const std::string& b, const std::string& spec) {
  NlCmd c;
  c.cmd = "RecommendRun";
  c.payload = rr_payload(a, b, spec);
  return c;
}

NlParse finish_pair(const Document& d, const Ix& ix, const IntentRow& it, std::string a, std::string b,
                    bool swapped_in) {
  const Ent* ea = find_ent(ix.ports, a);
  const Ent* eb = find_ent(ix.ports, b);
  if (!ea || !eb) return bad_parse(&it, "NL_NO_MATCH", "The port was not found. Add more of the name.");
  bool swapped = swapped_in;
  if (ea->sys == SystemKind::water_waste) {
    for (auto& pr : open_port_pairs(d)) {
      if ((pr.first == a && pr.second == b) || (pr.first == b && pr.second == a)) {
        if (a != pr.first) swapped = true;
        a = pr.first;
        b = pr.second;
        ea = find_ent(ix.ports, a);
        eb = find_ent(ix.ports, b);
        break;
      }
    }
  }
  if (!ea || !eb) return bad_parse(&it, "NL_NO_MATCH", "The port was not found. Add more of the name.");
  std::string sid;
  NlParse err;
  if (!pick_spec(ix, ea->spec_id, ea->sys, it, &sid, &err)) return err;
  std::string msg = "Connect " + ea->label + " to " + eb->label + ".";
  if (swapped) msg += " Waste water flows from the high end to the low end.";
  std::vector<NlRef> refs;
  refs.push_back(NlRef{"a_port", a, ea->label});
  refs.push_back(NlRef{"b_port", b, eb->label});
  return ok_parse(it, {one_rr(a, b, sid)}, std::move(msg), std::move(refs));
}

bool first_is_a(int c0, int c1) {
  if (c0 && c1 && c0 != c1) return c0 == 1;
  if (c0 && !c1) return c0 == 1;
  if (!c0 && c1) return c1 == 2;
  return true;
}

int claim_mark(int r) {
  if (r == 1 || r == 3) return 1;
  if (r == 2) return 2;
  return 0;
}

NlParse do_recommend(const Document& d, const Ix& ix, const std::vector<Tok>& toks, const IntentRow& it) {
  const Scan sc = scan_names(toks, ix.ports, true, "port");
  const auto mentions = mentions_of(sc);
  auto no_match = [&](const std::string& raw) {
    return bad_parse(&it, "NL_NO_MATCH",
                     raw.empty() ? "No port matches. Add more of the port name."
                                 : "No port matches \"" + raw + "\". Add more of the port name.");
  };
  if (mentions.empty()) {
    std::vector<std::pair<std::string, std::string>> keep;
    for (auto& pr : open_port_pairs(d)) {
      const Ent* ea = find_ent(ix.ports, pr.first);
      if (ea && sys_ok(sc.f, ea->sys)) keep.push_back(pr);
    }
    if (keep.empty()) return no_match("");
    if (keep.size() == 1) return finish_pair(d, ix, it, keep[0].first, keep[0].second, false);
    std::vector<NlAlt> alts;
    for (auto& pr : keep) {
      const Ent* ea = find_ent(ix.ports, pr.first);
      const Ent* eb = find_ent(ix.ports, pr.second);
      if (ea && eb) alts.push_back(alt_pair(*ea, *eb));
    }
    return amb(it, std::move(alts), "There are several open port pairs. Add a system or a port name.");
  }
  std::vector<std::vector<const Ent*>> cs;
  for (auto& sp : mentions) {
    auto c = cands_of(sp, ix.ports, sc.f);
    if (c.empty()) return no_match(sp.raw);
    cs.push_back(std::move(c));
  }
  if (mentions.size() >= 3) {
    std::vector<const Ent*> uni;
    for (auto& c : cs)
      for (auto* e : c)
        if (std::find(uni.begin(), uni.end(), e) == uni.end()) uni.push_back(e);
    std::sort(uni.begin(), uni.end(), [](const Ent* a, const Ent* b) { return a->id < b->id; });
    std::vector<NlAlt> alts;
    for (auto* e : uni) alts.push_back(alt_one(*e, "port"));
    return amb(it, std::move(alts), "Three or more ports are named. Name two ports only.");
  }
  if (mentions.size() == 1) {
    auto& c = cs[0];
    if (c.size() == 1) {
      std::vector<std::pair<std::string, std::string>> hit;
      for (auto& pr : open_port_pairs(d))
        if (pr.first == c[0]->id || pr.second == c[0]->id) hit.push_back(pr);
      if (hit.size() == 1) return finish_pair(d, ix, it, hit[0].first, hit[0].second, false);
      if (hit.empty())
        return bad_parse(&it, "NL_MISSING_ARG", "There is no port to connect it to. Name the other port as well.");
      std::vector<NlAlt> alts;
      for (auto& pr : hit) {
        const Ent* ea = find_ent(ix.ports, pr.first);
        const Ent* eb = find_ent(ix.ports, pr.second);
        if (ea && eb) alts.push_back(alt_pair(*ea, *eb));
      }
      return amb(it, std::move(alts), "Several open pairs hold this port. Name the other port.");
    }
    if (c.size() == 2) {
      for (auto& pr : open_port_pairs(d)) {
        if ((pr.first == c[0]->id && pr.second == c[1]->id) ||
            (pr.first == c[1]->id && pr.second == c[0]->id))
          return finish_pair(d, ix, it, pr.first, pr.second, false);
      }
    }
    std::vector<NlAlt> alts;
    for (auto* e : c) alts.push_back(alt_one(*e, "port"));
    return amb(it, std::move(alts), "There are several ports. Add more of the name.");
  }
  const bool a_first = first_is_a(claim_mark(mentions[0].mark), claim_mark(mentions[1].mark));
  const auto& ca = a_first ? cs[0] : cs[1];
  const auto& cb = a_first ? cs[1] : cs[0];
  std::vector<std::pair<const Ent*, const Ent*>> combos;
  for (auto* a : ca)
    for (auto* b : cb) {
      if (a->id == b->id || a->sys != b->sys) continue;
      combos.push_back({a, b});
    }
  std::sort(combos.begin(), combos.end(), [](auto& x, auto& y) {
    if (x.first->id != y.first->id) return x.first->id < y.first->id;
    return x.second->id < y.second->id;
  });
  if (combos.size() == 1) return finish_pair(d, ix, it, combos[0].first->id, combos[0].second->id, false);
  if (combos.empty()) {
    if (ca.size() == 1 && cb.size() == 1)
      return bad_parse(&it, "NL_SYS_MISMATCH",
                       "The two ports belong to different systems. Name two ports of one system.");
    return no_match(mentions[0].raw + " " + mentions[1].raw);
  }
  std::vector<NlAlt> alts;
  for (auto& pr : combos) alts.push_back(alt_pair(*pr.first, *pr.second));
  return amb(it, std::move(alts), "There are several ways to connect. Name the ports more exactly.");
}

bool has_ent(const std::vector<const Ent*>& c, const std::string& id) {
  for (auto* e : c)
    if (e->id == id) return true;
  return false;
}

// Port mentions pick open pairs as a recommendation reads them, and the queue takes all of them: one mention
// keeps the pairs that touch it, two keep the pairs between them, three or more are ambiguous. F is the
// recommendation's (system words outside the mentions); with no mention it is every system word, as before.
NlParse do_queue(const Document& d, const Ix& ix, const std::vector<Tok>& toks, const IntentRow& it) {
  const Scan sc = scan_names(toks, ix.ports, true, "port");
  const auto mentions = mentions_of(sc);
  std::vector<std::vector<const Ent*>> cs;
  for (auto& sp : mentions) {
    auto c = cands_of(sp, ix.ports, sc.f);
    if (c.empty())
      return bad_parse(&it, "NL_NO_MATCH", "No port matches \"" + sp.raw + "\". Add more of the port name.");
    cs.push_back(std::move(c));
  }
  if (cs.size() >= 3) {
    std::vector<const Ent*> uni;
    for (auto& c : cs)
      for (auto* e : c)
        if (std::find(uni.begin(), uni.end(), e) == uni.end()) uni.push_back(e);
    std::sort(uni.begin(), uni.end(), [](const Ent* a, const Ent* b) { return a->id < b->id; });
    std::vector<NlAlt> alts;
    for (auto* e : uni) alts.push_back(alt_one(*e, "port"));
    return amb(it, std::move(alts), "Three or more ports are named. Name two ports only.");
  }
  NlCmd c;
  c.cmd = "RecommendQueue";
  c.payload = Json::obj();
  c.payload.o["jobs"] = Json::arr();
  for (auto& pr : open_port_pairs(d)) {
    const Ent* ea = find_ent(ix.ports, pr.first);
    if (!ea || !sys_ok(sc.f, ea->sys)) continue;
    if (cs.size() == 1 && !has_ent(cs[0], pr.first) && !has_ent(cs[0], pr.second)) continue;
    if (cs.size() == 2 && !(has_ent(cs[0], pr.first) && has_ent(cs[1], pr.second)) &&
        !(has_ent(cs[1], pr.first) && has_ent(cs[0], pr.second)))
      continue;
    std::string sid;
    NlParse err;
    if (!pick_spec(ix, ea->spec_id, ea->sys, it, &sid, &err)) return err;
    c.payload.o["jobs"].a.push_back(rr_payload(pr.first, pr.second, sid));
  }
  if (c.payload.o["jobs"].a.empty())
    return bad_parse(&it, "NL_NO_MATCH",
                     cs.empty() ? "There is no open port pair to connect. Name another system."
                                : "The ports you named have no open port pair. Name other ports.");
  const char* msg = cs.empty()       ? "Connect every open port pair."
                    : cs.size() == 1 ? "Connect every open port pair of the port you named."
                                     : "Connect every open port pair between the two ports you named.";
  return ok_parse(it, {std::move(c)}, msg);
}

int first_ordinal(const std::vector<Tok>& toks) {
  for (const Tok& t : toks)
    if (!t.idref && t.ord_n >= 0) return t.ord_n;
  return -1;
}

std::vector<int> all_ordinals(const std::vector<Tok>& toks) {
  std::vector<int> o;
  for (const Tok& t : toks)
    if (!t.idref && t.ord_n >= 0) o.push_back(t.ord_n);
  return o;
}

bool wants_latest(const std::vector<Tok>& toks) {
  for (const Tok& t : toks)
    if (!t.idref && one_of(kLatest, t.fold)) return true;
  return false;
}

std::vector<const Ent*> runs_touching(const Ix& ix, const std::vector<const Ent*>& ports, bool two,
                                     const std::vector<const Ent*>* other) {
  std::vector<const Ent*> hit;
  for (auto& r : ix.runs) {
    if (!two) {
      bool ok = false;
      for (auto* p : ports)
        if (r.a_port == p->id || r.b_port == p->id) ok = true;
      if (ok) hit.push_back(&r);
      continue;
    }
    for (auto* x : ports)
      for (auto* y : *other) {
        if (x->id == y->id) continue;
        const bool ab = (r.a_port == x->id && r.b_port == y->id) || (r.a_port == y->id && r.b_port == x->id);
        if (ab) hit.push_back(&r);
      }
  }
  std::sort(hit.begin(), hit.end(), [](const Ent* a, const Ent* b) { return a->id < b->id; });
  hit.erase(std::unique(hit.begin(), hit.end()), hit.end());
  return hit;
}

std::vector<const Ent*> filter_runs(const std::vector<const Ent*>& in, const std::vector<SystemKind>& f) {
  if (f.empty()) return in;
  std::vector<const Ent*> o;
  for (auto* r : in)
    if (sys_ok(f, r->sys)) o.push_back(r);
  return o;
}

NlParse runs_result(const IntentRow& it, const std::vector<const Ent*>& hit) {
  if (hit.size() == 1) {
    NlCmd c;
    c.cmd = it.cmd;
    c.payload = Json::obj();
    c.payload.o["run_id"] = Json::str(hit[0]->id);
    std::string msg = "Applies to the run " + hit[0]->label + ".";
    return ok_parse(it, {std::move(c)}, std::move(msg), {NlRef{"run", hit[0]->id, hit[0]->label}});
  }
  if (hit.empty()) return bad_parse(&it, "NL_NO_MATCH", "The run was not found. Name the run more exactly.");
  std::vector<NlAlt> alts;
  for (auto* e : hit) alts.push_back(alt_one(*e, "run"));
  return amb(it, std::move(alts), "There are several runs. Say which run.");
}

// Run intent, rule 4: the runs that the port mentions and the system words of the sentence pick.
NlParse rule4(const Ix& ix, const IntentRow& it, const Scan& sc) {
  const auto mentions = mentions_of(sc);
  if (mentions.empty() && sc.f.empty()) return bad_parse(nullptr, "", "");  // sentinel: not applied
  std::vector<const Ent*> hit;
  if (mentions.empty()) {
    for (auto& r : ix.runs)
      if (sys_ok(sc.f, r.sys)) hit.push_back(&r);
  } else if (mentions.size() == 1) {
    auto c = cands_of(mentions[0], ix.ports, sc.f);
    if (c.empty())
      return bad_parse(&it, "NL_NO_MATCH", "No run matches \"" + mentions[0].raw + "\". Add more of the name.");
    hit = filter_runs(runs_touching(ix, c, false, nullptr), sc.f);
  } else if (mentions.size() == 2) {
    auto c0 = cands_of(mentions[0], ix.ports, sc.f);
    auto c1 = cands_of(mentions[1], ix.ports, sc.f);
    if (c0.empty() || c1.empty())
      return bad_parse(&it, "NL_NO_MATCH", "The ports you named have no run. Add more of the name.");
    hit = filter_runs(runs_touching(ix, c0, true, &c1), sc.f);
  } else {
    // Three or more run mentions are not specified. Narrow to the runs whose end points are in the candidates' union.
    std::vector<const Ent*> uni;
    for (auto& sp : mentions) {
      auto c = cands_of(sp, ix.ports, sc.f);
      for (auto* e : c)
        if (std::find(uni.begin(), uni.end(), e) == uni.end()) uni.push_back(e);
    }
    hit = filter_runs(runs_touching(ix, uni, false, nullptr), sc.f);
  }
  return runs_result(it, hit);
}

NlParse do_run(const Ix& ix, const std::vector<Tok>& toks, const NlContext& ctx, const IntentRow& it) {
  std::vector<const Ent*> refs;
  for (auto& t : toks)
    if (t.idref && t.role == "run") {
      const Ent* e = find_ent(ix.runs, t.id);
      if (e && std::find(refs.begin(), refs.end(), e) == refs.end()) refs.push_back(e);
    }
  if (refs.size() == 1) return runs_result(it, refs);
  if (refs.size() >= 2) {
    std::sort(refs.begin(), refs.end(), [](const Ent* a, const Ent* b) { return a->id < b->id; });
    std::vector<NlAlt> alts;
    for (auto* e : refs) alts.push_back(alt_one(*e, "run"));
    return amb(it, std::move(alts), "Several runs are named. Name one only.");
  }
  const int ord = first_ordinal(toks);
  if (ord >= 0) {
    if (ord < 1 || static_cast<size_t>(ord) > ix.runs.size())
      return bad_parse(&it, "NL_NO_MATCH", "There is no run at that position. Name a run that exists.");
    return runs_result(it, {&ix.runs[static_cast<size_t>(ord - 1)]});
  }
  if (wants_latest(toks)) {
    if (ix.runs.empty()) return bad_parse(&it, "NL_NO_MATCH", "There are no runs. Recommend a route first.");
    return runs_result(it, {&ix.runs.back()});
  }
  const Scan sc = scan_names(toks, ix.ports, true, "port");
  if (!mentions_of(sc).empty() || !sc.f.empty()) {
    NlParse r = rule4(ix, it, sc);
    if (!r.error_code.empty() || r.ok) return r;
  }
  if (const Ent* sel = find_ent(ix.runs, ctx.selected_id)) return runs_result(it, {sel});
  if (ix.runs.size() == 1) return runs_result(it, {&ix.runs[0]});
  return bad_parse(&it, "NL_MISSING_ARG", "Say which run. Name it, or select a run.");
}

NlParse do_group(const Ix& ix, const std::vector<Tok>& toks, const IntentRow& it) {
  std::vector<std::string> got;
  for (int n : all_ordinals(toks)) {
    if (n < 1 || static_cast<size_t>(n) > ix.runs.size())
      return bad_parse(&it, "NL_NO_MATCH", "There is no run at that position. Name two runs that exist.");
    got.push_back(ix.runs[static_cast<size_t>(n - 1)].id);
  }
  const Scan sc = scan_names(toks, ix.ports, true, "port");
  for (auto& sp : sc.spans) {
    std::vector<const Ent*> hit;
    if (sp.filter) {
      std::vector<SystemKind> f;
      for (int k = sp.lo; k < sp.hi; ++k)
        if (toks[static_cast<size_t>(k)].sys) add_sys(f, toks[static_cast<size_t>(k)].sysk);
      for (auto& r : ix.runs)
        if (sys_ok(f, r.sys)) hit.push_back(&r);
    } else {
      auto c = cands_of(sp, ix.ports, {});
      hit = runs_touching(ix, c, false, nullptr);
    }
    if (hit.size() != 1)
      return bad_parse(&it, "NL_MISSING_ARG", "Redundancy needs two runs. Name each run more exactly.");
    got.push_back(hit[0]->id);
  }
  std::sort(got.begin(), got.end());
  got.erase(std::unique(got.begin(), got.end()), got.end());
  if (got.size() != 2) return bad_parse(&it, "NL_MISSING_ARG", "Redundancy needs two runs. Name two runs.");
  const Ent* a = find_ent(ix.runs, got[0]);
  const Ent* b = find_ent(ix.runs, got[1]);
  if (!a || !b) return bad_parse(&it, "NL_NO_MATCH", "The run was not found.");
  const std::string& ga = a->redundancy_group;
  const std::string& gb = b->redundancy_group;
  if (!ga.empty() && !gb.empty() && ga != gb) {
    return amb(it, {alt_one(*a, "run"), alt_one(*b, "run")},
               "The two runs are in different redundancy groups. Say which group to use.");
  }
  std::string g = !ga.empty() ? ga : gb;
  if (g.empty()) g = "nl-" + a->id;
  auto mk = [&](const Ent& e) {
    NlCmd c;
    c.cmd = "SetRunGroup";
    c.payload = Json::obj();
    c.payload.o["group"] = Json::str(g);
    c.payload.o["run_id"] = Json::str(e.id);
    return c;
  };
  return ok_parse(it, {mk(*a), mk(*b)}, "The two runs go into one redundancy group.");
}

NlParse do_solid(const Ix& ix, const std::vector<Tok>& toks, const NlContext& ctx, const IntentRow& it) {
  std::vector<const Ent*> refs;
  for (auto& t : toks)
    if (t.idref && t.role == "solid") {
      const Ent* e = find_ent(ix.solids, t.id);
      if (e && std::find(refs.begin(), refs.end(), e) == refs.end()) refs.push_back(e);
    }
  const Ent* chosen = nullptr;
  if (!refs.empty()) {
    if (refs.size() >= 2) {
      std::sort(refs.begin(), refs.end(), [](const Ent* a, const Ent* b) { return a->id < b->id; });
      std::vector<NlAlt> alts;
      for (auto* e : refs) alts.push_back(alt_one(*e, "solid"));
      return amb(it, std::move(alts), "Several parts are named. Name one only.");
    }
    chosen = refs[0];
  } else {
    const Scan sc = scan_names(toks, ix.solids, false, "solid");
    const auto mentions = mentions_of(sc);
    if (mentions.empty()) {
      chosen = find_ent(ix.solids, ctx.selected_id);
      if (!chosen) return bad_parse(&it, "NL_MISSING_ARG", "Say which part. Name it, or select a part.");
    } else if (mentions.size() == 1) {
      auto c = cands_of(mentions[0], ix.solids, {});
      if (c.empty())
        return bad_parse(&it, "NL_NO_MATCH", "No part matches \"" + mentions[0].raw + "\". Add more of the name.");
      if (c.size() >= 2) {
        std::vector<NlAlt> alts;
        for (auto* e : c) alts.push_back(alt_one(*e, "solid"));
        return amb(it, std::move(alts), "There are several parts. Add more of the name.");
      }
      chosen = c[0];
    } else {
      std::vector<const Ent*> uni;
      for (auto& sp : mentions)
        for (auto* e : cands_of(sp, ix.solids, {}))
          if (std::find(uni.begin(), uni.end(), e) == uni.end()) uni.push_back(e);
      std::sort(uni.begin(), uni.end(), [](const Ent* a, const Ent* b) { return a->id < b->id; });
      std::vector<NlAlt> alts;
      for (auto* e : uni) alts.push_back(alt_one(*e, "solid"));
      return amb(it, std::move(alts), "Several parts are named. Name one only.");
    }
  }
  const bool prefer = std::strcmp(it.name, "prefer") == 0;
  NlCmd c;
  c.cmd = "SetCorridor";
  c.payload = Json::obj();
  c.payload.o["prefer"] = Json::boolean(prefer);
  c.payload.o["solid"] = Json::str(chosen->id);
  const std::string msg = chosen->label + (prefer ? " becomes a preferred corridor." : " becomes a forbidden zone.");
  return ok_parse(it, {std::move(c)}, msg, {NlRef{"solid", chosen->id, chosen->label}});
}

NlParse do_simple(const IntentRow& it) {
  NlCmd c;
  c.cmd = it.cmd;
  c.payload = Json::obj();
  std::string msg = "The command is carried out.";
  if (std::strcmp(it.name, "list") == 0) msg = "The runs are listed.";
  else if (std::strcmp(it.name, "undo") == 0) msg = "The last step is undone.";
  else if (std::strcmp(it.name, "redo") == 0) msg = "The undone step is done again.";
  return ok_parse(it, {std::move(c)}, std::move(msg));
}

Json ref_json(const NlRef& r) {
  Json j = Json::obj();
  j.o["id"] = Json::str(r.id);
  j.o["label"] = Json::str(r.label);
  j.o["role"] = Json::str(r.role);
  return j;
}

}  // namespace

const std::map<std::string, std::vector<std::string>>& nl_whitelist() {
  static const std::map<std::string, std::vector<std::string>> w = {
      {"CommitRun", {"run_id"}},
      {"ListRuns", {}},
      {"RecommendQueue", {"jobs"}},
      {"RecommendRun", {"a_port", "b_port", "seed", "spec_id"}},
      {"Redo", {}},
      {"Reverify", {"run_id"}},
      {"ScoreRun", {"run_id"}},
      {"SetCorridor", {"prefer", "solid"}},
      {"SetRunGroup", {"group", "run_id"}},
      {"Undo", {}},
      {"VerifyReport", {"run_id"}},
  };
  return w;
}

Json nl_to_json(const NlParse& p) {
  Json j = Json::obj();
  Json alts = Json::arr();
  for (auto& a : p.alternatives) {
    Json o = Json::obj();
    Json refs = Json::arr();
    for (auto& r : a.refs) refs.a.push_back(ref_json(r));
    o.o["label"] = Json::str(a.label);
    o.o["refs"] = std::move(refs);
    alts.a.push_back(std::move(o));
  }
  Json cmds = Json::arr();
  for (auto& c : p.cmds) {
    Json o = Json::obj();
    o.o["cmd"] = Json::str(c.cmd);
    o.o["payload"] = c.payload;
    cmds.a.push_back(std::move(o));
  }
  Json refs = Json::arr();
  for (auto& r : p.refs) refs.a.push_back(ref_json(r));
  j.o["alternatives"] = std::move(alts);
  j.o["cmds"] = std::move(cmds);
  j.o["error_code"] = Json::str(p.error_code);
  j.o["intent"] = Json::str(p.intent);
  j.o["message"] = Json::str(p.message);
  j.o["mutates"] = Json::boolean(p.mutates);
  j.o["ok"] = Json::boolean(p.ok);
  j.o["refs"] = std::move(refs);
  return j;
}

NlParse parse_nl(const Document& doc, std::string_view utf8, const NlContext& ctx) {
  const Ix ix = build_ix(doc);
  std::vector<Tok> toks = tokenize(utf8);
  annotate(toks, ix);
  if (bad_number(toks))
    return bad_parse(nullptr, "NL_NUMERIC",
                     "Numbers such as coordinates or sizes cannot be used. Say it again with port names.");
  const IntentRow* it = match_intent(toks);
  if (!it && (from_to(ix, toks) || pair_of(ix, toks))) {
    if (!free_queue_word(toks)) {
      NlParse p = do_recommend(doc, ix, toks, *row_named("recommend"));
      p.message = "No command word, so this is read as a recommendation. " + p.message;
      return p;
    }
    // Only the queue row can have a word here: any other row's word would have matched above.
    NlParse p = do_queue(doc, ix, toks, *row_named("queue"));
    p.message = "No command word, so this is read as a recommendation of every open pair. " + p.message;
    return p;
  }
  if (!it)
    return bad_parse(nullptr, "NL_NO_INTENT",
                     "No command was found. Use a word such as recommend, connect, check or commit.");
  const std::string name = it->name;
  if (name == "list" || name == "undo" || name == "redo") return do_simple(*it);
  if (name == "queue") return do_queue(doc, ix, toks, *it);
  if (name == "recommend") return do_recommend(doc, ix, toks, *it);
  if (name == "group") return do_group(ix, toks, *it);
  if (name == "prefer" || name == "forbid") return do_solid(ix, toks, ctx, *it);
  return do_run(ix, toks, ctx, *it);
}

}  // namespace obrussa
