#pragma once
#include "obrussa/nl_command.h"
#include <string>
#include <string_view>
#include <vector>

namespace obrussa {

// The LLM window. A model may say an intent word and document ids, nothing else: no number, no
// coordinate, no payload key, no free text. What it says is a reading, and a reading is only ever
// turned into commands by writing it as a sentence made of an intent keyword and full ids and
// handing that sentence to parse_nl. So every check the rule parser makes (system match, spec,
// open pair, ambiguity) binds a model reading too. Pure: no network here (the UI owns transport).

struct LlmSlot {
  std::string role;  // "a_port" "b_port" "run" "solid"
  std::string id;    // must be an id of that role in the document
};
struct LlmReading {
  std::string intent;                // a key of llm_intents()
  std::vector<LlmSlot> picks;  // not "slots": Qt defines that word as a macro
  std::vector<std::string> systems;  // "queue" only: keys of llm_systems()
};
struct LlmDecode {
  bool ok = false;
  LlmReading reading;
  std::string error_code;  // "" | NL_LLM_FORMAT | NL_LLM_INTENT | NL_LLM_SLOTS | NL_LLM_ID | NL_LLM_NONE | NL_LLM_UNAVAILABLE
  std::string detail;      // English, for logs; never shown as UI text
};
struct LlmConfig {
  std::string model = "claude-haiku-4-5-20251001";
  int max_tokens = 256;  // the only number in a request
};

const std::vector<std::string>& llm_intents();
const std::vector<std::string>& llm_systems();

// True when the rule parser's failure is one the plan lets a model read (docs/demo-plan.md §2):
// no intent, no match, ambiguous. Numeric, missing-argument, system-mismatch and no-spec answers are
// the parser asking the user or refusing, and never go to a model.
bool llm_escalates(const std::string& rule_error_code);

Json llm_output_schema(const Document& doc);
Json llm_request(const Document& doc, std::string_view sentence, const NlContext& ctx,
                 const LlmConfig& cfg = {});

// Strict readers. `input` is the tool input object; `response` is a whole Messages API body.
LlmDecode llm_decode(const Document& doc, const Json& input);
LlmDecode llm_decode_response(const Document& doc, std::string_view response_body);

std::string llm_canonical(const LlmReading& r);
NlParse llm_parse(const Document& doc, const LlmReading& r, const NlContext& ctx = {});

// decode + parse in one step; a decode failure becomes a not-ok NlParse with a message.
NlParse llm_read_response(const Document& doc, std::string_view response_body, const NlContext& ctx = {});
NlParse llm_unavailable(std::string_view why_en);

}  // namespace obrussa
