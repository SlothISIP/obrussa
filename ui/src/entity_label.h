#pragma once
#include <QString>
#include <string>
#include "obrussa/document.h"

// Display text for document entities. Screens show these; ids stay in IPC and tooltips.
QString sys_label(obrussa::SystemKind k);
QString sys_label(const std::string& sys);  // IPC spelling; an unknown system passes through
QString status_label(obrussa::RunStatus s);
QString status_label(const std::string& status);  // IPC spelling
// Kind word: Part / Box / Cylinder / Preferred corridor / Forbidden zone / Port / Run / Segment; empty when unknown.
QString entity_kind(const obrussa::Document& d, const std::string& id);
// The name a person reads: instance or port name, else the kind and a short id ("Box ·7Q3F").
QString entity_name(const obrussa::Document& d, const std::string& id);
// One hover line: "Engine · Part · 900×600×450 mm", "Generator HV terminal · HV port · OD 24 mm".
QString entity_detail(const obrussa::Document& d, const std::string& id);
// Short reading of a kernel or verifier code; empty when unknown. A C-* code names the
// constraint ("C-CLIP" → "Support spacing") because the checks panel shows it on passing rows too;
// every other code says what went wrong ("NO_PATH" → "No path found").
QString code_label(const std::string& code);
