#pragma once
#include "obrussa/session.h"
#include <string>

namespace obrussa {

bool save_obrussa(const Session& s, const std::string& path, std::string* err);
bool load_obrussa(Session* s, const std::string& path, std::string* err, bool rebuild_tess = true);

}  // namespace obrussa
