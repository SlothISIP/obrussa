#pragma once
#include <QIcon>

// Toolbar glyphs drawn with QPainter at startup: no image files to ship or keep in sync.
// Keys: select place move port sketch recommend queue measure clash delete commit reverify
// undo redo frame.
QIcon tool_icon(const char* key);
