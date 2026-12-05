#include "icons.h"
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPixmap>
#include <QPolygonF>
#include <cstring>

namespace {

// 24-unit design grid, rendered at 48 px so HiDPI toolbars stay sharp.
QPixmap draw(const char* key) {
  QPixmap pm(48, 48);
  pm.fill(Qt::transparent);
  QPainter p(&pm);
  p.setRenderHint(QPainter::Antialiasing);
  p.scale(2, 2);
  const QColor ink(52, 58, 68);
  const QColor accent(40, 120, 220);
  auto pen = [&](const QColor& c, qreal w = 1.8) {
    p.setPen(QPen(c, w, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
  };
  auto is = [key](const char* k) { return std::strcmp(key, k) == 0; };
  p.setBrush(Qt::NoBrush);

  if (is("select")) {
    const QPolygonF arrow({{6, 3}, {6, 19}, {10, 15}, {13, 21}, {15.5, 20}, {12.5, 14}, {18, 14}});
    pen(ink, 1.5);
    p.setBrush(QColor(250, 250, 250));
    p.drawPolygon(arrow);
  } else if (is("place")) {
    pen(ink, 1.5);
    p.setBrush(QColor(170, 196, 226));
    p.drawPolygon(QPolygonF({{12, 3}, {20, 7}, {12, 11}, {4, 7}}));
    p.setBrush(QColor(120, 156, 198));
    p.drawPolygon(QPolygonF({{4, 7}, {12, 11}, {12, 21}, {4, 17}}));
    p.setBrush(QColor(90, 124, 166));
    p.drawPolygon(QPolygonF({{20, 7}, {12, 11}, {12, 21}, {20, 17}}));
  } else if (is("move")) {
    pen(ink);
    p.drawLine(QPointF(12, 3), QPointF(12, 21));
    p.drawLine(QPointF(3, 12), QPointF(21, 12));
    p.setBrush(ink);
    p.drawPolygon(QPolygonF({{12, 2}, {9, 6}, {15, 6}}));
    p.drawPolygon(QPolygonF({{12, 22}, {9, 18}, {15, 18}}));
    p.drawPolygon(QPolygonF({{2, 12}, {6, 9}, {6, 15}}));
    p.drawPolygon(QPolygonF({{22, 12}, {18, 9}, {18, 15}}));
  } else if (is("port")) {
    pen(ink, 1.5);
    p.setBrush(QColor(120, 156, 198));
    p.drawRect(QRectF(2.5, 8, 8, 12));
    pen(QColor(230, 70, 70), 2.2);
    p.drawLine(QPointF(10.5, 14), QPointF(20, 8));
    p.setPen(QPen(QColor(20, 20, 24), 1.2));
    p.setBrush(QColor(240, 200, 40));
    p.drawEllipse(QPointF(10.5, 14), 3.3, 3.3);
  } else if (is("sketch")) {
    pen(accent, 2.0);
    p.drawPolyline(QPolygonF({{4, 19}, {9, 9}, {15, 15}, {20, 5}}));
    p.setPen(QPen(ink, 1.2));
    p.setBrush(Qt::white);
    for (const QPointF& q : {QPointF(4, 19), QPointF(9, 9), QPointF(15, 15), QPointF(20, 5)})
      p.drawEllipse(q, 2.2, 2.2);
  } else if (is("recommend")) {
    QPainterPath path(QPointF(4, 19));
    path.cubicTo(QPointF(14, 19), QPointF(10, 5), QPointF(20, 5));
    pen(QColor(60, 170, 90), 2.6);
    p.drawPath(path);
    p.setPen(QPen(ink, 1.2));
    p.setBrush(QColor(240, 200, 40));
    p.drawEllipse(QPointF(4, 19), 2.6, 2.6);
    p.drawEllipse(QPointF(20, 5), 2.6, 2.6);
  } else if (is("queue")) {
    const QColor cols[3] = {QColor(225, 60, 60), QColor(235, 150, 30), QColor(60, 130, 225)};
    for (int i = 0; i < 3; ++i) {
      QPainterPath path(QPointF(3, 17 + i * 2.5 - 5));
      path.cubicTo(QPointF(11, 17 + i * 2.5 - 5), QPointF(12, 7 + i * 2.5), QPointF(21, 7 + i * 2.5));
      pen(cols[i], 2.0);
      p.drawPath(path);
    }
  } else if (is("measure")) {
    p.save();
    p.translate(12, 12);
    p.rotate(-35);
    pen(ink, 1.4);
    p.setBrush(QColor(245, 215, 110));
    p.drawRect(QRectF(-10, -3.5, 20, 7));
    for (int k = 0; k <= 4; ++k) {
      const qreal x = -7 + k * 3.5;
      p.drawLine(QPointF(x, -3.5), QPointF(x, k % 2 ? -1.5 : 0.5));
    }
    p.restore();
  } else if (is("clash")) {
    pen(ink, 1.4);
    p.setBrush(QColor(120, 156, 198));
    p.drawRect(QRectF(3, 3, 12, 12));
    p.setBrush(QColor(170, 196, 226));
    p.drawRect(QRectF(9, 9, 12, 12));
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(230, 60, 60));
    p.drawRect(QRectF(9.7, 9.7, 4.6, 4.6));
  } else if (is("delete")) {
    pen(QColor(200, 50, 50), 1.6);
    p.setBrush(QColor(250, 225, 225));
    p.drawRect(QRectF(6, 7, 12, 14));
    p.drawLine(QPointF(4, 6), QPointF(20, 6));
    p.drawLine(QPointF(10, 4), QPointF(14, 4));
    p.drawLine(QPointF(10, 10), QPointF(10, 18));
    p.drawLine(QPointF(14, 10), QPointF(14, 18));
  } else if (is("commit")) {
    pen(QColor(40, 150, 70), 3.0);
    p.drawPolyline(QPolygonF({{4, 12.5}, {9.5, 18}, {20, 6}}));
  } else if (is("reverify")) {
    pen(accent, 2.2);
    p.drawArc(QRectF(4, 4, 16, 16), 60 * 16, 270 * 16);
    p.setBrush(accent);
    p.setPen(Qt::NoPen);
    p.drawPolygon(QPolygonF({{17, 1.5}, {21.5, 6.5}, {15, 8}}));
  } else if (is("undo") || is("redo")) {
    if (is("redo")) {
      p.translate(24, 0);
      p.scale(-1, 1);
    }
    QPainterPath path(QPointF(19, 19));
    path.cubicTo(QPointF(20, 9), QPointF(12, 7), QPointF(6, 9));
    pen(ink, 2.2);
    p.drawPath(path);
    p.setBrush(ink);
    p.setPen(Qt::NoPen);
    p.drawPolygon(QPolygonF({{2.5, 9.5}, {8, 5}, {8.5, 13}}));
  } else if (is("frame")) {
    pen(ink, 2.0);
    for (int sx : {-1, 1})
      for (int sy : {-1, 1}) {
        const QPointF c(12 + sx * 8, 12 + sy * 8);
        p.drawLine(c, c - QPointF(sx * 5, 0));
        p.drawLine(c, c - QPointF(0, sy * 5));
      }
    p.setBrush(QColor(120, 156, 198));
    pen(ink, 1.2);
    p.drawRect(QRectF(8, 8, 8, 8));
  }
  return pm;
}

}  // namespace

QIcon tool_icon(const char* key) {
  QIcon icon;
  icon.addPixmap(draw(key));
  return icon;
}
