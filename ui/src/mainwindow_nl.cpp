#include "mainwindow.h"
#include "entity_label.h"
#include "llm_client.h"
#include "obrussa/nl_llm.h"
#include <QDockWidget>
#include <QEventLoop>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

namespace {

QString nl_verdict(const obrussa::CmdOut& o) {
  if (o.extra.at("ok").as_bool()) return QString::fromUtf8("passed");
  QStringList codes;
  if (o.extra.at("checks").kind == obrussa::Json::ARR) {
    for (const auto& c : o.extra.at("checks").a) {
      if (c.at("pass").as_bool()) continue;
      const std::string id = c.at("id").as_str();
      QString one = QString::fromStdString(id);
      const QString gloss = code_label(id);
      if (!gloss.isEmpty()) one += QString::fromUtf8(" (%1)").arg(gloss);
      if (!codes.contains(one)) codes << one;
    }
  }
  QString line = QString::fromUtf8("failed");
  if (!codes.isEmpty()) line += QLatin1Char(' ') + codes.join(QStringLiteral(", "));
  return line;
}

}  // namespace

void MainWindow::initNlDock(QMenu* viewm) {
  auto* dock = new QDockWidget(QString::fromUtf8("AI command"), this);
  dock->setAllowedAreas(Qt::BottomDockWidgetArea | Qt::RightDockWidgetArea);
  auto* box = new QWidget(dock);
  auto* lay = new QVBoxLayout(box);
  lay->setContentsMargins(6, 4, 6, 4);
  lay->setSpacing(4);
  nl_log_ = new QPlainTextEdit(box);
  nl_log_->setReadOnly(true);
  nl_preview_ = new QLabel(box);
  nl_preview_->setWordWrap(true);
  auto* row = new QHBoxLayout;
  nl_input_ = new QLineEdit(box);
  nl_input_->setPlaceholderText(
      QString::fromUtf8("e.g. recommend from the generator HV terminal to the switchboard panel HV input"));
  nl_run_btn_ = new QPushButton(QString::fromUtf8("Execute"), box);
  nl_run_btn_->setEnabled(false);
  row->addWidget(nl_input_, 1);
  row->addWidget(nl_run_btn_);
  lay->addWidget(nl_log_, 1);
  lay->addWidget(nl_preview_);
  lay->addLayout(row);
  dock->setWidget(box);
  addDockWidget(Qt::BottomDockWidgetArea, dock);
  if (viewm) viewm->addAction(dock->toggleViewAction());
  llm_ = new LlmClient(this);
  connect(llm_, &LlmClient::answered, this, &MainWindow::nlLlmAnswered);
  nl_log_->appendPlainText(llm_->enabled()
      ? QString::fromUtf8("LLM window: on. For a sentence the rules cannot read, the sentence and the document's list of names and IDs "
                          "go out to an external LLM. Coordinates and sizes do not.")
      : QString::fromUtf8("LLM window: off (ANTHROPIC_API_KEY is not set). Only the rule grammar is used."));
  connect(nl_input_, &QLineEdit::returnPressed, this, &MainWindow::nlSubmit);
  connect(nl_input_, &QLineEdit::textEdited, this, [this] {
    nl_llm_serial_ = 0;  // an answer to the old sentence is no longer wanted
    nl_from_llm_ = false;
    nl_armed_ = false;
    if (nl_run_btn_) nl_run_btn_->setEnabled(false);
    if (nl_preview_) nl_preview_->clear();
  });
  connect(nl_run_btn_, &QPushButton::clicked, this, &MainWindow::nlRun);
}

QString MainWindow::nlPreview(const obrussa::NlParse& parsed) const {
  QStringList lines;
  for (const auto& c : parsed.cmds) {
    if (c.cmd == "RecommendRun") {
      lines << QString::fromUtf8("Recommend %1 → %2")
                   .arg(entity_name(doc_, c.payload.at("a_port").as_str()),
                        entity_name(doc_, c.payload.at("b_port").as_str()));
    } else if (c.cmd == "RecommendQueue") {
      lines << QString::fromUtf8("Recommend all: %1 pairs")
                   .arg(static_cast<int>(c.payload.at("jobs").a.size()));
    } else if (c.cmd == "SetCorridor") {
      lines << QString::fromUtf8("%1 %2")
                   .arg(c.payload.at("prefer").as_bool() ? QString::fromUtf8("Preferred corridor")
                                                         : QString::fromUtf8("Forbidden zone"),
                        entity_name(doc_, c.payload.at("solid").as_str()));
    } else if (c.cmd == "SetRunGroup") {
      lines << QString::fromUtf8("Redundancy %1 · %2")
                   .arg(entity_name(doc_, c.payload.at("run_id").as_str()),
                        QString::fromStdString(c.payload.at("group").as_str()));
    } else if (c.payload.has("run_id")) {
      lines << QString::fromUtf8("%1 %2")
                   .arg(QString::fromStdString(c.cmd),
                        entity_name(doc_, c.payload.at("run_id").as_str()));
    } else {
      lines << QString::fromStdString(c.cmd);
    }
  }
  return lines.join(QLatin1Char('\n'));
}

void MainWindow::nlSubmit() {
  const QString sentence = nl_input_ ? nl_input_->text() : QString();
  obrussa::NlContext ctx;
  if (view_) ctx.selected_id = view_->selectedId().toStdString();
  nl_last_ = obrussa::parse_nl(doc_, sentence.toUtf8().toStdString(), ctx);
  nl_llm_serial_ = 0;
  nl_from_llm_ = false;
  nl_ran_ = false;
  nl_out_ = {};
  nl_out_.ok = false;
  nl_armed_ = false;
  if (nl_run_btn_) nl_run_btn_->setEnabled(false);
  if (nl_preview_) nl_preview_->clear();
  if (nl_log_) {
    nl_log_->appendPlainText(QString::fromUtf8("› %1").arg(sentence));
    nl_log_->appendPlainText(QString::fromStdString(nl_last_.message));
  }
  if (!nl_last_.ok) {
    if (nl_log_) {
      for (int i = 0; i < static_cast<int>(nl_last_.alternatives.size()); ++i)
        nl_log_->appendPlainText(
            QString::fromUtf8("%1. %2")
                .arg(i + 1)
                .arg(QString::fromStdString(nl_last_.alternatives[static_cast<size_t>(i)].label)));
    }
    if (llm_ && llm_->enabled() && obrussa::llm_escalates(nl_last_.error_code))
      nlAskLlm(sentence, ctx);
    return;
  }
  if (!nl_last_.mutates) {
    nl_out_ = nlExecute(nl_last_, false);
    nl_ran_ = true;
    return;
  }
  nl_pending_ = nl_last_;
  nl_armed_ = true;
  if (nl_preview_) nl_preview_->setText(nlPreview(nl_last_));
  if (nl_run_btn_) nl_run_btn_->setEnabled(true);
}

void MainWindow::nlRun() {
  if (!nl_armed_) return;
  nl_armed_ = false;
  if (nl_run_btn_) nl_run_btn_->setEnabled(false);
  nl_out_ = nlExecute(nl_pending_, false);
  nl_ran_ = true;
}

void MainWindow::nlAskLlm(const QString& sentence, const obrussa::NlContext& ctx) {
  nl_llm_ctx_ = ctx;
  if (nl_log_)
    nl_log_->appendPlainText(QString::fromUtf8("The rules could not read this sentence. Asking the LLM…"));
  const obrussa::Json req = obrussa::llm_request(doc_, sentence.toUtf8().toStdString(), ctx);
  nl_llm_serial_ = llm_->ask(QByteArray::fromStdString(obrussa::dump_json(req)));
}

void MainWindow::nlLlmAnswered(quint64 serial, const QByteArray& body, const QString& error_en) {
  if (serial == 0 || serial != nl_llm_serial_) return;  // stale: the sentence changed meanwhile
  nl_llm_serial_ = 0;
  obrussa::NlParse p = error_en.isEmpty()
      ? obrussa::llm_read_response(doc_, std::string_view(body.constData(), static_cast<size_t>(body.size())),
                                 nl_llm_ctx_)
      : obrussa::llm_unavailable(error_en.toStdString());
  nl_last_ = p;
  nl_from_llm_ = true;
  if (nl_log_) nl_log_->appendPlainText(QString::fromStdString(p.message));
  if (!p.ok) return;
  // A model's reading never runs by itself, mutating or not: the user sees it and presses Execute.
  nl_pending_ = p;
  nl_armed_ = true;
  if (nl_preview_) nl_preview_->setText(nlPreview(p));
  if (nl_run_btn_) nl_run_btn_->setEnabled(true);
}

void MainWindow::setLlmResponder(std::function<QByteArray(const QByteArray&)> r) {
  if (llm_) llm_->setResponder(std::move(r));
}

obrussa::CmdOut MainWindow::nlExecute(const obrussa::NlParse& parsed, bool interactive) {
  obrussa::CmdOut last;
  last.ok = false;
  last.code = "EMPTY";
  if (parsed.cmds.empty()) return last;
  for (const auto& c : parsed.cmds) {
    obrussa::CmdOut o;
    if (c.cmd == "RecommendRun") {
      o = runRecommend(c.payload.at("a_port").as_str(), c.payload.at("b_port").as_str(),
                       c.payload.at("spec_id").as_str(), interactive);
    } else if (c.cmd == "RecommendQueue") {
      o = runRecommendQueue(interactive, c.payload.at("jobs"));
    } else {
      o = cmd(c.cmd, c.payload);
      refreshStatus();
      if (o.ok && c.cmd == "VerifyReport") {
        const QString rid = QString::fromStdString(c.payload.at("run_id").as_str());
        if (view_) view_->setSelectedId(rid);
        fillChecksTable(rid);
        if (nl_log_) nl_log_->appendPlainText(nl_verdict(o));
      }
    }
    if (!o.ok) {
      if (nl_log_) {
        QString line = cmd_fail_text(o, &doc_);
        line.replace(QLatin1Char('\n'), QStringLiteral(" · "));
        nl_log_->appendPlainText(line);
      }
      return o;
    }
    last = o;
  }
  return last;
}

QString MainWindow::proveNl(const QString& kind, const QString& sentence) {
  newDoc();
  QString err;
  if (!loadDemoScene(kind.toUtf8().constData(), &err))
    return QStringLiteral("FAIL nl code=LOAD ") + err;
  auto nver = [this] {
    int n = 0;
    for (const auto& kv : doc_.runs)
      if (kv.second.status == obrussa::RunStatus::verified) ++n;
    return n;
  };
  const int before = nver();
  if (nl_input_) nl_input_->setText(sentence);
  nlSubmit();
  if (nl_llm_serial_ != 0) {  // the rule parser gave up and the LLM window was asked
    QEventLoop loop;
    QTimer tick;
    tick.setInterval(20);
    QTimer::singleShot(8000, &loop, &QEventLoop::quit);
    connect(&tick, &QTimer::timeout, &loop, [&] { if (nl_llm_serial_ == 0) loop.quit(); });
    tick.start();
    loop.exec();
  }
  if (nl_last_.ok && (nl_last_.mutates || nl_from_llm_)) nlRun();
  const int after = nver();
  if (!nl_last_.ok) {
    QString line = QStringLiteral("FAIL nl code=") + QString::fromStdString(nl_last_.error_code);
    if (nl_last_.error_code == "NL_AMBIGUOUS") {
      QStringList labs;
      for (const auto& a : nl_last_.alternatives) labs << QString::fromStdString(a.label);
      line += QLatin1Char(' ');
      line += labs.join(QStringLiteral(" | "));
    } else if (!nl_last_.message.empty()) {
      line += QLatin1Char(' ');
      line += QString::fromStdString(nl_last_.message);
    }
    return line;
  }
  const bool recommend = nl_last_.intent == "recommend";
  const bool count_ok = !recommend || after == before + 1;
  if (nl_ran_ && nl_out_.ok && count_ok) {
    return QStringLiteral("PROVED nl intent=%1 cmds=%2 verified_before=%3 verified_after=%4 run=%5%6")
        .arg(QString::fromStdString(nl_last_.intent))
        .arg(static_cast<int>(nl_last_.cmds.size()))
        .arg(before)
        .arg(after)
        .arg(QString::fromStdString(nl_out_.id))
        .arg(nl_from_llm_ ? QStringLiteral(" via=llm") : QString());
  }
  QString code = QString::fromStdString(nl_out_.code);
  if (code.isEmpty()) code = QStringLiteral("EXEC");
  QString extra;
  if (!nl_ran_)
    extra = QString::fromUtf8("Not executed");
  else if (recommend && nl_out_.ok && !count_ok)
    extra = QString::fromUtf8("verified %1 %2").arg(before).arg(after);
  else {
    extra = cmd_fail_text(nl_out_, &doc_);
    extra.replace(QLatin1Char('\n'), QLatin1Char(' '));
  }
  return QStringLiteral("FAIL nl code=%1 %2").arg(code, extra);
}
