#include "llm_client.h"
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QTimer>
#include <QUrl>

namespace {
constexpr int kTimeoutMs = 20000;
}

LlmClient::LlmClient(QObject* parent) : QObject(parent), nam_(new QNetworkAccessManager(this)) {}

QString LlmClient::defaultEndpoint() {
  const QByteArray over = qgetenv("OBRUSSA_LLM_URL");
  return over.isEmpty() ? QStringLiteral("https://api.anthropic.com/v1/messages") : QString::fromUtf8(over);
}

bool LlmClient::enabled() const { return bool(responder_) || !qgetenv("ANTHROPIC_API_KEY").isEmpty(); }

void LlmClient::setResponder(Responder r) { responder_ = std::move(r); }

quint64 LlmClient::ask(const QByteArray& request_json) {
  const quint64 serial = ++serial_;
  if (responder_) {
    const QByteArray body = responder_(request_json);
    QTimer::singleShot(0, this, [this, serial, body] { emit answered(serial, body, QString()); });
    return serial;
  }
  const QByteArray key = qgetenv("ANTHROPIC_API_KEY");
  if (key.isEmpty()) {
    QTimer::singleShot(0, this, [this, serial] { emit answered(serial, QByteArray(), QStringLiteral("no key")); });
    return serial;
  }
  QNetworkRequest req{QUrl(defaultEndpoint())};
  req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
  req.setRawHeader("x-api-key", key);
  req.setRawHeader("anthropic-version", "2023-06-01");
  req.setTransferTimeout(kTimeoutMs);
  QNetworkReply* reply = nam_->post(req, request_json);
  connect(reply, &QNetworkReply::finished, this, [this, reply, serial] {
    const QByteArray body = reply->readAll();
    // An HTTP error status with a JSON body is still an answer: the kernel reader maps it to "unavailable".
    // Only "nothing came back" is reported as a transport error, and the message never quotes the request.
    const QString err = body.isEmpty() ? QStringLiteral("transport error %1").arg(static_cast<int>(reply->error()))
                                       : QString();
    reply->deleteLater();
    emit answered(serial, body, err);
  });
  return serial;
}
