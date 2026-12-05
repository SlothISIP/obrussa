#pragma once
#include <QByteArray>
#include <QObject>
#include <QString>
#include <functional>

class QNetworkAccessManager;

// Transport for the LLM window. It knows nothing about commands: it posts the request body the kernel
// types built and hands the response body back. Off unless ANTHROPIC_API_KEY is set. The key is read
// from the environment on each ask, goes only into the x-api-key header, and is never logged, stored or
// put in a signal. OBRUSSA_LLM_URL replaces the endpoint (a loopback stand-in for the proofs).
class LlmClient : public QObject {
  Q_OBJECT
 public:
  explicit LlmClient(QObject* parent = nullptr);

  // True when there is a key (or a responder installed by a proof flag).
  bool enabled() const;
  // Sends one request. The answer arrives once, as answered(serial, ...). Returns the serial.
  quint64 ask(const QByteArray& request_json);
  // Proof flags only: the responder answers every ask from the request body, and nothing goes out.
  using Responder = std::function<QByteArray(const QByteArray& request)>;
  void setResponder(Responder r);
  static QString defaultEndpoint();

 signals:
  // `body` is the response body (an API error body counts); `error_en` is set only when there is no
  // body at all (no network, timeout). Never carries the key.
  void answered(quint64 serial, const QByteArray& body, const QString& error_en);

 private:
  QNetworkAccessManager* nam_ = nullptr;
  quint64 serial_ = 0;
  Responder responder_;
};
