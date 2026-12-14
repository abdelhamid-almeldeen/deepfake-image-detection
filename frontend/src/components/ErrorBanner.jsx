export default function ErrorBanner({ error, fallbackCode = "request_error", onDismiss = null }) {
  if (!error) return null;

  return (
    <div className="error-banner" role="alert">
      <div className="error-banner-body">
        <span className="error-code">
          {error.status ? `HTTP ${error.status}` : "Client"} · {error.code || fallbackCode}
        </span>
        <p>{error.message}</p>
      </div>
      {onDismiss && (
        <button
          type="button"
          className="btn-dismiss"
          onClick={onDismiss}
          aria-label="Dismiss error"
        >
          Dismiss
        </button>
      )}
    </div>
  );
}
