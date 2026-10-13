import { useEffect, useState } from "react";

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "";

type ApiStatus = "checking" | "online" | "offline";

export default function App() {
  const [apiStatus, setApiStatus] = useState<ApiStatus>("checking");

  useEffect(() => {
    const controller = new AbortController();

    fetch(`${apiBaseUrl}/api/v1/health/live`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) {
          throw new Error(`API returned ${response.status}`);
        }
        setApiStatus("online");
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          console.error("API health check failed:", error);
          setApiStatus("offline");
        }
      });

    return () => controller.abort();
  }, []);

  return (
    <main className="page">
      <section className="card" aria-labelledby="page-title">
        <p className="eyebrow">MONOREPO STARTER</p>
        <h1 id="page-title">Your next project starts here.</h1>
        <p className="description">
          A React web client paired with a versioned FastAPI service.
        </p>
        <div className="status" role="status" aria-live="polite">
          <span className={`indicator ${apiStatus}`} />
          API: {apiStatus === "checking" ? "Checking…" : apiStatus}
        </div>
      </section>
    </main>
  );
}
