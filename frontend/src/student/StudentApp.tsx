// The student dashboard: sign-in, consent, then exactly five main tabs (docs/architecture.md,
// "Navigation"); Privacy & consent is a header link, detail views are not tabs. A student sees only their own data: every call carries their own identity
// and the API returns only their rows.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { type ReactNode, useEffect, useState, useSyncExternalStore } from "react";
import { Navigate, NavLink, Route, Routes, useLocation } from "react-router-dom";

import { ApiError } from "../api";
import { resetSimulation } from "./provenance";
import { useMe } from "./queries";
import AnalysisScreen from "./screens/Analysis";
import { ApplicationScreen, Applications } from "./screens/Applications";
import Companies from "./screens/Companies";
import Consent from "./screens/Consent";
import Home from "./screens/Home";
import Plan from "./screens/Plan";
import Privacy from "./screens/Privacy";
import ResumeScreen from "./screens/Resume";
import SignIn from "./screens/SignIn";
import { refresh, signedIn, signOut, subscribe } from "./session";
import { ErrorState, Loading, SimulationBanner } from "./ui";

export const NAV = [
  ["/", "Dashboard"],
  ["/resume", "My Resume"],
  ["/companies", "Companies"],
  ["/applications", "My Applications"],
  ["/skills", "Skill Development"],
] as const;

export function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: (n, e) => !(e instanceof ApiError && e.status < 500) && n < 2, refetchOnWindowFocus: true },
    },
  });
}

export function Layout({ children, nav = true }: { children: ReactNode; nav?: boolean }) {
  return (
    <div className="min-h-screen bg-gray-50 text-gray-900">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-10 focus:rounded focus:bg-white focus:p-2">
        Skip to content
      </a>
      <SimulationBanner />
      <header className="border-b border-gray-300 bg-white">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
          <p className="text-lg font-semibold">Campus Placement</p>
          {nav && (
            <>
              <nav aria-label="Main" className="order-last w-full sm:order-none sm:w-auto">
                <ul className="flex flex-wrap gap-1">
                  {NAV.map(([to, label]) => (
                    <li key={to}>
                      <NavLink
                        to={to}
                        end={to === "/"}
                        className={({ isActive }) => `block rounded px-2 py-1 text-sm ${isActive ? "bg-blue-800 text-white" : "text-gray-900 hover:bg-gray-100"}`}
                      >
                        {label}
                      </NavLink>
                    </li>
                  ))}
                </ul>
              </nav>
              <NavLink to="/privacy" className="ml-auto text-sm text-blue-800 underline">
                Privacy &amp; consent
              </NavLink>
              <button
                className="btn-secondary"
                onClick={() => {
                  resetSimulation();
                  void signOut();
                }}
              >
                Sign out
              </button>
            </>
          )}
        </div>
      </header>
      <main id="main" className="mx-auto max-w-5xl px-4 py-6">
        {children}
      </main>
    </div>
  );
}

// Signed in, but nothing else until consent is active (the Consent and Privacy screens excepted).
function Gate({ children }: { children: ReactNode }) {
  const me = useMe();
  const location = useLocation();
  if (me.isPending) return <Loading what="your account" />;
  if (me.isError) return <ErrorState error={me.error} retry={() => void me.refetch()} />;
  const open = location.pathname === "/consent" || location.pathname === "/privacy";
  if (!me.data.consent.active && !open) return <Navigate to="/consent" replace />;
  return <>{children}</>;
}

function Session() {
  const isIn = useSyncExternalStore(subscribe, signedIn);
  const [restoring, setRestoring] = useState(true);
  useEffect(() => {
    // A reload loses the in-memory token: the HttpOnly refresh cookie restores the session.
    refresh().finally(() => setRestoring(false));
  }, []);
  if (restoring && !isIn)
    return (
      <Layout nav={false}>
        <Loading what="your session" />
      </Layout>
    );
  if (!isIn)
    return (
      <Layout nav={false}>
        <SignIn />
      </Layout>
    );
  return (
    <Layout>
      <Gate>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/consent" element={<Consent />} />
          <Route path="/companies" element={<Companies />} />
          <Route path="/resume" element={<ResumeScreen />} />
          <Route path="/applications" element={<Applications />} />
          <Route path="/applications/:applicationId" element={<ApplicationScreen />} />
          <Route path="/applications/:applicationId/analyses/:analysisId" element={<AnalysisScreen />} />
          <Route path="/analysis/:analysisId" element={<AnalysisScreen />} />
          <Route path="/skills" element={<Plan />} />
          <Route path="/plan" element={<Navigate to="/skills" replace />} />
          <Route path="/history" element={<Navigate to="/applications" replace />} />
          <Route path="/privacy" element={<Privacy />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Gate>
    </Layout>
  );
}

export default function StudentApp() {
  const [client] = useState(makeQueryClient);
  const isIn = useSyncExternalStore(subscribe, signedIn);
  useEffect(() => {
    if (!isIn) client.clear(); // nothing of one student's data survives a sign-out
  }, [client, isIn]);
  return (
    <QueryClientProvider client={client}>
      <Session />
    </QueryClientProvider>
  );
}
