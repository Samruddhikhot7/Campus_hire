import { useState } from "react";

import { devSignIn, DEV_AUTH, login } from "../session";
import { PageTitle } from "../ui";

export default function SignIn() {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [devId, setDevId] = useState<string>(() => crypto.randomUUID());
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    if (DEV_AUTH) {
      devSignIn(devId.trim());
      return;
    }
    setBusy(true);
    try {
      if (!(await login(username, password))) setError("The username or password was not recognised.");
    } catch {
      setError("Sign-in is not available right now. Try again later.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-md">
      <PageTitle>Sign in</PageTitle>
      <form onSubmit={submit} className="space-y-4 rounded-lg border border-gray-300 bg-white p-6" aria-describedby={error ? "signin-error" : undefined}>
        {DEV_AUTH ? (
          <>
            <p className="text-sm text-gray-800">Development sign-in: your student id is kept in this tab's memory only.</p>
            <label className="block text-sm font-medium" htmlFor="dev-id">
              Student id
            </label>
            <input id="dev-id" className="input font-mono" value={devId} onChange={(e) => setDevId(e.target.value)} required />
          </>
        ) : (
          <>
            <div>
              <label className="block text-sm font-medium" htmlFor="username">
                College username
              </label>
              <input id="username" className="input" autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required />
            </div>
            <div>
              <label className="block text-sm font-medium" htmlFor="password">
                Password
              </label>
              <input id="password" type="password" className="input" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
            </div>
          </>
        )}
        {error && (
          <p id="signin-error" role="alert" className="text-sm text-red-900">
            {error}
          </p>
        )}
        <button className="btn-primary w-full" disabled={busy}>
          {busy ? "Signing in…" : "Sign in"}
        </button>
      </form>
    </div>
  );
}
