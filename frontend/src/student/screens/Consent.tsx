import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";

import { call } from "../client";
import { keys, useMe } from "../queries";
import { Card, ErrorState, Loading, Notice, PageTitle } from "../ui";
import { day } from "../words";

export default function Consent() {
  const me = useMe();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const change = useMutation({
    mutationFn: (granted: boolean) => call("postConsentApiV1MeConsentsPost", { body: { granted, policy_version: me.data?.consent.policy_version } }),
    onSuccess: async (_, granted) => {
      await qc.invalidateQueries({ queryKey: keys.me });
      await qc.invalidateQueries({ queryKey: keys.consents });
      if (granted) navigate("/");
    },
  });

  if (me.isPending) return <Loading what="the consent policy" />;
  if (me.isError) return <ErrorState error={me.error} retry={() => void me.refetch()} />;
  const c = me.data.consent;
  return (
    <div className="space-y-4">
      <PageTitle>Consent</PageTitle>
      <Card title={`How your data is used (policy ${c.policy_version})`} id="consent-purposes">
        {c.purposes && c.purposes.length > 0 ? (
          <ul className="ml-5 list-disc space-y-1 text-sm">
            {c.purposes.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        ) : (
          <p className="text-sm">The placement office has not published the purposes for this policy yet.</p>
        )}
        <p className="mt-3 text-sm text-gray-800">
          You can withdraw at any time, here or on the Privacy screen. Withdrawing stops new analyses; you can still download or delete your data.
        </p>
      </Card>
      <Card title="Your choice" id="consent-choice">
        <p className="text-sm">
          Status: <span className="font-semibold">{c.active ? "consent given" : "no active consent"}</span>
          {c.latest && ` (last change ${day(c.latest.at)}, policy ${c.latest.policy_version})`}
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          {!c.active && (
            <button className="btn-primary" onClick={() => change.mutate(true)} disabled={change.isPending}>
              I agree to policy {c.policy_version}
            </button>
          )}
          {c.active && (
            <button className="btn-secondary" onClick={() => change.mutate(false)} disabled={change.isPending}>
              Withdraw consent
            </button>
          )}
        </div>
        {change.isSuccess && change.variables === false && <Notice>Consent withdrawn. No new analyses run until you agree again.</Notice>}
        {change.isError && <ErrorState error={change.error} />}
      </Card>
    </div>
  );
}
