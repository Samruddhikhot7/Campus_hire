// Download my data, delete a résumé or the account, view the consent log.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";

import { call, raw } from "../client";
import { keys, useResumes } from "../queries";
import type { ConsentRow } from "../types";
import { Card, Empty, ErrorState, Loading, Notice, PageTitle } from "../ui";
import { day, parseWord } from "../words";

export default function Privacy() {
  const qc = useQueryClient();
  const resumes = useResumes();
  const log = useQuery({ queryKey: keys.consents, queryFn: () => call<ConsentRow[]>("getConsentsApiV1MeConsentsGet") });
  const [asking, setAsking] = useState<string | null>(null);

  const download = useMutation({
    mutationFn: async () => {
      const blob = await (await raw("exportMeApiV1MeExportGet")).blob();
      const href = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = href;
      a.download = "my-data.json";
      a.click();
      URL.revokeObjectURL(href);
    },
  });
  const deleteResume = useMutation({
    mutationFn: (id: string) => call("deleteResumeApiV1ResumesResumeIdDelete", { params: { resume_id: id } }),
    onSuccess: () => {
      setAsking(null);
      void qc.invalidateQueries();
    },
  });
  const deleteAccount = useMutation({
    mutationFn: () => call<{ deletion_request_id: string; status: string }>("deleteMeApiV1MeDelete"),
    onSuccess: () => setAsking(null),
  });

  return (
    <div className="space-y-4">
      <PageTitle>Privacy</PageTitle>
      <Card title="Download my data" id="privacy-download">
        <p className="text-sm">A JSON file with your résumé records, confirmed profile, analyses and consent log.</p>
        <button className="btn-primary mt-2" onClick={() => download.mutate()} disabled={download.isPending}>
          {download.isPending ? "Preparing…" : "Download my data"}
        </button>
        {download.isError && <ErrorState error={download.error} />}
      </Card>

      <Card title="Delete a résumé" id="privacy-resumes">
        {resumes.isPending && <Loading what="your résumés" />}
        {resumes.isError && <ErrorState error={resumes.error} />}
        {resumes.data?.length === 0 && <Empty>No résumés stored.</Empty>}
        <ul className="space-y-2">
          {resumes.data?.map((r) => (
            <li key={r.id} className="flex flex-wrap items-center gap-2 text-sm">
              <span>
                {r.file_type.toUpperCase()} uploaded {day(r.created_at)} ({parseWord(r.parse_status)})
              </span>
              {asking === r.id ? (
                <span role="group" aria-label="Confirm deletion" className="flex gap-2">
                  <button className="btn-danger" onClick={() => deleteResume.mutate(r.id)} disabled={deleteResume.isPending}>
                    Yes, delete this résumé
                  </button>
                  <button className="btn-secondary" onClick={() => setAsking(null)}>
                    Cancel
                  </button>
                </span>
              ) : (
                <button className="btn-secondary" onClick={() => setAsking(r.id)} aria-label={`Delete the résumé uploaded ${day(r.created_at)}`}>
                  Delete
                </button>
              )}
            </li>
          ))}
        </ul>
        {deleteResume.isSuccess && <Notice>The résumé and its profile were deleted.</Notice>}
        {deleteResume.isError && <ErrorState error={deleteResume.error} />}
      </Card>

      <Card title="Delete my account" id="privacy-account">
        <p className="text-sm">This asks the placement office to delete your account and all your data.</p>
        {asking === "account" ? (
          <div className="mt-2 flex gap-2">
            <button className="btn-danger" onClick={() => deleteAccount.mutate()} disabled={deleteAccount.isPending}>
              Yes, request deletion
            </button>
            <button className="btn-secondary" onClick={() => setAsking(null)}>
              Cancel
            </button>
          </div>
        ) : (
          <button className="btn-secondary mt-2" onClick={() => setAsking("account")}>
            Request account deletion
          </button>
        )}
        {deleteAccount.data && <Notice>Deletion requested (status: {deleteAccount.data.status}).</Notice>}
        {deleteAccount.isError && <ErrorState error={deleteAccount.error} />}
      </Card>

      <Card title="Consent log" id="privacy-consents">
        {log.isPending && <Loading what="the consent log" />}
        {log.isError && <ErrorState error={log.error} />}
        {log.data?.length === 0 && <Empty>No consent recorded yet.</Empty>}
        {log.data && log.data.length > 0 && (
          <table className="w-full text-left text-sm">
            <thead>
              <tr>
                <th scope="col" className="py-1">Date</th>
                <th scope="col">Change</th>
                <th scope="col">Policy</th>
              </tr>
            </thead>
            <tbody>
              {log.data.map((c) => (
                <tr key={c.at} className="border-t border-gray-200">
                  <td className="py-1">{day(c.at)}</td>
                  <td>{c.granted ? "consent given" : "consent withdrawn"}</td>
                  <td>{c.policy_version}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <p className="mt-2 text-sm">
          <Link to="/consent" className="text-blue-800 underline">
            Change your consent
          </Link>
        </p>
      </Card>
    </div>
  );
}
