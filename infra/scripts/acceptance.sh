#!/usr/bin/env bash
# Acceptance on a clean stack (make acceptance): a separate Compose project with its own empty
# volumes, FIXTURE data only, torn down afterwards. Your development stack is not touched.
#
#   1. build and start every service (project campus_accept, API on :18000, web on :15173);
#   2. migrate, import the FIXTURE taxonomy, register the SIMULATION serving cell from
#      results/placement_study/ (if present), approve it as a second editor and promote it;
#   3. run the Playwright journeys: an admin creates a company and postings, a student uploads
#      the FIXTURE PDF, confirms the profile and applies above and below the fixed 0.25.
#
# Needs DEV_AUTH_ENABLED=true in .env (development sign-in; never in production).
set -euo pipefail

cd "$(dirname "$0")/../.."
export API_PORT="${ACCEPT_API_PORT:-18000}" WEB_PORT="${ACCEPT_WEB_PORT:-15173}"
C=(docker compose -p campus_accept)
API="http://127.0.0.1:${API_PORT}/api/v1"
ED1=(-H "X-Dev-Admin-Id: 00000000-0000-0000-0000-0000000000a1" -H "X-Dev-Role: admin_editor")
ED2=(-H "X-Dev-Admin-Id: 00000000-0000-0000-0000-0000000000a2" -H "X-Dev-Role: admin_editor")

grep -q '^DEV_AUTH_ENABLED=true' .env || { echo "acceptance: set DEV_AUTH_ENABLED=true in .env" >&2; exit 2; }
trap '"${C[@]}" down -v --remove-orphans >/dev/null 2>&1 || true' EXIT

mkdir -p results/placement results/placement_study data/models/similarity
"${C[@]}" up -d --build --wait
"${C[@]}" exec -T api alembic upgrade head
"${C[@]}" exec -T api python -m app.services.taxonomy import - --format csv < tests/fixtures/FIXTURE_taxonomy.csv

REGISTRY=results/placement_study/models/registry_serving_choice.json
if [[ -f "$REGISTRY" ]]; then
  "${C[@]}" exec -T api python -m app.services.model_registry import < "$REGISTRY"
  id=$(curl -fsS "${ED1[@]}" "$API/admin/models/candidates" | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["id"])')
  curl -fsS -o /dev/null -X POST "${ED2[@]}" "$API/admin/models/$id/approve"
  curl -fsS -o /dev/null -X POST "${ED1[@]}" "$API/admin/models/$id/promote"
  echo "acceptance: serving cell $id approved by a second editor and promoted (SIMULATION)"
else
  echo "acceptance: no $REGISTRY; outlooks are the indicative readiness score"
fi

cd frontend
E2E_BASE_URL="http://127.0.0.1:${WEB_PORT}" npx playwright test --project desktop "$@"
