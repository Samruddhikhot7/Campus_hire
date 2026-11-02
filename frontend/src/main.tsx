import { lazy, StrictMode, Suspense } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import StudentApp from "./student/StudentApp";
import "./index.css";

const root = document.getElementById("root");
if (!root) throw new Error("#root element missing");

// /admin/* is the placement office's dashboard (loaded on demand: students never download it);
// everything else is the student dashboard.
const App = lazy(() => import("./App"));

createRoot(root).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route path="/admin/*" element={<Suspense fallback={<p role="status">Loading…</p>}><App /></Suspense>} />
        <Route path="/*" element={<StudentApp />} />
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
