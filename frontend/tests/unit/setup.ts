import "@testing-library/jest-dom/vitest";

import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

import { resetSimulation } from "../../src/student/provenance";

afterEach(() => {
  cleanup();
  resetSimulation();
});

// jsdom has no ResizeObserver; Recharts' ResponsiveContainer needs one (it renders at 0 size).
// Assigned, not stubbed, so vi.unstubAllGlobals() in a test leaves it in place.
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
};
