// Server-sent events over fetch: EventSource cannot send the Authorization header, so the
// stream is read with a ReadableStream and parsed here (event: / data: lines, blank line ends).
import { authHeaders } from "./session";

export type SseEvent = { event: string; data: unknown };

export async function stream(path: string, onEvent: (e: SseEvent) => void, signal: AbortSignal): Promise<void> {
  const response = await fetch(path, { headers: { Accept: "text/event-stream", ...authHeaders() }, credentials: "include", signal });
  if (!response.ok || !response.body) throw new Error(`event stream unavailable (${response.status})`);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let end: number;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trim());
      }
      if (!data.length) continue; // a keep-alive comment
      let parsed: unknown = data.join("\n");
      try {
        parsed = JSON.parse(parsed as string);
      } catch {
        // plain text data
      }
      onEvent({ event, data: parsed });
    }
  }
}
