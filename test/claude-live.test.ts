/**
 * The REAL Claude Code CLI (the SDK's bundled binary) against a fake Anthropic API: what a resident session
 * and `onResult` actually do on the wire. The fake answers streaming POSTs with scripted replies and
 * non-streaming ones (setModel's validation) with a plain message.
 *
 * Script, by the last user message:
 *   - a tool_result: reply "tool said: <its text>";
 *   - text containing "CALL": a tool_use of mcp__srv__echo;
 *   - text containing "SLOW": open the stream and never finish it (until the client goes away);
 *   - text containing "FAIL": a 400 with an Anthropic error body (credit too low), which Claude Code reports
 *     as a "success" result with is_error;
 *   - anything else: reply "reply to: <text>".
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { z } from "zod";
import { LostSessionError, usageOfFailedTurn, type TurnResultInfo } from "../src/adapter.ts";
import { ClaudeBackend } from "../src/claude/backend.ts";
import { ClaudeSession, toolsFingerprint } from "../src/claude/live.ts";
import { runClaudeAgent } from "../src/claude/sdk.ts";
import type { ToolBundle } from "../src/tool.ts";

interface Req {
  model: string;
  messages: Array<{ role: string; content: unknown }>;
}
const requests: Req[] = [];
let slowHit: (() => void) | null = null;

const ev = (type: string, data: unknown) => `event: ${type}\ndata: ${JSON.stringify({ type, ...(data as object) })}\n\n`;
const start = (id: string) => ev("message_start", { message: { id, type: "message", role: "assistant", model: "claude-fake", content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 30, output_tokens: 1 } } });
function textReply(id: string, text: string): string {
  return (
    start(id) +
    ev("content_block_start", { index: 0, content_block: { type: "text", text: "" } }) +
    ev("content_block_delta", { index: 0, delta: { type: "text_delta", text } }) +
    ev("content_block_stop", { index: 0 }) +
    ev("message_delta", { delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 9 } }) +
    ev("message_stop", {})
  );
}
function toolReply(id: string): string {
  return (
    start(id) +
    ev("content_block_start", { index: 0, content_block: { type: "tool_use", id: `toolu_${id}`, name: "mcp__srv__echo", input: {} } }) +
    ev("content_block_delta", { index: 0, delta: { type: "input_json_delta", partial_json: JSON.stringify({ text: "ping" }) } }) +
    ev("content_block_stop", { index: 0 }) +
    ev("message_delta", { delta: { stop_reason: "tool_use", stop_sequence: null }, usage: { output_tokens: 9 } }) +
    ev("message_stop", {})
  );
}

/** The text of a content (string or blocks), tool results' text included. */
function textOfContent(c: unknown): string {
  if (typeof c === "string") return c;
  if (!Array.isArray(c)) return "";
  return c
    .map((b: { type?: string; text?: string; content?: unknown }) => (b.type === "text" ? (b.text ?? "") : b.type === "tool_result" ? textOfContent(b.content) : ""))
    .join("");
}

/**
 * The user's own text in the last USER message, without the reminders Claude Code inserts. (Claude Code
 * sends its environment block as a `system`-role message after it.)
 */
function lastUserText(messages: Req["messages"]): { text: string; toolResult: string | null } {
  const last = messages.filter((m) => m.role === "user").at(-1);
  const c = last?.content;
  if (Array.isArray(c)) {
    const tr = c.find((b: { type?: string }) => b.type === "tool_result") as { content?: unknown } | undefined;
    if (tr) return { text: "", toolResult: textOfContent(tr.content) };
    const texts = c.filter((b: { type?: string; text?: string }) => b.type === "text" && !b.text?.startsWith("<system-reminder>")).map((b: { text?: string }) => b.text ?? "");
    return { text: texts[texts.length - 1] ?? "", toolResult: null };
  }
  return { text: typeof c === "string" ? c : "", toolResult: null };
}

let n = 0;
const anthropic = Bun.serve({
  port: 0,
  idleTimeout: 120,
  async fetch(req) {
    const url = new URL(req.url);
    const body = req.method === "POST" ? ((await req.json().catch(() => ({}))) as { model?: string; stream?: boolean; messages?: Req["messages"] }) : {};
    if (url.pathname.endsWith("/count_tokens")) return Response.json({ input_tokens: 10 });
    if (!url.pathname.endsWith("/v1/messages")) return Response.json({});
    if (!body.stream) {
      return Response.json({ id: "m_check", type: "message", role: "assistant", model: body.model ?? "claude-fake", content: [{ type: "text", text: "ok" }], stop_reason: "end_turn", stop_sequence: null, usage: { input_tokens: 1, output_tokens: 1 } });
    }
    const messages = body.messages ?? [];
    requests.push({ model: body.model ?? "", messages });
    const id = `m${++n}`;
    const { text, toolResult } = lastUserText(messages);
    const headers = { "content-type": "text/event-stream" };
    if (toolResult !== null) return new Response(textReply(id, `tool said: ${toolResult}`), { headers });
    if (text.includes("CALL")) return new Response(toolReply(id), { headers });
    if (text.includes("FAIL")) {
      return Response.json({ type: "error", error: { type: "invalid_request_error", message: "Your credit balance is too low to access the Anthropic API." } }, { status: 400 });
    }
    if (text.includes("SLOW")) {
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(start(id)));
          slowHit?.();
          // Never finished: the client's interrupt is what ends it.
          req.signal.addEventListener("abort", () => {
            try {
              controller.close();
            } catch {}
          });
        },
      });
      return new Response(stream, { headers });
    }
    return new Response(textReply(id, `reply to: ${text}`), { headers });
  },
});

let configDir = "";
const saved = { base: process.env.ANTHROPIC_BASE_URL, key: process.env.ANTHROPIC_API_KEY };
beforeAll(() => {
  configDir = mkdtempSync(join(tmpdir(), "live-claude-"));
  process.env.ANTHROPIC_BASE_URL = `http://localhost:${anthropic.port}`;
  process.env.ANTHROPIC_API_KEY = "sk-ant-fake";
});
afterAll(() => {
  anthropic.stop(true);
  if (saved.base === undefined) delete process.env.ANTHROPIC_BASE_URL;
  else process.env.ANTHROPIC_BASE_URL = saved.base;
  if (saved.key === undefined) delete process.env.ANTHROPIC_API_KEY;
  else process.env.ANTHROPIC_API_KEY = saved.key;
});

const MODEL = "claude-opus-5-5";
const processGone = (pid: number): boolean => {
  try {
    process.kill(pid, 0);
    return false;
  } catch {
    return true;
  }
};
const echoTools = (onCall: (text: string) => void, desc = "Echo a text."): ToolBundle[] => [
  {
    serverName: "srv",
    tools: [
      {
        name: "echo",
        description: desc,
        inputSchema: { text: z.string() },
        handler: async (args: { text: string }) => {
          onCall(args.text);
          return { content: [{ type: "text" as const, text: `echoed ${args.text}` }] };
        },
      },
    ],
  },
];

describe("onResult", () => {
  test("fires before runClaudeAgent resolves, and well before the CLI has exited", async () => {
    let at = 0;
    let info: TurnResultInfo | null = null;
    const r = await runClaudeAgent({
      configDir,
      prompt: "hello",
      model: MODEL,
      onResult: (i) => {
        at = performance.now();
        info = i;
      },
    });
    const resolvedAt = performance.now();
    expect(info).not.toBeNull();
    expect(info!.text).toBe("reply to: hello");
    expect(info!.backendSessionId).toBe(r.sessionId);
    expect(info!.usage.outputTokens).toBeGreaterThan(0);
    // The run resolves only once the process has exited; the result came well before.
    expect(resolvedAt - at).toBeGreaterThan(100);
  }, 60_000);

  test("an API error (an is_error result) is not a result: runClaudeAgent rejects with the turn's usage, onResult never fires", async () => {
    const results: string[] = [];
    const err = await runClaudeAgent({ configDir, prompt: "FAIL please", model: MODEL, onResult: (i) => results.push(i.text) }).then(
      () => null,
      (e: unknown) => e,
    );
    expect(results).toEqual([]);
    expect(err).toBeInstanceOf(Error);
    expect((err as Error).message).toContain("Credit balance is too low");
    expect(usageOfFailedTurn(err)).toMatchObject({ model: MODEL, costUsd: 0 });
  }, 60_000);

  test("a resumed turn's costUsd is that turn's own, not the conversation's restored running total", async () => {
    // Whether this CLI states each result's own usage (`model_usage_since_last_result`, what a turn's cost
    // is read from: sdk.ts turnCostUsd). The devDependency's (SDK 0.3.322) does; that of 0.3.280, still in
    // the peer range, does not, and then the documented fallback applies.
    let statesTurnCost = false;
    const s0 = new ClaudeSession({ configDir, model: MODEL, onMessage: (m) => m.type === "result" && (statesTurnCost = "model_usage_since_last_result" in m) });
    const first = await s0.send("cost one");
    await s0.close();
    const costs = [first.usage.costUsd];
    for (const p of ["cost two", "cost three", "cost four"]) {
      const r = await runClaudeAgent({ configDir, prompt: p, model: MODEL, resumeSessionId: first.sessionId });
      expect(r.sessionId).toBe(first.sessionId);
      costs.push(r.usage.costUsd);
    }
    expect(costs[0]).toBeGreaterThan(0);

    // A resident CLI that resumes the same conversation: its first turn, and the next.
    const s = new ClaudeSession({ configDir, model: MODEL, resumeSessionId: first.sessionId });
    try {
      costs.push((await s.send("cost five")).usage.costUsd);
      costs.push((await s.send("cost six")).usage.costUsd);
    } finally {
      await s.close();
    }

    expect(costs.length).toBe(6);
    if (statesTurnCost) {
      // Six identical turns over five processes, four of them resumes: six equal costs.
      for (const c of costs) expect(c).toBeCloseTo(costs[0]!, 10);
    } else {
      // The fallback (an older CLI): exact between turns of one process, but each resumed process's first
      // turn includes the conversation's restored total. Turns 2-4 are one-shot resumes (k+1 turns so
      // far), turn 5 the resident CLI's first (5 turns so far), turn 6 its second (its own cost only).
      expect(costs[1]).toBeCloseTo(2 * costs[0]!, 10);
      expect(costs[2]).toBeCloseTo(3 * costs[0]!, 10);
      expect(costs[3]).toBeCloseTo(4 * costs[0]!, 10);
      expect(costs[4]).toBeCloseTo(5 * costs[0]!, 10);
      expect(costs[5]).toBeCloseTo(costs[0]!, 10);
    }
  }, 60_000);

  test("ClaudeBackend wires it through", async () => {
    let seen: TurnResultInfo | null = null;
    let resolved = false;
    const backend = new ClaudeBackend({ configDir, defaultModel: MODEL });
    const r = await backend.run({ prompt: "via backend", tools: [] }, { onResult: (i) => (seen = { ...i, text: resolved ? "LATE" : i.text }) });
    resolved = true;
    expect(seen!.text).toBe("reply to: via backend");
    expect(seen!.backendSessionId).toBe(r.backendSessionId);
  }, 60_000);
});

describe("ClaudeSession", () => {
  test("one CLI process serves three turns, each request carrying the turns before it", async () => {
    let inits = 0;
    const s = new ClaudeSession({ configDir, model: MODEL, systemPrompt: "You are a test.", onMessage: (m) => m.type === "system" && m.subtype === "init" && inits++ });
    try {
      const before = requests.length;
      const results: string[] = [];
      const pids: Array<number | null> = [];
      const costs: number[] = [];
      let onResults = 0;
      for (const p of ["one", "two", "three"]) {
        const r = await s.send(p, { onResult: () => onResults++ });
        results.push(r.text);
        costs.push(r.usage.costUsd);
        pids.push(s.pid);
        expect(r.sessionId).toBe(s.sessionId!);
        expect(s.alive).toBe(true);
      }
      expect(results).toEqual(["reply to: one", "reply to: two", "reply to: three"]);
      expect(onResults).toBe(3);
      // Each turn's OWN cost (identical turns), not the process's running total that its result carries.
      expect(costs[0]).toBeGreaterThan(0);
      expect(costs[1]).toBeCloseTo(costs[0]!, 10);
      expect(costs[2]).toBeCloseTo(costs[0]!, 10);
      // ONE process: the pid of the CLI the session spawned never changed, and it is still running. (Claude
      // Code re-emits `system/init`, same session id, at the start of EVERY turn of a streaming input, so
      // the init count is the turn count, not the process count.)
      expect(pids[0]).not.toBeNull();
      expect(new Set(pids).size).toBe(1);
      expect(processGone(pids[0]!)).toBe(false);
      expect(inits).toBe(3);
      const mine = requests.slice(before);
      expect(mine.length).toBe(3);
      const second = JSON.stringify(mine[1]!.messages);
      expect(second).toContain("one");
      expect(second).toContain("reply to: one");
      expect(textOfContent(mine[2]!.messages.filter((m) => m.role === "user").at(-1)!.content)).toContain("three");
    } finally {
      await s.close();
    }
  }, 60_000);

  test("setTools swaps the handler a call reaches, and refuses another tool list", async () => {
    const hits: string[] = [];
    const s = new ClaudeSession({ configDir, model: MODEL, tools: echoTools((t) => hits.push(`A:${t}`)) });
    try {
      const tools: string[] = [];
      const r1 = await s.send("CALL it", { onTool: (name) => tools.push(name) });
      expect(r1.text).toBe("tool said: echoed ping");
      expect(tools).toEqual(["mcp__srv__echo"]);
      s.setTools(echoTools((t) => hits.push(`B:${t}`)));
      const r2 = await s.send("CALL it again");
      expect(r2.text).toBe("tool said: echoed ping");
      expect(hits).toEqual(["A:ping", "B:ping"]);
      expect(() => s.setTools(echoTools(() => {}, "Another description."))).toThrow();
      expect(toolsFingerprint(echoTools(() => {}))).toBe(s.toolsFingerprint);
      expect(toolsFingerprint(echoTools(() => {}, "x"))).not.toBe(s.toolsFingerprint);
    } finally {
      await s.close();
    }
  }, 60_000);

  test("setModel changes the model of the next request on the wire", async () => {
    const s = new ClaudeSession({ configDir, model: MODEL });
    try {
      await s.send("first");
      expect(requests.at(-1)!.model).toBe(MODEL);
      s.setModel("claude-sonnet-5");
      const r = await s.send("second");
      expect(requests.at(-1)!.model).toBe("claude-sonnet-5");
      expect(r.usage.model).toBe("claude-sonnet-5");
      s.setEffort("low");
      await s.send("third"); // applyFlagSettings({effortLevel}) is accepted mid-session
      expect(s.currentEffort).toBe("low");
    } finally {
      await s.close();
    }
  }, 60_000);

  test("aborting a turn ends that turn only; the session stays alive and serves the next", async () => {
    const s = new ClaudeSession({ configDir, model: MODEL });
    try {
      await s.send("warm up");
      const ac = new AbortController();
      const hit = new Promise<void>((r) => (slowHit = r));
      const slow = s.send("SLOW please", { signal: ac.signal });
      let results = 0;
      await expect(s.send("overlapping")).rejects.toThrow("already running");
      await hit;
      const t0 = performance.now();
      ac.abort();
      const err = await slow.then(
        () => null,
        (e: unknown) => e,
      );
      expect((err as Error)?.name).toBe("AbortError");
      expect(performance.now() - t0).toBeLessThan(5_000);
      expect(s.alive).toBe(true);
      expect(s.busy).toBe(false);
      const r = await s.send("after the stop", { onResult: () => results++ });
      expect(r.text).toBe("reply to: after the stop");
      expect(results).toBe(1);
    } finally {
      slowHit = null;
      await s.close();
    }
  }, 60_000);

  test("an API error (an is_error result) rejects that turn with its usage, no onResult; the session goes on", async () => {
    const s = new ClaudeSession({ configDir, model: MODEL });
    try {
      await s.send("warm up");
      const pid = s.pid;
      const results: string[] = [];
      const err = await s.send("FAIL please", { onResult: (i) => results.push(i.text) }).then(
        () => null,
        (e: unknown) => e,
      );
      expect(results).toEqual([]);
      expect(err).toBeInstanceOf(Error);
      expect((err as Error).message).toBe("Claude Code returned an error result: Credit balance is too low");
      // The failed turn cost nothing (the API refused it), though the process had already spent on the warm-up.
      expect(usageOfFailedTurn(err)).toMatchObject({ model: MODEL, costUsd: 0 });
      expect(s.alive).toBe(true);
      expect(s.busy).toBe(false);
      const r = await s.send("after the error", { onResult: (i) => results.push(i.text) });
      expect(r.text).toBe("reply to: after the error");
      expect(results).toEqual(["reply to: after the error"]);
      expect(s.pid).toBe(pid);
    } finally {
      await s.close();
    }
  }, 60_000);

  test("an interrupt that does not answer within interruptTimeoutMs: the turn rejects and the session is killed", async () => {
    // 1 ms is shorter than any interrupt's round trip, so the CLI cannot report the stopped turn in time:
    // the stream it waits on (SLOW) never finishes by itself, and the timeout is what ends the turn.
    const s = new ClaudeSession({ configDir, model: MODEL, interruptTimeoutMs: 1 });
    try {
      await s.send("warm up");
      const pid = s.pid!;
      const ac = new AbortController();
      const hit = new Promise<void>((r) => (slowHit = r));
      const slow = s.send("SLOW please", { signal: ac.signal });
      await hit;
      ac.abort();
      const err = await slow.then(
        () => null,
        (e: unknown) => e,
      );
      expect((err as Error)?.name).toBe("AbortError");
      expect(s.alive).toBe(false);
      expect(s.busy).toBe(false);
      // Killed: the process is gone, and the session takes no more turns.
      await s.exited;
      expect(processGone(pid)).toBe(true);
      await expect(s.send("again")).rejects.toThrow();
    } finally {
      slowHit = null;
      await s.close();
    }
  }, 60_000);

  test("close() ends the CLI: alive is false and the process is gone", async () => {
    const s = new ClaudeSession({ configDir, model: MODEL });
    await s.send("hi");
    const pid = s.pid!;
    expect(processGone(pid)).toBe(false);
    const exit = await s.close();
    expect(exit).toBeDefined();
    expect(s.alive).toBe(false);
    expect(processGone(pid)).toBe(true);
    await expect(s.send("again")).rejects.toThrow();
  }, 60_000);

  test("a resume of a missing session id rejects with LostSessionError", async () => {
    const missing = crypto.randomUUID();
    const s = new ClaudeSession({ configDir, model: MODEL, resumeSessionId: missing });
    try {
      const err = await s.send("hello?").then(
        () => null,
        (e: unknown) => e,
      );
      expect(err).toBeInstanceOf(LostSessionError);
      expect((err as LostSessionError).backendSessionId).toBe(missing);
    } finally {
      await s.close();
    }
  }, 60_000);

  test("ClaudeBackend runs and continues on a session, with one process", async () => {
    const s = new ClaudeSession({ configDir, model: MODEL, systemPrompt: "S" });
    try {
      const backend = new ClaudeBackend({ configDir, defaultModel: MODEL, session: s });
      let resultSeen = "";
      const r1 = await backend.run({ prompt: "first", systemPrompt: "S", tools: [] }, { onResult: (i) => (resultSeen = i.text) });
      expect(r1.text).toBe("reply to: first");
      expect(resultSeen).toBe("reply to: first");
      const pid = s.pid;
      const r2 = await backend.continueRun({ prompt: "second", tools: [], backendSessionId: r1.backendSessionId }, {});
      expect(r2.text).toBe("reply to: second");
      expect(r2.backendSessionId).toBe(r1.backendSessionId);
      expect(s.pid).toBe(pid);
      expect(s.alive).toBe(true);
      await expect(backend.continueRun({ prompt: "x", tools: [], backendSessionId: "other" }, {})).rejects.toThrow();
      await expect(backend.run({ prompt: "x", tools: [] }, {})).rejects.toThrow();
    } finally {
      await s.close();
    }
  }, 60_000);
});
