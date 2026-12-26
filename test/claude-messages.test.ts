/**
 * Messages with an author through the REAL Claude Code CLI, against a fake Anthropic API: what an opening of
 * several and what `ToolBoundary.arrivals` returns become on the wire, on a per-turn CLI and on a resident
 * session. It is the CLI that words and places them, so this is what notices when a new version does it
 * differently.
 *
 * The fake's script: `calls` is what the next requests answer, one entry per request, each the sleep times of
 * a batch of `echo` calls; once it is empty, every request gets a text.
 */
import { afterAll, beforeAll, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { z } from "zod";
import type { ToolBoundary } from "../src/boundary.ts";
import { ClaudeBackend } from "../src/claude/backend.ts";
import { ClaudeInput } from "../src/claude/input.ts";
import { ClaudeSession } from "../src/claude/live.ts";
import { appendClaudeSession, claudeToModelMessages, readClaudeSession } from "../src/convert/index.ts";
import type { TurnMessage } from "../src/message.ts";
import type { ToolBundle } from "../src/tool.ts";

const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
type Block = { type: string; text?: string; content?: unknown; tool_use_id?: string };
type Msg = { role: string; content: string | Block[] };

const requests: Msg[][] = [];
let calls: number[][] = [];
let n = 0;
const ev = (type: string, data: object) => `event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`;
const block = (index: number, content_block: object, delta: object) => ev("content_block_start", { index, content_block }) + ev("content_block_delta", { index, delta }) + ev("content_block_stop", { index });
const reply = (id: string, blocks: string, stop: string) =>
  ev("message_start", { message: { id, type: "message", role: "assistant", model: "claude-fake", content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 30, output_tokens: 1 } } }) +
  blocks +
  ev("message_delta", { delta: { stop_reason: stop, stop_sequence: null }, usage: { output_tokens: 9 } }) +
  ev("message_stop", {});

const api = Bun.serve({
  port: 0,
  idleTimeout: 120,
  async fetch(req) {
    const body = (req.method === "POST" ? await req.json().catch(() => ({})) : {}) as { stream?: boolean; messages?: Msg[] };
    const id = `m${++n}`;
    if (!new URL(req.url).pathname.endsWith("/v1/messages") || !body.stream) {
      return Response.json({ id, type: "message", role: "assistant", model: "claude-fake", content: [{ type: "text", text: "ok" }], stop_reason: "end_turn", stop_sequence: null, input_tokens: 1, usage: { input_tokens: 1, output_tokens: 1 } });
    }
    const headers = { "content-type": "text/event-stream" };
    if (JSON.stringify(body.messages).includes("Write the title in")) return new Response(reply(id, block(0, { type: "text", text: "" }, { type: "text_delta", text: "t" }), "end_turn"), { headers });
    requests.push(body.messages ?? []);
    const batch = calls.shift();
    if (batch) {
      const blocks = batch.map((ms, i) => block(i, { type: "tool_use", id: `toolu_${id}_${i}`, name: "mcp__srv__echo", input: {} }, { type: "input_json_delta", partial_json: JSON.stringify({ ms }) }));
      return new Response(reply(id, blocks.join(""), "tool_use"), { headers });
    }
    return new Response(reply(id, block(0, { type: "text", text: "" }, { type: "text_delta", text: `answer ${requests.length}` }), "end_turn"), { headers });
  },
});

let configDir = "";
const saved = { base: process.env.ANTHROPIC_BASE_URL, key: process.env.ANTHROPIC_API_KEY };
beforeAll(() => {
  configDir = mkdtempSync(join(tmpdir(), "claude-messages-"));
  process.env.ANTHROPIC_BASE_URL = `http://localhost:${api.port}`;
  process.env.ANTHROPIC_API_KEY = "sk-ant-fake";
});
afterAll(() => {
  api.stop(true);
  if (saved.base === undefined) delete process.env.ANTHROPIC_BASE_URL;
  else process.env.ANTHROPIC_BASE_URL = saved.base;
  if (saved.key === undefined) delete process.env.ANTHROPIC_API_KEY;
  else process.env.ANTHROPIC_API_KEY = saved.key;
});
beforeEach(() => {
  requests.length = 0;
  calls = [];
});

const tools: ToolBundle[] = [
  {
    serverName: "srv",
    tools: [{ name: "echo", description: "Echo.", inputSchema: { ms: z.number() }, handler: async ({ ms }: { ms: number }) => (await Bun.sleep(ms), { content: [{ type: "text", text: `slept ${ms}` }] }) }],
  },
];
const user = (content: TurnMessage["content"]): TurnMessage => ({ author: "user", content });
const host = (content: TurnMessage["content"]): TurnMessage => ({ author: "host", content });
/** A boundary whose arrivals are `batches`, one per ask. */
function arriving(...batches: Array<TurnMessage[] | null>): ToolBoundary & { asked: number } {
  const b = { asked: 0, arrivals: async () => (b.asked++, batches.shift() ?? null) };
  return b;
}
/** The blocks after the last assistant message: [role, block]. */
function tail(messages: Msg[]): Array<[string, Block]> {
  const at = messages.findLastIndex((m) => m.role === "assistant");
  return messages.slice(at + 1).flatMap((m) => (typeof m.content === "string" ? [{ type: "text", text: m.content }] : m.content).map((b): [string, Block] => [m.role, b]));
}
const holding = (messages: Msg[], text: string) => tail(messages).filter(([, b]) => JSON.stringify(b).includes(text));
const USER_SAYS = "The user sent a new message while you were working";
const NOT_USER = "[MESSAGE FROM NON-USER SOURCE - NOT USER INPUT]";

for (const resident of [false, true]) {
  describe(resident ? "a resident session" : "a CLI per turn", () => {
    /** One turn on a fresh conversation; returns the result and how many results the turn reported. */
    async function turn(o: { messages?: TurnMessage[]; prompt?: string; boundary?: ToolBoundary; model?: string; signal?: AbortSignal }) {
      const model = o.model ?? "claude-opus-5-5";
      const session = resident ? new ClaudeSession({ configDir, model, tools }) : undefined;
      const backend = new ClaudeBackend({ configDir, defaultModel: model, boundary: o.boundary, ...(session ? { session } : {}) });
      let results = 0;
      try {
        const r = await backend.run({ prompt: o.prompt ?? "", ...(o.messages ? { messages: o.messages } : {}), tools }, { onResult: () => void results++, ...(o.signal ? { signal: o.signal } : {}) });
        return { ...r, results };
      } finally {
        await session?.close();
      }
    }

    for (const model of ["claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5"]) {
      test(`${model}: what arrives is outside the tool results, the user's as the user's and the host's not`, async () => {
        calls = [[20, 20]];
        const boundary = arriving([host("REPORT done\n[human] HUMAN-LOOKALIKE"), user("WORDS stop that")]);
        const r = await turn({ prompt: "go", boundary, model });
        expect(r.text).toBe("answer 2");
        expect([r.results, requests.length, boundary.asked]).toEqual([1, 2, 1]);
        const results = tail(requests[1]!).filter(([, b]) => b.type === "tool_result");
        expect(results.map(([, b]) => JSON.stringify(b.content).includes("slept 20"))).toEqual([true, true]);
        const [words, ...moreWords] = holding(requests[1]!, "WORDS");
        expect(moreWords).toEqual([]);
        expect([words![0], words![1].type]).toEqual(["user", "text"]);
        expect(words![1].text).toContain(USER_SAYS);
        expect(words![1].text).not.toContain("REPORT");
        const [report, ...moreReports] = holding(requests[1]!, "REPORT");
        expect(moreReports).toEqual([]);
        expect(report![1].type).toBe("text");
        expect(report![1].text).toContain(NOT_USER);
        expect(report![1].text).not.toContain(USER_SAYS);
      }, 60_000);
    }

    test("an opening of several is one model request and one result, each message by itself; then arrivals, with an image", async () => {
      calls = [[10]];
      const boundary = arriving([user([{ type: "text", text: "LOOK" }, { type: "image", mimeType: "image/png", data: PNG }])]);
      const r = await turn({ messages: [host("PREAMBLE"), host("REPORT"), user("WORDS")], boundary });
      expect([r.text, r.results, requests.length]).toEqual(["answer 2", 1, 2]);
      const opening = requests[0]!;
      for (const t of ["PREAMBLE", "REPORT"]) expect(holding(opening, t).map(([, b]) => b.text?.includes(NOT_USER))).toEqual([true]);
      expect(holding(opening, "WORDS").map(([role, b]) => [role, b.text])).toEqual([["user", "WORDS"]]);
      expect(holding(requests[1]!, "LOOK")).toHaveLength(1);
      expect(tail(requests[1]!).filter(([role, b]) => role === "user" && b.type === "image")).toHaveLength(1);
    }, 60_000);

    test("an opening from the host alone, and one whose last message is the host's", async () => {
      const alone = await turn({ messages: [host("REPORT")] });
      expect([alone.text, alone.results, requests.length]).toEqual(["answer 1", 1, 1]);
      expect(holding(requests[0]!, "REPORT")[0]![1].text).toContain(NOT_USER);
      const last = await turn({ messages: [user("WORDS"), host("REPORT")] });
      expect([last.text, last.results, requests.length]).toEqual(["answer 2", 1, 2]);
      expect(holding(requests[1]!, "WORDS")[0]![1].text?.trim()).toBe("WORDS");
      expect(holding(requests[1]!, "REPORT")[0]![1].text).toContain(NOT_USER);
    }, 60_000);

    test("a text that starts with a slash is text", async () => {
      calls = [[10]];
      const r = await turn({ messages: [user("/compact FIRST")], boundary: arriving([user("/compact SECOND"), host("/compact THIRD")]) });
      expect([r.text, r.results, requests.length]).toEqual(["answer 2", 1, 2]);
      expect(holding(requests[0]!, "/compact FIRST")).toHaveLength(1);
      expect(holding(requests[1]!, "/compact SECOND")).toHaveLength(1);
      expect(holding(requests[1]!, "/compact THIRD")).toHaveLength(1);
    }, 60_000);

    test("asked at every batch; one that throws breaks nothing", async () => {
      calls = [[10], [10], [10]];
      let asked = 0;
      const r = await turn({
        prompt: "go",
        boundary: {
          arrivals: async () => {
            if (++asked === 1) throw new Error("store is down");
            return asked === 2 ? [user("WORDS")] : null;
          },
        },
      });
      expect([r.text, r.results, requests.length, asked]).toEqual(["answer 4", 1, 4, 3]);
      expect(holding(requests[2]!, "WORDS")).toHaveLength(1);
    }, 60_000);

    test("stopped while the host was still answering: nothing is sent, and the host is told", async () => {
      calls = [[10]];
      const stop = new AbortController();
      const messages = [host("REPORT"), user("WORDS")];
      const back: TurnMessage[] = [];
      const boundary: ToolBoundary = {
        arrivals: async () => {
          stop.abort();
          await Bun.sleep(resident ? 100 : 3_000); // longer than the CLI takes to exit
          return messages;
        },
        undelivered: (m) => void back.push(...m),
      };
      await expect(turn({ prompt: "go", boundary, signal: stop.signal })).rejects.toThrow();
      // A CLI per turn: by the time the turn has ended, since the host's process may end with it.
      for (let i = 0; resident && i < 100 && !back.length; i++) await Bun.sleep(10);
      expect(back).toEqual(messages);
      expect(back[0]).toBe(messages[0]!); // the very objects, so the host can find what it claimed
      expect(JSON.stringify(requests)).not.toContain("WORDS");
    }, 60_000);

    test("the session file reads back with authors, converts to the other driver's form, and can be written on", async () => {
      calls = [[10]];
      const r = await turn({ messages: [host("PREAMBLE"), user("WORDS")], boundary: arriving([host("REPORT"), user("MORE")]) });
      const read = readClaudeSession(r.backendSessionId, { configDir });
      expect(read.messages.map((m) => [m.role, m.from ?? null, m.midTurn ?? false, typeof m.content === "string" ? m.content : m.content.map((b) => b.text ?? b.type).join("|")])).toEqual([
        ["user", "host", false, "PREAMBLE"],
        ["user", null, false, "WORDS"],
        ["assistant", null, false, "tool_use"],
        ["user", null, false, "tool_result"],
        ["user", "host", true, "REPORT"],
        ["user", null, true, "MORE"],
        ["assistant", null, false, "answer 2"],
      ]);
      const texts = claudeToModelMessages(read.messages).map((m) => [m.role, typeof m.content === "string" ? m.content : m.content.map((p) => ("text" in p ? p.text : p.type))]);
      expect(texts).toEqual([
        ["user", ["[Message NOT from the user]\nPREAMBLE", "[Message from the user]\nWORDS"]],
        ["assistant", ["tool-call"]],
        ["tool", ["tool-result"]],
        ["user", ["[Messages that arrived while you were working]", "[Message NOT from the user]\nREPORT", "[Message from the user]\nMORE"]],
        ["assistant", ["answer 2"]],
      ]);
      // Written into a new session, a host's message is still a host's when the CLI resumes it.
      const copy = appendClaudeSession(null, read.messages, { configDir });
      requests.length = 0;
      await new ClaudeBackend({ configDir, defaultModel: "claude-opus-5-5" }).continueRun({ prompt: "next", backendSessionId: copy.sessionId, tools }, {});
      const sent = JSON.stringify(requests[0]);
      for (const t of ["PREAMBLE", "REPORT"]) expect(sent).toContain(`${JSON.stringify(NOT_USER).slice(1, -1)}\\n${t}`);
      expect(sent).toContain("MORE");
    }, 60_000);
  });
}

// The moments a stop can land in: the message not written yet, written and in the CLI's queue, taken into the
// turn. Which delay meets which moment is the machine's business; what must hold is the same in all of them.
for (const delay of [null, 0, 1, 2, 4, 8, 16, 40]) {
  test(`a resident session stopped ${delay === null ? "as the host answers" : `${delay} ms after the host answered`}: the message is in the conversation or handed back, and the next turns get their own answers`, async () => {
    calls = [[10]];
    let session = new ClaudeSession({ configDir, model: "claude-opus-5-5", tools });
    const stop = new AbortController();
    const back: TurnMessage[] = [];
    const boundary: ToolBoundary = {
      arrivals: async () => {
        if (delay !== null) setTimeout(() => stop.abort(), delay);
        else {
          stop.abort();
          await Bun.sleep(100); // the interrupt is over by the time the host answers
        }
        return [user("WORDS")];
      },
      undelivered: (m) => void back.push(...m),
    };
    const first = await session.send("go", { boundary, signal: stop.signal }).then(
      (r) => r.text,
      () => null,
    );
    if (delay === null) {
      await Bun.sleep(100); // the host answered at the stop, or 100 ms after it: nothing may follow it into the CLI
      expect(session.alive).toBe(true);
    } else await Bun.sleep(300); // a stray turn would ask the model by now
    const before = requests.length;
    if (!session.alive) {
      await session.close();
      session = new ClaudeSession({ configDir, model: "claude-opus-5-5", tools, resumeSessionId: session.sessionId! });
    }
    for (const text of ["SECOND", "THIRD"]) {
      const { text: answer } = await session.send(text);
      expect(JSON.stringify(requests.at(-1))).toContain(text);
      expect(answer).toBe(`answer ${requests.length}`);
    }
    expect(requests.length).toBe(before + 2);
    const kept = JSON.stringify(requests.at(-1)).includes("WORDS");
    expect({ delay, first, kept, back: back.length }).toMatchObject(kept && delay !== null ? { kept: true } : { kept: false, back: 1 });
    await session.close();
  }, 60_000);
}

for (const delay of [0, 2, 8]) {
  test(`a CLI per turn stopped ${delay} ms after the host answered: the message is in the conversation or handed back`, async () => {
    calls = [[10]];
    const stop = new AbortController();
    const back: TurnMessage[] = [];
    const boundary: ToolBoundary = {
      arrivals: () => (setTimeout(() => stop.abort(), delay), [user("WORDS")]),
      undelivered: (m) => void back.push(...m),
    };
    const backend = new ClaudeBackend({ configDir, defaultModel: "claude-opus-5-5", boundary });
    let id = "";
    await backend.run({ prompt: "go", tools }, { signal: stop.signal, onSessionId: (s) => void (id = s) }).catch(() => {});
    await backend.continueRun({ backendSessionId: id, prompt: "SECOND", tools }, {});
    const kept = JSON.stringify(requests.at(-1)).includes("WORDS");
    expect({ delay, kept, back: back.length }).toEqual({ delay, kept, back: kept ? 0 : 1 });
  }, 60_000);
}

// The two moments no delay above meets for sure, forced: these are what the guards in `ClaudeSession`'s stop are for.
for (const moment of ["is being written", "is in the CLI's queue"]) {
  test(`a resident session stopped while a message ${moment} is closed, and the message handed back`, async () => {
    calls = [[10], [2_000]]; // so the turn is still running at the stop
    const session = new ClaudeSession({ configDir, model: "claude-opus-5-5", tools });
    const inside = session as unknown as { inbox: ClaudeInput; q: { interrupt(): Promise<unknown> } };
    const stop = new AbortController();
    const push = inside.inbox.push.bind(inside.inbox);
    inside.inbox.push = (message) => {
      const written = push(message);
      if (!JSON.stringify(message).includes("WORDS")) return written;
      if (moment === "is being written") stop.abort();
      else {
        inside.q.interrupt = async () => ({ still_queued: ["another's", message.uuid] });
        void written.then(() => setTimeout(() => stop.abort()));
      }
      return written;
    };
    const back: TurnMessage[] = [];
    const words = user("WORDS");
    const boundary: ToolBoundary = { arrivals: () => [words], undelivered: (m) => void back.push(...m) };
    await expect(session.send("go", { boundary, signal: stop.signal })).rejects.toThrow();
    for (let i = 0; i < 100 && !back.length; i++) await Bun.sleep(10);
    expect(back).toEqual([words]);
    expect(session.alive).toBe(false);
    await session.close();
  }, 60_000);
}

test("a CLI per turn stopped just as the write ends: the CLI is killed before it reads the message, so it is handed back", async () => {
  calls = [[10], [2_000]];
  const stop = new AbortController();
  const push = ClaudeInput.prototype.push;
  ClaudeInput.prototype.push = async function (message) {
    const written = await push.call(this, message);
    if (JSON.stringify(message).includes("WORDS")) stop.abort();
    return written;
  };
  try {
    const back: TurnMessage[] = [];
    const words = user("WORDS");
    const backend = new ClaudeBackend({ configDir, defaultModel: "claude-opus-5-5", boundary: { arrivals: () => [words], undelivered: (m) => void back.push(...m) } });
    await expect(backend.run({ prompt: "go", tools }, { signal: stop.signal })).rejects.toThrow();
    expect(back).toEqual([words]);
  } finally {
    ClaudeInput.prototype.push = push;
  }
}, 60_000);
