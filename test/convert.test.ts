import { describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ModelMessage } from "ai";
import {
  appendClaudeSession,
  appendToClaudeSession,
  claudeProjectDir,
  claudeSessionMessages,
  claudeToModelMessages,
  CONVERTED_MODEL,
  findClaudeSession,
  forkClaudeSession,
  modelMessagesToClaude,
  readClaudeSession,
  type ClaudeMessage,
} from "../src/convert/index.ts";
import { defaultCompactor, isSummary, KEPT_MESSAGES_PREFIX, SUMMARY_PREFIX, TOOL_IMAGES_PREFIX, turnStarts } from "../src/openai-compat/compaction.ts";
import { ARRIVALS_PREFIX, arrivalsMessage, openingMessage } from "../src/openai-compat/messages.ts";
import { withoutImages } from "../src/openai-compat/backend.ts";

const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
const img = (data = PNG) => ({ type: "image", source: { type: "base64", media_type: "image/png", data } });

describe("claudeToModelMessages", () => {
  test("text, a prompt image, a tool call with its result and images; thinking and Claude Code's own lines dropped", () => {
    const claude: ClaudeMessage[] = [
      { role: "user", content: [{ type: "text", text: "look" }, img(), { type: "text", text: "[Image: source: /tmp/x/1.png]" }] },
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "hmm", signature: "SIG" },
          { type: "text", text: "Calling." },
          { type: "tool_use", id: "toolu_1", name: "mcp__shuvi__echo", input: { text: "hi" } },
        ],
      },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "toolu_1", content: [{ type: "text", text: "echo: hi" }, img("B"), { type: "text", text: "[Image: source: /tmp/r.png]" }] }] },
      { role: "assistant", content: [{ type: "thinking", thinking: "only thinking", signature: "S2" }] },
      { role: "user", content: "<command-name>/compact</command-name>" },
      { role: "assistant", content: [{ type: "text", text: "Done." }] },
    ];
    expect(claudeToModelMessages(claude)).toEqual([
      { role: "user", content: [{ type: "text", text: "look" }, { type: "file", data: PNG, mediaType: "image/png" }] },
      { role: "assistant", content: [{ type: "text", text: "Calling." }, { type: "tool-call", toolCallId: "toolu_1", toolName: "shuvi__echo", input: { text: "hi" } }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "toolu_1", toolName: "shuvi__echo", output: { type: "text", value: "echo: hi\n[image 1 (image/png): sent in the next message]" } }] },
      { role: "user", content: [{ type: "text", text: `${TOOL_IMAGES_PREFIX} (1):` }, { type: "file", data: "B", mediaType: "image/png" }] },
      { role: "assistant", content: [{ type: "text", text: "Done." }] },
    ]);
  });

  test("a text document carries as its text, a PDF does not; Claude Code's stop lines do not; an orphan result is dropped", () => {
    const pdf = { type: "document", source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" } };
    const note = { type: "document", source: { type: "text", media_type: "text/plain", data: "line 1\n\nline 3" } };
    const out = claudeToModelMessages([
      { role: "user", content: [{ type: "text", text: "read" }, pdf, note] },
      { role: "assistant", content: [{ type: "tool_use", id: "r", name: "mcp__shuvi__read", input: {} }] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "r", content: [pdf, note] }, { type: "tool_result", tool_use_id: "nowhere", content: "x" }] },
      { role: "user", content: [{ type: "text", text: "[Request interrupted by user]" }] },
      { role: "user", content: "[Request interrupted by user for tool use]" },
    ]);
    expect(out).toEqual([
      { role: "user", content: [{ type: "text", text: "read" }, { type: "text", text: "line 1\n\nline 3" }] },
      { role: "assistant", content: [{ type: "tool-call", toolCallId: "r", toolName: "shuvi__read", input: {} }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "r", toolName: "shuvi__read", output: { type: "text", value: "line 1\n\nline 3" } }] },
    ]);
  });

  test("a host's message among the user's puts each under its author; without one, user messages stay as they were", () => {
    const hosted: ClaudeMessage[] = [{ role: "user", content: "a report", from: "host" }, { role: "user", content: [{ type: "text", text: "look" }, img()] }];
    expect(claudeToModelMessages(hosted)).toEqual([
      { role: "user", content: [{ type: "text", text: "[Message NOT from the user]\na report" }, { type: "text", text: "[Message from the user]\nlook" }, { type: "file", data: PNG, mediaType: "image/png" }] },
    ]);
    expect(claudeToModelMessages([{ role: "user", content: "one" }, { role: "user", content: "two" }])).toEqual([{ role: "user", content: "one" }, { role: "user", content: "two" }]);
  });

  test("mid-turn messages follow the results they arrived with, tool images between, and stay outside the result on the way back", () => {
    const out = claudeToModelMessages([
      { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "mcp__s__shot", input: {} }] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: [img()] }] },
      { role: "user", content: "stop that", midTurn: true },
    ]);
    expect(out.map((m) => m.role)).toEqual(["assistant", "tool", "user", "user"]);
    expect(out[3]).toEqual({ role: "user", content: [{ type: "text", text: "[Messages that arrived while you were working]" }, { type: "text", text: "[Message from the user]\nstop that" }] });
    const back = modelMessagesToClaude(out).at(-1)!.content as Array<{ type: string; content?: unknown; text?: string }>;
    expect(back.map((b) => b.type)).toEqual(["tool_result", "text", "text"]);
    expect(JSON.stringify(back[0])).not.toContain("stop that");
    expect(back[2]!.text).toContain("stop that");
  });

  test("an error result stays an error", () => {
    const out = claudeToModelMessages([
      { role: "assistant", content: [{ type: "tool_use", id: "t", name: "mcp__web__web_fetch", input: {} }] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "t", content: "boom", is_error: true }] },
    ]);
    expect(out[1]).toEqual({ role: "tool", content: [{ type: "tool-result", toolCallId: "t", toolName: "web__web_fetch", output: { type: "error-text", value: "boom" } }] });
  });
});

describe("modelMessagesToClaude", () => {
  test("a tool's images go back into its result; reasoning dropped; foreign ids mapped onto Anthropic's alphabet", () => {
    const neutral: ModelMessage[] = [
      { role: "user", content: "hi" },
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "thinking elsewhere" },
          { type: "text", text: "Let me look." },
          { type: "tool-call", toolCallId: "functions.shuvi__echo:0", toolName: "shuvi__echo", input: { text: "x" } },
        ],
      },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "functions.shuvi__echo:0", toolName: "shuvi__echo", output: { type: "text", value: "echo: x\n[image 1 (image/png): sent in the next message]" } }] },
      { role: "user", content: [{ type: "text", text: `${TOOL_IMAGES_PREFIX} (1):` }, { type: "file", data: PNG, mediaType: "image/png" }] },
      { role: "assistant", content: [{ type: "text", text: "Seen." }] },
    ];
    expect(modelMessagesToClaude(neutral)).toEqual([
      { role: "user", content: [{ type: "text", text: "hi" }] },
      { role: "assistant", content: [{ type: "text", text: "Let me look." }, { type: "tool_use", id: "functions_shuvi__echo_0", name: "mcp__shuvi__echo", input: { text: "x" } }] },
      { role: "user", content: [{ type: "tool_result", tool_use_id: "functions_shuvi__echo_0", content: [{ type: "text", text: "echo: x" }, img()] }] },
      { role: "assistant", content: [{ type: "text", text: "Seen." }] },
    ]);
  });

  test("a call nothing answered gets an error result; consecutive user messages merge", () => {
    const out = modelMessagesToClaude([
      { role: "assistant", content: [{ type: "tool-call", toolCallId: "c1", toolName: "shuvi__say", input: {} }] },
      { role: "user", content: "next" },
      { role: "user", content: "and more" },
    ]);
    expect(out).toEqual([
      { role: "assistant", content: [{ type: "tool_use", id: "c1", name: "mcp__shuvi__say", input: {} }] },
      {
        role: "user",
        content: [
          { type: "tool_result", tool_use_id: "c1", content: [{ type: "text", text: "No result: the turn ended before this call returned." }], is_error: true },
          { type: "text", text: "next" },
          { type: "text", text: "and more" },
        ],
      },
    ]);
  });

  test("a tool's text is carried as written, blank lines and trailing newline included, around its images", () => {
    const value = "line 1\n\nline 3\n[image 1 (image/png): sent in the next message]\n\ntail\n";
    const out = modelMessagesToClaude([
      { role: "assistant", content: [{ type: "tool-call", toolCallId: "t", toolName: "shuvi__x", input: {} }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "t", toolName: "shuvi__x", output: { type: "text", value } }] },
      { role: "user", content: [{ type: "text", text: `${TOOL_IMAGES_PREFIX} (1):` }, { type: "file", data: PNG, mediaType: "image/png" }] },
      { role: "user", content: [{ type: "text", text: "  " }, { type: "text", text: "two\n\nparagraphs" }] },
    ]);
    expect(out[1]!.content).toEqual([
      { type: "tool_result", tool_use_id: "t", content: [{ type: "text", text: "line 1\n\nline 3" }, img(), { type: "text", text: "\ntail\n" }] },
      { type: "text", text: "two\n\nparagraphs" },
    ]);
    expect(claudeToModelMessages(out)[1]).toEqual({ role: "tool", content: [{ type: "tool-result", toolCallId: "t", toolName: "shuvi__x", output: { type: "text", value } }] });
  });

  test("a tool message that answers only some calls: the others get an error result beside it", () => {
    const out = modelMessagesToClaude([
      { role: "assistant", content: [{ type: "tool-call", toolCallId: "a", toolName: "shuvi__x", input: {} }, { type: "tool-call", toolCallId: "b", toolName: "shuvi__y", input: {} }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "a", toolName: "shuvi__x", output: { type: "text", value: "ok" } }] },
      { role: "user", content: "next" },
    ]);
    expect(out[1]).toEqual({
      role: "user",
      content: [
        { type: "tool_result", tool_use_id: "a", content: [{ type: "text", text: "ok" }] },
        { type: "tool_result", tool_use_id: "b", content: [{ type: "text", text: "No result: the turn ended before this call returned." }], is_error: true },
        { type: "text", text: "next" },
      ],
    });
  });

  test("every output type: content parts as blocks, a denied call as an error with its reason, an empty result with no content", () => {
    const call = (id: string) => ({ type: "tool-call" as const, toolCallId: id, toolName: "shuvi__x", input: {} });
    const out = modelMessagesToClaude([
      { role: "assistant", content: [call("c"), call("d"), call("e"), call("j")] },
      {
        role: "tool",
        content: [
          { type: "tool-result", toolCallId: "c", toolName: "shuvi__x", output: { type: "content", value: [{ type: "text", text: "see" }, { type: "image-data", data: PNG, mediaType: "image/png" }, { type: "image-url", url: "https://x/i.png" }] } },
          { type: "tool-result", toolCallId: "d", toolName: "shuvi__x", output: { type: "execution-denied", reason: "not allowed" } },
          { type: "tool-result", toolCallId: "e", toolName: "shuvi__x", output: { type: "text", value: "" } },
          { type: "tool-result", toolCallId: "j", toolName: "shuvi__x", output: { type: "json", value: { n: 1 } } },
        ],
      },
    ]);
    expect(out[1]!.content).toEqual([
      { type: "tool_result", tool_use_id: "c", content: [{ type: "text", text: "see" }, img(), { type: "image", source: { type: "url", url: "https://x/i.png" } }] },
      { type: "tool_result", tool_use_id: "d", content: [{ type: "text", text: "Not run: not allowed" }], is_error: true },
      { type: "tool_result", tool_use_id: "e" },
      { type: "tool_result", tool_use_id: "j", content: [{ type: "text", text: '{"n":1}' }] },
    ]);
  });

  test("files: a URL string is a URL, a data URL its bytes, a PDF a document, a text file a text document; empty text and what Claude cannot hold are left out", () => {
    const out = modelMessagesToClaude([
      {
        role: "user",
        content: [
          { type: "text", text: "" },
          { type: "image", image: "https://x/a.png" },
          { type: "file", data: `data:image/png;base64,${PNG}`, mediaType: "image/png" },
          { type: "file", data: "JVBERi0=", mediaType: "application/pdf" },
          { type: "file", data: Buffer.from("hello").toString("base64"), mediaType: "text/plain" },
          { type: "file", data: "AAAA", mediaType: "application/zip" },
        ],
      },
    ]);
    expect(out).toEqual([
      {
        role: "user",
        content: [
          { type: "image", source: { type: "url", url: "https://x/a.png" } },
          img(),
          { type: "document", source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" } },
          { type: "document", source: { type: "text", media_type: "text/plain", data: "hello" } },
        ],
      },
    ]);
    expect(JSON.stringify(out)).not.toContain("carried");
  });

  test("round trip: what the OpenAI-compatible driver keeps comes back unchanged (reasoning aside)", () => {
    const neutral: ModelMessage[] = [
      { role: "user", content: [{ type: "text", text: "q" }, { type: "file", data: PNG, mediaType: "image/png" }] },
      { role: "assistant", content: [{ type: "text", text: "a" }, { type: "tool-call", toolCallId: "call_1", toolName: "shuvi__echo", input: { text: "y" } }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "call_1", toolName: "shuvi__echo", output: { type: "text", value: "echo: y\n[image 1 (image/png): sent in the next message]" } }] },
      { role: "user", content: [{ type: "text", text: `${TOOL_IMAGES_PREFIX} (1):` }, { type: "file", data: "B", mediaType: "image/png" }] },
      { role: "assistant", content: [{ type: "text", text: "done" }] },
    ];
    expect(claudeToModelMessages(modelMessagesToClaude(neutral))).toEqual(neutral);
  });
});

describe("Claude session files", () => {
  const cfg = () => mkdtempSync(join(tmpdir(), "convert-"));

  test("a fork is the session as it is, under a new id beside it; the two then go their own ways", () => {
    const configDir = cfg();
    const dir = claudeProjectDir("/w", configDir);
    mkdirSync(dir, { recursive: true });
    const e = (o: object) => JSON.stringify({ sessionId: "s1", isSidechain: false, timestamp: "2026-11-13T00:00:00.000Z", ...o });
    const original = [
      JSON.stringify({ type: "queue-operation", sessionId: "s1" }),
      e({ type: "user", uuid: "u1", parentUuid: null, message: { role: "user", content: [{ type: "text", text: "hello" }] } }),
      e({ type: "assistant", uuid: "b1", parentUuid: "u1", message: { id: "msg_1", role: "assistant", content: [{ type: "thinking", thinking: "t", signature: "SIG" }] } }),
      e({ type: "assistant", uuid: "b2", parentUuid: "b1", message: { id: "msg_1", role: "assistant", content: [{ type: "text", text: "hi" }] } }),
      "{ truncated",
    ].join("\n") + "\n";
    writeFileSync(join(dir, "s1.jsonl"), original);

    const fork = forkClaudeSession("s1", { configDir });
    expect(fork.sessionId).not.toBe("s1");
    expect(fork.end).toBe("b2");
    expect(findClaudeSession(fork.sessionId, configDir)).toBe(join(dir, `${fork.sessionId}.jsonl`));
    // The same entries, only the session id changed; a line that does not parse is kept as it is.
    expect(readFileSync(join(dir, `${fork.sessionId}.jsonl`), "utf8")).toBe(original.replaceAll('"sessionId":"s1"', `"sessionId":"${fork.sessionId}"`));
    expect(readClaudeSession(fork.sessionId, { configDir }).messages).toEqual(readClaudeSession("s1", { configDir }).messages);

    // Appending to the fork leaves the original untouched.
    appendClaudeSession(fork.sessionId, [{ role: "user", content: "only in the fork" }], { configDir });
    expect(readFileSync(join(dir, "s1.jsonl"), "utf8")).toBe(original);
    expect(readClaudeSession(fork.sessionId, { configDir }).messages).toHaveLength(3);

    expect(() => forkClaudeSession("missing", { configDir })).toThrow("no Claude session missing");
  });

  test("a new session, then more appended: read back in order, positions resume after each part", () => {
    const configDir = cfg();
    const first = appendToClaudeSession(null, [{ role: "user", content: "one" }, { role: "assistant", content: [{ type: "text", text: "1" }] }], { configDir, cwd: "/srv/shuvi" });
    expect(findClaudeSession(first.sessionId, configDir)).toBe(join(claudeProjectDir("/srv/shuvi", configDir), `${first.sessionId}.jsonl`));
    const second = appendToClaudeSession(first.sessionId, [{ role: "user", content: "two" }, { role: "assistant", content: [{ type: "text", text: "2" }] }], { configDir });
    expect(second.sessionId).toBe(first.sessionId);
    expect(claudeSessionMessages(first.sessionId, { configDir }).messages).toEqual([
      { role: "user", content: [{ type: "text", text: "one" }] },
      { role: "assistant", content: [{ type: "text", text: "1" }] },
      { role: "user", content: [{ type: "text", text: "two" }] },
      { role: "assistant", content: [{ type: "text", text: "2" }] },
    ]);
    const after = claudeSessionMessages(first.sessionId, { configDir, after: first.end });
    expect(after.afterFound).toBe(true);
    expect(after.end).toBe(second.end);
    expect(after.messages.map((m) => m.role)).toEqual(["user", "assistant"]);
    // Every entry is chained, timestamped, and the assistant ones are not labelled as a Claude model.
    const lines = readFileSync(findClaudeSession(first.sessionId, configDir)!, "utf8").trim().split("\n").map((l) => JSON.parse(l));
    lines.forEach((e, i) => {
      expect(e.parentUuid).toBe(i ? lines[i - 1].uuid : null);
      expect(typeof e.timestamp).toBe("string");
    });
    expect(lines.filter((e) => e.type === "assistant").every((e) => e.message.model === CONVERTED_MODEL)).toBe(true);
  });

  test("reads as the CLI writes: blocks merged by message, meta entries and side entries skipped, the chain from the latest message", () => {
    const configDir = cfg();
    const dir = claudeProjectDir("/w", configDir);
    mkdirSync(dir, { recursive: true });
    const e = (o: object) => JSON.stringify({ isSidechain: false, timestamp: "2026-11-13T00:00:00.000Z", ...o });
    writeFileSync(
      join(dir, "s1.jsonl"),
      [
        JSON.stringify({ type: "queue-operation" }),
        e({ type: "user", uuid: "u1", parentUuid: null, message: { role: "user", content: [{ type: "text", text: "hello" }] } }),
        e({ type: "attachment", uuid: "a1", parentUuid: "u1" }),
        e({ type: "user", uuid: "m1", parentUuid: "a1", isMeta: true, message: { role: "user", content: [{ type: "text", text: "[Image: source: /tmp/1.png]" }] } }),
        e({ type: "assistant", uuid: "b1", parentUuid: "m1", message: { id: "msg_1", role: "assistant", content: [{ type: "thinking", thinking: "t", signature: "s" }] } }),
        e({ type: "assistant", uuid: "b2", parentUuid: "b1", message: { id: "msg_1", role: "assistant", content: [{ type: "text", text: "hi there" }] } }),
        e({ type: "user", uuid: "x1", parentUuid: "b2", isSidechain: true, message: { role: "user", content: "a subagent's" } }),
        "{ truncated",
      ].join("\n") + "\n",
    );
    const read = readClaudeSession("s1", { configDir });
    expect(read.messages).toEqual([
      { role: "user", content: [{ type: "text", text: "hello" }] },
      { role: "assistant", content: [{ type: "thinking", thinking: "t", signature: "s" }, { type: "text", text: "hi there" }] },
    ]);
    expect(read.end).toBe("b2");
    // Appending chains onto the latest conversation entry, not the side entry or the torn line.
    appendClaudeSession("s1", [{ role: "user", content: "more" }], { configDir });
    const last = JSON.parse(readFileSync(join(dir, "s1.jsonl"), "utf8").trim().split("\n").at(-1)!);
    expect(last.parentUuid).toBe("b2");
  });

  test("after a compaction the chain starts at its summary; a position compacted away returns all of it", () => {
    const configDir = cfg();
    const dir = claudeProjectDir("/w", configDir);
    mkdirSync(dir, { recursive: true });
    const e = (o: object) => JSON.stringify({ isSidechain: false, timestamp: "2026-11-13T00:00:00.000Z", ...o });
    writeFileSync(
      join(dir, "s2.jsonl"),
      [
        e({ type: "user", uuid: "u1", parentUuid: null, message: { role: "user", content: "old question" } }),
        e({ type: "assistant", uuid: "a1", parentUuid: "u1", message: { id: "m1", role: "assistant", content: [{ type: "text", text: "old answer" }] } }),
        e({ type: "system", subtype: "compact_boundary", uuid: "cb", parentUuid: null, logicalParentUuid: "a1" }),
        e({ type: "user", uuid: "sum", parentUuid: "cb", isCompactSummary: true, message: { role: "user", content: "This session is being continued… SUMMARY" } }),
        e({ type: "user", uuid: "q2", parentUuid: "sum", message: { role: "user", content: "new question" } }),
      ].join("\n") + "\n",
    );
    const read = claudeSessionMessages("s2", { configDir, after: "a1" });
    expect(read.afterFound).toBe(false);
    expect(read.messages).toEqual([
      { role: "user", content: "This session is being continued… SUMMARY" },
      { role: "user", content: "new question" },
    ]);
  });

  test("a position between a tool call and its result reads from the call", () => {
    const configDir = cfg();
    const dir = claudeProjectDir("/w", configDir);
    mkdirSync(dir, { recursive: true });
    const e = (o: object) => JSON.stringify({ isSidechain: false, timestamp: "2026-11-13T00:00:00.000Z", ...o });
    writeFileSync(
      join(dir, "s3.jsonl"),
      [
        e({ type: "user", uuid: "u1", parentUuid: null, message: { role: "user", content: "go" } }),
        e({ type: "assistant", uuid: "a1", parentUuid: "u1", message: { id: "m1", role: "assistant", content: [{ type: "text", text: "calling" }] } }),
        e({ type: "assistant", uuid: "a2", parentUuid: "a1", message: { id: "m1", role: "assistant", content: [{ type: "tool_use", id: "t", name: "mcp__shuvi__x", input: {} }] } }),
        e({ type: "user", uuid: "r1", parentUuid: "a2", message: { role: "user", content: [{ type: "tool_result", tool_use_id: "t", content: "done" }] } }),
        e({ type: "assistant", uuid: "a3", parentUuid: "r1", message: { id: "m2", role: "assistant", content: [{ type: "text", text: "finished" }] } }),
      ].join("\n") + "\n",
    );
    const read = claudeSessionMessages("s3", { configDir, after: "a2" });
    expect(read.afterFound).toBe(false); // it holds the call, which came before `after`
    expect(read.messages.map((m) => m.role)).toEqual(["assistant", "tool", "assistant"]);
    expect(read.messages[0]).toEqual({ role: "assistant", content: [{ type: "text", text: "calling" }, { type: "tool-call", toolCallId: "t", toolName: "shuvi__x", input: {} }] });
  });

  test("appended timestamps come after every one already in the file", () => {
    const configDir = cfg();
    const dir = claudeProjectDir("/w", configDir);
    mkdirSync(dir, { recursive: true });
    const future = "2099-01-01T00:00:00.000Z";
    writeFileSync(join(dir, "s4.jsonl"), JSON.stringify({ type: "user", uuid: "u1", parentUuid: null, isSidechain: false, timestamp: future, message: { role: "user", content: "hi" } }) + "\n");
    appendClaudeSession("s4", [{ role: "assistant", content: [{ type: "text", text: "yo" }] }], { configDir });
    const last = JSON.parse(readFileSync(join(dir, "s4.jsonl"), "utf8").trim().split("\n").at(-1)!);
    expect(Date.parse(last.timestamp)).toBeGreaterThan(Date.parse(future));
  });

  test("appending to a session that does not exist is an error, not a new session", () => {
    expect(() => appendClaudeSession("missing", [{ role: "user", content: "x" }], { configDir: cfg() })).toThrow(/no Claude session missing/);
  });
});

test("what the driver wrote is still recognised after a conversation went to Claude and back", () => {
  const said = (text: string): ModelMessage => ({ role: "assistant", content: [{ type: "text", text }] });
  const summary: ModelMessage = { role: "user", content: [{ type: "text", text: `${SUMMARY_PREFIX}\n\nS` }, { type: "text", text: KEPT_MESSAGES_PREFIX }, { type: "text", text: "[Message NOT from the user]\nold report" }] };
  const report = openingMessage([{ author: "host", content: "a report" }], false);
  const call: ModelMessage = { role: "assistant", content: [{ type: "tool-call", toolCallId: "1", toolName: "s__t", input: {} }] };
  const result: ModelMessage = { role: "tool", content: [{ type: "tool-result", toolCallId: "1", toolName: "s__t", output: { type: "text", value: "r" } }] };
  const late = arrivalsMessage([{ author: "host", parts: [{ type: "text", text: "later" }] }]);
  const history = [summary, said("a"), report, call, result, late, said("b")];
  const back = claudeToModelMessages(modelMessagesToClaude(history));
  expect(back).toEqual(history);
  expect(isSummary(back[0]!)).toBe(true);
  expect(turnStarts(back)).toEqual([0, 2]); // the late message is still part of the turn it arrived in
});

describe("a user's message merged behind the driver's, to Claude and back", () => {
  const text = (t: string) => ({ type: "text" as const, text: t });
  const summary = `${SUMMARY_PREFIX}\n\nOLD`;
  const HOST = "[Message NOT from the user]\nREPORT";
  const MINE = "[Message from the user]\nREQUEST";
  const said = (t: string): ModelMessage => ({ role: "assistant", content: [text(t)] });
  const user = (content: string | ReturnType<typeof text>[]): ModelMessage => ({ role: "user", content });
  /** What the next compaction keeps word for word of `head`, once it was carried; `later` turns follow it. */
  const kept = async (head: ModelMessage[], later = [user("next"), said("b"), said("c")]) => {
    const back = claudeToModelMessages(modelMessagesToClaude([...head, said("a".repeat(4_000)), ...later]));
    const next = (await defaultCompactor({ messages: back, usedTokens: 0, contextWindow: 1_000, target: 0.5, keepRecentSteps: 1, summarize: async () => "NEW" }))!;
    expect(JSON.stringify(next)).not.toContain("OLD");
    return typeof next[0]!.content === "string" ? [] : (next[0]!.content as Array<{ text: string }>).slice(2).map((p) => p.text);
  };

  test.each([
    ["after a summary", [user(summary), user("REQUEST")], [MINE]],
    ["after a summary with kept messages", [user([text(summary), text(KEPT_MESSAGES_PREFIX), text(HOST)]), user("REQUEST")], [HOST, MINE]],
    ["with what arrived later in its turn", [user(summary), user([text("REQUEST"), text(ARRIVALS_PREFIX), text(HOST)])], [MINE, HOST]],
    ["after a host's message", [user([text(HOST)]), user("REQUEST")], [HOST, MINE]],
    ["after two of the user's own behind a host's", [user([text(HOST)]), user("REQUEST"), user("REQUEST")], [HOST, MINE, MINE]],
    ["before a host's message", [user("REQUEST"), user([text(HOST)])], [MINE, HOST]],
    ["a host's own right after a summary", [user(summary), user([text(HOST)])], [HOST]],
    ["with nothing in it", [user(summary), user([text("  ")])], []],
  ] as Array<[string, ModelMessage[], string[]]>)("%s", async (_what, head, want) => {
    expect(await kept(head)).toEqual(want);
  });

  test("a cut inside that turn still replaces the old summary", async () => {
    const step: ModelMessage[] = [
      { role: "assistant", content: [{ type: "tool-call", toolCallId: "1", toolName: "s__t", input: {} }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "1", toolName: "s__t", output: { type: "text", value: "r" } }] },
    ];
    expect(await kept([user(summary), user("REQUEST")], [...step, said("b")])).toEqual([MINE]);
  });

  test("messages of the user's alone get no header", () => {
    expect(modelMessagesToClaude([user("one"), user("two")])[0]!.content).toEqual([text("one"), text("two")]);
  });
});

test("withoutImages: images in history become notes in what is sent", () => {
  const history: ModelMessage[] = [
    { role: "user", content: [{ type: "text", text: "see" }, { type: "file", data: PNG, mediaType: "image/png" }] },
    { role: "assistant", content: [{ type: "text", text: "ok" }] },
  ];
  expect(withoutImages(history)).toEqual([
    { role: "user", content: [{ type: "text", text: "see" }, { type: "text", text: "[an image (image/png) was attached; this model does not take images, so it was not sent]" }] },
    history[1]!,
  ]);
  expect(history[0]!.content).toHaveLength(2); // the stored history is not touched
});
