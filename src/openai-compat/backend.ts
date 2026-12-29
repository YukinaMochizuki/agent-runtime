import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { generateText, isStepCount, streamText, tool, type LanguageModel, type ModelMessage, type ToolResultPart, type ToolSet, type UserModelMessage } from "ai";
import { z } from "zod";
import { LostSessionError, type AdapterContinueInput, type AdapterRunInput, type AdapterRunOptions, type AdapterRunResult, type BackendAdapter, type CompactionEvent, type TurnUsage } from "../adapter.ts";
import { runAtBoundary, type ToolBoundary } from "../boundary.ts";
import type { EffortLevel } from "../effort.ts";
import type { TurnMessage } from "../message.ts";
import type { Prompt, ToolBundle, ToolDef, ToolResult } from "../tool.ts";
import { withCacheBreakpoints } from "./cache.ts";
import { arrivalsMessage, contentParts, inParts, openingMessage } from "./messages.ts";
import { clipResult, defaultCompactor, estimateTokens, sizeOf, SUMMARY_INSTRUCTIONS, summaryProblem, summaryRequests, TOOL_IMAGES_PREFIX, toolResultLimit, WINDOW_LIMIT, type CompactionOptions } from "./compaction.ts";

/**
 * A driver for any OpenAI-compatible chat API, with the agent loop written HERE rather than handed to a
 * framework.
 *
 * The AI SDK (`ai` + `@ai-sdk/openai-compatible`) is used for exactly one thing: one model call, streamed
 * (`streamText`, one step, tools declared WITHOUT `execute`). Everything around that call is this file's:
 * running each tool call through the host's tool boundary (the same boundary.ts the Claude driver uses,
 * so a refusal, the transcript rows, and messages that arrived mid-turn behave identically on both), the
 * stop between steps, and the conversation's history. Keeping the loop is the point: what happens at a
 * tool boundary is exactly what a host most needs to control, and it is what a framework's loop hides.
 *
 * HISTORY is the host's (`ConversationStore`): unlike the Claude CLI, which keeps a session file it can
 * resume, an API call is stateless, so every message a turn produces is handed to the store as it is
 * produced. The one invariant that history must keep is that every tool call is answered before the next
 * request, or the conversation cannot go on: a turn answers every call it made before it ends (a stop and
 * a throwing tool included), and a continue answers whatever a process that DIED mid-tool left open. The
 * system prompt is NOT stored: it is sent on every turn from `input.systemPrompt`, which a host re-sends
 * every turn anyway.
 */

/** Where a conversation's messages live. A host implements it on its own store. */
export interface ConversationStore {
  /**
   * Every message of the conversation, oldest first (empty for a new one). `null`: the store has no such
   * conversation (its history was deleted), which `continueRun` reports as `LostSessionError`. A store that
   * cannot tell the two apart returns `[]`, and the turn then starts on an empty history.
   */
  load(conversationId: string): Promise<ModelMessage[] | null>;
  /** Append messages, in order, as they are produced. */
  append(conversationId: string, messages: ModelMessage[]): Promise<void>;
  /**
   * From now on the conversation IS `messages` (a compacted version of it), and later appends follow it.
   * Optional: a store without it never has its history compacted. A host may keep what it replaced (for an
   * audit, or to show a human); `load` must not return it.
   */
  compact?(conversationId: string, messages: ModelMessage[]): Promise<void>;
}

/** What a compaction did, for a host to tell a human. */
export interface CompactionReport {
  /** Estimated context before and after, in tokens. */
  beforeTokens: number;
  afterTokens: number;
  /** True when the older part was summarized by the model; false when it was only cut. */
  summarized: boolean;
  /** Steps that were removed and that no summary covers, when the history did not fit the window otherwise. */
  droppedSteps?: number;
  /** What the summary calls cost (their input + output tokens), refused answers included, when there were any. */
  summaryTokens?: number;
  /** The summary was wanted but none could be had (a failed call, an answer that is no summary, one that failed a few steps ago): the history was only cut. */
  summaryError?: string;
  /** The compactor's result was not a history an endpoint would take; nothing was changed. */
  rejected?: string;
}

/**
 * Why `messages` would be refused by an OpenAI-compatible endpoint, or null when it would not: every tool
 * result answers a call made earlier, with nothing but tool messages between the call and it, and every
 * call is answered.
 */
export function malformedHistory(messages: ModelMessage[]): string | null {
  const calledAt = new Map<string, number>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    if (m.role === "assistant" && typeof m.content !== "string") {
      for (const p of m.content) if (p.type === "tool-call") calledAt.set(p.toolCallId, i);
    } else if (m.role === "tool") {
      for (const p of m.content) {
        if (p.type !== "tool-result") continue;
        const at = calledAt.get(p.toolCallId);
        if (at === undefined) return `a result for ${p.toolCallId}, which no earlier message calls`;
        if (messages.slice(at + 1, i).some((x) => x.role !== "tool")) return `the result for ${p.toolCallId} does not follow its call directly`;
      }
    }
  }
  const open = unansweredCalls(messages);
  return open.length ? `${open.length} call(s) without a result, first ${open[0]!.toolCallId}` : null;
}

/** One OpenAI-compatible endpoint. */
export interface OpenAICompatProvider {
  /** The provider's name: the prefix of its models' ids in a picker, and its key in provider options. */
  name: string;
  baseURL: string;
  apiKey?: string;
  headers?: Record<string, string>;
  /**
   * Mark prompt-cache breakpoints (`cache_control`) on the wire, for an endpoint that caches only up to a
   * marker (Anthropic or Gemini models through OpenRouter, ...). Endpoints that cache a prefix by
   * themselves (OpenAI, DeepSeek) need nothing: the loop keeps the prefix stable. See cache.ts.
   */
  cacheBreakpoints?: boolean;
}

export interface OpenAICompatBackendOptions {
  provider: OpenAICompatProvider;
  store: ConversationStore;
  /** The model when a run names none. A run with neither fails. */
  defaultModel?: string;
  /** What every tool call passes through. */
  boundary?: ToolBoundary;
  /** The name a call is recorded under. Default: the bare tool name. */
  recordAs?: (serverName: string, toolName: string) => string;
  /**
   * A cap on model calls per turn: a loop that never stops calling tools is otherwise unbounded. The
   * Claude CLI has no such cap either, so the default is high; a host that wants a budget sets one.
   */
  maxSteps?: number;
  /** A fresh conversation id (default: a UUID). */
  newId?: () => string;
  /**
   * Whether the model takes images. When it does, an image in a turn's prompt is sent as an image part of
   * that user message, and an image a tool returns (or the boundary appends) is sent in a user message after
   * the tool results; when it does not (or it is not known), each is dropped with a note in its place.
   * That holds for images already in the history too (a conversation carried over from a model that took
   * them): they are kept in the store and replaced by the same note in what is sent (`withoutImages`).
   */
  vision?: boolean;
  /**
   * Keep the conversation inside the model's context window (compaction.ts). Absent or false: never
   * compacted, as before. Needs the store's `compact`.
   */
  compaction?: CompactionOptions | false;
  /**
   * The most a tool's result may take, in tokens (estimated). A longer one is stored and sent as its start and its
   * end, with a line between them that tells the model so. Default: 25,000, or a quarter of
   * `compaction.contextWindow` when that is less.
   */
  maxToolResultTokens?: number;
  /** Told after each compaction, e.g. to note it in a transcript. */
  onCompaction?: (report: CompactionReport) => void;
  /** Test seam: the model for an id (default: the provider's chat model). */
  model?: (modelId: string) => LanguageModel;
}

const DEFAULT_MAX_STEPS = 500;

/**
 * The reasoning efforts an OpenAI-compatible endpoint can be asked for (`reasoning_effort`). The higher
 * two of the runtime's vocabulary have no name there, so they are NOT sent: a level a driver cannot honour
 * is ignored, never rounded to a different one.
 */
export const OPENAI_COMPAT_EFFORTS: readonly EffortLevel[] = ["low", "medium", "high"];

/**
 * The name a tool is published under: `<server>__<tool>`, so a host that strips the server prefix (as it
 * does Claude's `mcp__<server>__<tool>`) gets the bare name back. OpenAI function names allow only
 * `[A-Za-z0-9_-]`, at most 64 characters.
 */
export function wireToolName(serverName: string, toolName: string): string {
  return `${serverName}__${toolName}`.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 64);
}

/** An image a tool returned, to be sent to the model in a user message after the tool results. */
export interface ToolImage {
  data: string; // base64
  mediaType: string;
}

/**
 * A tool's result as the model is sent it. TEXT only: an OpenAI-compatible `tool` message carries text, and
 * a provider that is handed parts there flattens them into a JSON string, so an image would reach the model
 * as base64 text (hundreds of thousands of tokens, never seen as a picture). Each image is named in the
 * text instead and returned separately, for a user message after the tool results when the model takes
 * images (`vision`), or replaced by a note saying it was dropped when it does not.
 */
export function toToolOutput(res: ToolResult, vision = false): { output: ToolResultPart["output"]; images: ToolImage[] } {
  const images: ToolImage[] = [];
  const lines = res.content.map((c) => {
    if (c.type === "text") return c.text;
    if (!vision) return `[an image (${c.mimeType}) was returned; this model does not take images, so it was not sent]`;
    images.push({ data: c.data, mediaType: c.mimeType });
    return `[image ${images.length} (${c.mimeType}): sent in the next message]`;
  });
  const value = lines.join("\n");
  return { output: res.isError ? { type: "error-text", value } : { type: "text", value }, images };
}

/**
 * The user message that opens a turn. A string stays a string (the wire format, and the stored history, of
 * every text-only turn are unchanged). Parts become content parts in order, an image as a `file` part (the
 * same shape the tool-images message uses, which compaction prunes); without `vision`, a note instead.
 */
export function toUserMessage(prompt: Prompt, vision = false): UserModelMessage {
  if (typeof prompt === "string") return { role: "user", content: prompt };
  return { role: "user", content: contentParts(prompt, vision) };
}

/**
 * `messages` as a model that takes no images is sent them: every image (or other non-text file) part of a
 * user message replaced by a note, as a prompt's image is. The same history always becomes the same request,
 * so the prompt cache still matches from one request to the next. What is stored keeps the files.
 */
export function withoutImages(messages: ModelMessage[]): ModelMessage[] {
  return messages.map((m) => {
    const withheld = (p: { type: string; mediaType?: string }) => p.type === "image" || (p.type === "file" && !p.mediaType?.startsWith("text/"));
    if (m.role !== "user" || typeof m.content === "string" || !m.content.some(withheld)) return m;
    return {
      ...m,
      content: m.content.map((p) =>
        p.type === "image" || (p.type === "file" && p.mediaType.startsWith("image"))
          ? { type: "text" as const, text: `[an image (${p.mediaType ?? "image"}) was attached; this model does not take images, so it was not sent]` }
          : p.type === "file" && !p.mediaType.startsWith("text/")
            ? { type: "text" as const, text: `[a file (${p.mediaType}) was attached; this model does not take files, so it was not sent]` }
            : p,
      ),
    };
  });
}

const errorResult = (call: { toolCallId: string; toolName: string }, text: string): ToolResultPart => ({
  type: "tool-result",
  toolCallId: call.toolCallId,
  toolName: call.toolName,
  output: { type: "error-text", value: text },
});

/**
 * Tool calls in `history` that no tool message answers. A conversation must answer every call before the
 * next request (the SDK refuses to send one that does not), and a process that dies between saving a call
 * and saving its result leaves exactly this behind.
 */
export function unansweredCalls(history: ModelMessage[]): Array<{ toolCallId: string; toolName: string }> {
  const answered = new Set<string>();
  for (const m of history) if (m.role === "tool") for (const p of m.content) if (p.type === "tool-result") answered.add(p.toolCallId);
  const out: Array<{ toolCallId: string; toolName: string }> = [];
  for (const m of history) {
    if (m.role !== "assistant" || typeof m.content === "string") continue;
    for (const p of m.content) if (p.type === "tool-call" && !answered.has(p.toolCallId)) out.push({ toolCallId: p.toolCallId, toolName: p.toolName });
  }
  return out;
}

/** Whether an endpoint refused a request because it is longer than the model's context. There is no code for it that they share, only the words. */
export function isTooLong(e: unknown): boolean {
  // Once the SDK has given up retrying, what the endpoint said is inside its own error.
  const { statusCode, message, responseBody } = ((e as { lastError?: unknown } | null)?.lastError ?? e ?? {}) as { statusCode?: number; message?: string; responseBody?: string };
  if (statusCode !== undefined && ![400, 413, 422].includes(statusCode)) return false;
  const maybeRate = statusCode === undefined || statusCode === 413; // some endpoints answer a rate limit with 413
  const said = `${message ?? ""} ${responseBody ?? ""}`;
  if (maybeRate && /\brate.?limit|\bper[ _-]?(min|minute|hour|day)\b|please wait|\bquota\b/i.test(said)) return false; // it counts tokens too, but a shorter history is no answer to it
  return TOO_LONG.some((how) => how.test(said));
}

const TOO_LONG = [
  /context[ _-]?(length|window|size|limit)|maximum context/i,
  /(prompt|input|request)( \w+)? (is |are )?too (long|large)|too many (input |prompt )?tokens/i,
  /(?<!\bmax )\b(token count|tokens?) .{0,40}exceed/i, // not `max_tokens`, which is about the answer
  /(prompt|input|request|messages) exceed\w* .{0,20}(token limit|max(imum)? length)/i,
  /maximum (prompt|input|model|sequence) length|range of input length|reduce the length of the (messages|prompt|input)/i,
];

/** How many messages of `history` lead up to the last answer that ended a turn (one that calls no tool), itself included. */
function lastAnswer(history: ModelMessage[]): number {
  return 1 + history.findLastIndex((m) => m.role === "assistant" && (typeof m.content === "string" || !m.content.some((p) => p.type === "tool-call")));
}

export class OpenAICompatBackend implements BackendAdapter {
  readonly id: string = "openai-compat";
  private readonly chat: (modelId: string) => LanguageModel;

  constructor(private readonly opts: OpenAICompatBackendOptions) {
    if (opts.model) this.chat = opts.model;
    else {
      const p = createOpenAICompatible({
        name: opts.provider.name,
        baseURL: opts.provider.baseURL,
        apiKey: opts.provider.apiKey,
        headers: opts.provider.headers,
        includeUsage: true,
        ...(opts.provider.cacheBreakpoints ? { transformRequestBody: withCacheBreakpoints } : {}),
      });
      this.chat = (id) => p.chatModel(id);
    }
  }

  async run(input: AdapterRunInput, opts: AdapterRunOptions): Promise<AdapterRunResult> {
    const id = (this.opts.newId ?? (() => crypto.randomUUID()))();
    // Known at once, before any model call: a turn killed mid-flight is then resumable from the store.
    opts.onSessionId?.(id);
    return this.turn(id, [], input, opts);
  }

  async continueRun(input: AdapterContinueInput, opts: AdapterRunOptions): Promise<AdapterRunResult> {
    opts.onSessionId?.(input.backendSessionId);
    const history = await this.opts.store.load(input.backendSessionId);
    if (history === null) throw new LostSessionError(input.backendSessionId);
    // A turn that ended normally, or was stopped, answered every call it made. One whose PROCESS died in
    // the middle of a tool did not; answer those now, saying so, or the conversation cannot go on.
    const dangling = unansweredCalls(history);
    if (dangling.length) {
      const repair: ModelMessage = { role: "tool", content: dangling.map((c) => errorResult(c, "No result: the turn ended before this call returned.")) };
      await this.opts.store.append(input.backendSessionId, [repair]);
      history.push(repair);
    }
    return this.turn(input.backendSessionId, history, input, opts);
  }

  private async turn(id: string, history: ModelMessage[], input: AdapterRunInput, opts: AdapterRunOptions): Promise<AdapterRunResult> {
    const modelId = input.model ?? this.opts.defaultModel;
    if (!modelId) throw new Error(`no model named for provider "${this.opts.provider.name}", and it has no default`);
    const model = this.chat(modelId);
    const { tools, defs } = this.toolSet(input.tools);
    const effort = input.effort && OPENAI_COMPAT_EFFORTS.includes(input.effort) ? input.effort : undefined;
    const signal = opts.signal;

    const messages: ModelMessage[] = [...history];
    const keep = async (msgs: ModelMessage[]): Promise<void> => {
      messages.push(...msgs);
      await this.opts.store.append(id, msgs);
    };
    await keep([input.messages?.length ? openingMessage(input.messages, !!this.opts.vision) : toUserMessage(input.prompt, this.opts.vision)]);

    let usage: TurnUsage = { model: modelId, costUsd: 0, inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheCreationTokens: 0 };
    let text = "";
    const maxSteps = this.opts.maxSteps ?? DEFAULT_MAX_STEPS;
    // What the last request measured: its whole prompt plus its output, and how many messages that was.
    // The estimate before the next call starts from it, so a rough count only covers what was added since.
    // At a turn's start that is what the host says the previous turn ended at (`contextTokens`), so the first
    // check of the turn does not rest on the rough estimate alone, which is all a one-step chat turn would ever
    // get. What a failed turn left since (a result too large for the window, say) is not in it, so a history that
    // does not end in an answer may be larger: by what follows the last one, and no more than the estimate of all
    // of it says, since the turn may also have ended well with an empty answer, or have compacted before it failed.
    const carried = (input as Partial<AdapterContinueInput>).contextTokens;
    // The fixed part of every request, which the history estimate does not see.
    const overhead = estimateTokens([{ role: "user", content: (input.systemPrompt ?? "") + JSON.stringify([...defs.values()].map(({ def }) => [def.description, z.toJSONSchema(z.object(def.inputSchema), { io: "input", unrepresentable: "any" })])) }]);
    const since = estimateTokens(history.slice(lastAnswer(history)));
    let measured: { tokens: number; messages: number } | null =
      carried && carried > 0 ? { tokens: Math.min(carried + since, Math.max(carried, overhead + estimateTokens(history))), messages: history.length } : null;
    const resultLimit = this.opts.maxToolResultTokens ?? toolResultLimit(this.opts.compaction ? this.opts.compaction.contextWindow : undefined);
    // The step of this turn's last compaction ATTEMPT, and of the last one that asked for a summary in vain.
    const last = { attempt: -Infinity, failed: -Infinity };
    let refused: unknown = null; // how the endpoint refused this step's request as too long, while it is being sent again
    for (let step = 0; ; step++) {
      signal?.throwIfAborted();
      if (step >= maxSteps) throw new Error(`stopped after ${maxSteps} model calls in one turn without a final answer`);
      let used = measured ? measured.tokens + estimateTokens(messages.slice(measured.messages)) : overhead + estimateTokens(messages);
      // The endpoint counts more than we did: at least the window.
      if (refused && this.opts.compaction) used = Math.max(used, this.opts.compaction.contextWindow);
      const attempt = await this.compactIfNeeded(id, messages, used, overhead, model, { attempt: step - last.attempt, failed: step - last.failed }, signal, opts.onCompaction);
      if (refused && !attempt?.next) throw refused; // nothing to send that it has not refused already
      if (attempt) {
        // An attempt that changed nothing (nothing to cut, a summary that failed, a result refused) counts
        // too: trying again at the very next step would only pay for the same summary again.
        if (attempt.next) {
          messages.splice(0, messages.length, ...attempt.next);
          measured = null;
        }
        last.attempt = step;
        if (attempt.failed) last.failed = step;
      }
      const result = streamText({
        model,
        ...(input.systemPrompt ? { instructions: input.systemPrompt } : {}),
        messages: this.opts.vision ? messages : withoutImages(messages),
        tools,
        stopWhen: isStepCount(1),
        // The error also arrives as an `error` part, which fails the turn below; the SDK's default
        // handler would only print it a second time.
        onError: () => {},
        ...(signal ? { abortSignal: signal } : {}),
        ...(effort ? { providerOptions: { [this.opts.provider.name]: { reasoningEffort: effort } } } : {}),
      });
      let stepText = "";
      let begun = false; // the host was handed some of this answer
      let failed: unknown = null;
      for await (const part of result.stream) {
        begun ||= ["text-delta", "reasoning-delta", "tool-input-start", "tool-call"].includes(part.type);
        switch (part.type) {
          case "text-delta":
            stepText += part.text;
            opts.onToken?.(part.text, false);
            break;
          case "reasoning-delta":
            opts.onToken?.(part.text, true);
            break;
          case "tool-input-start":
            opts.onToolDraft?.(part.toolName);
            break;
          case "tool-call":
            opts.onTool?.(part.toolName, part.input);
            break;
          case "error":
            failed ??= part.error;
            break;
          case "abort":
            failed ??= new DOMException("This operation was aborted", "AbortError");
            break;
        }
      }
      if (failed) {
        // An estimate can be wrong, and a history the endpoint refuses would be refused again on every continue:
        // compact it and send the step once more. Not when the host was handed a part of the answer: it would get both.
        if (!refused && !begun && this.opts.compaction && this.opts.store.compact && !signal?.aborted && isTooLong(failed)) {
          refused = failed;
          step--;
          continue;
        }
        throw failed instanceof Error ? failed : new Error(String(failed));
      }
      refused = null;
      const finalStep = await result.finalStep;
      const u = finalStep.usage;
      // The LAST call's usage is the context's size now; per-turn sums of every call would read as a
      // context far larger than it is. No cost: an OpenAI-compatible endpoint does not report one.
      usage = {
        model: modelId,
        costUsd: 0,
        inputTokens: u.inputTokenDetails?.noCacheTokens ?? u.inputTokens ?? 0,
        outputTokens: u.outputTokens ?? 0,
        cacheReadTokens: u.inputTokenDetails?.cacheReadTokens ?? 0,
        cacheCreationTokens: u.inputTokenDetails?.cacheWriteTokens ?? 0,
      };
      const response = finalStep.response.messages as ModelMessage[];
      // An endpoint that reports no usage leaves the rough estimate in charge, rather than a zero that
      // would read as an empty context and never compact.
      // Input usage, not just output: an endpoint reporting only its output would otherwise read as a
      // context of a few tokens.
      measured = (u.inputTokens ?? 0) > 0 ? { tokens: (u.inputTokens ?? 0) + (u.outputTokens ?? 0), messages: messages.length + response.length } : null;
      await keep(response);
      const calls = finalStep.toolCalls;
      if (!calls.length) {
        text = stepText;
        break;
      }
      // A call the SDK already answered (input that fails the tool's schema, a tool that does not exist)
      // has its error result in the response just kept. Running it as well would hand the handler input its
      // schema never checked, and give the model two results for one call.
      const answered = new Set(response.flatMap((m) => (m.role === "tool" ? m.content.flatMap((p) => (p.type === "tool-result" ? [p.toolCallId] : [])) : [])));
      // One at a time, in the order the model wrote them: a call may depend on the one before it, and the
      // transcript then reads in the order things happened.
      //
      // EVERY call gets a result, whatever happens: a tool that throws answers as an error (as an MCP server
      // answers a throwing handler on Claude, so the turn goes on); a stop answers the call it interrupted
      // and every call after it, and only then ends the turn. Saved before the turn ends, so the next turn
      // resumes a conversation in which nothing is left unanswered.
      const results: ToolResultPart[] = [];
      const images: ToolImage[] = [];
      let stopped: unknown = null;
      for (const call of calls) {
        if (answered.has(call.toolCallId)) continue;
        if (stopped === null && signal?.aborted) stopped = signal.reason ?? new DOMException("This operation was aborted", "AbortError");
        if (stopped !== null) {
          results.push(errorResult(call, "Not run: the turn was stopped before this call."));
          continue;
        }
        const found = call.invalid ? undefined : defs.get(call.toolName);
        if (!found) {
          results.push(errorResult(call, call.invalid ? `Not run: the call's input is not valid for ${call.toolName}.` : `no tool named ${call.toolName}`));
          continue;
        }
        let res: ToolResult;
        try {
          res = await runAtBoundary(this.opts.boundary, { name: found.def.name, recordedName: found.recordedName, args: call.input, ...(signal ? { signal } : {}) }, () => found.def.handler(call.input));
        } catch (e) {
          if (signal?.aborted) {
            stopped = e;
            res = { content: [{ type: "text", text: "Interrupted: the turn was stopped while this call ran." }], isError: true };
          } else {
            res = { content: [{ type: "text", text: e instanceof Error ? e.message : String(e) }], isError: true };
          }
        }
        const { output, images: shown } = toToolOutput(res, this.opts.vision);
        images.push(...shown);
        if ("value" in output && typeof output.value === "string") output.value = clipResult(output.value, resultLimit);
        results.push({ type: "tool-result", toolCallId: call.toolCallId, toolName: call.toolName, output });
      }
      if (results.length) await keep([{ role: "tool", content: results }]);
      if (images.length) {
        await keep([
          {
            role: "user",
            content: [
              { type: "text", text: `${TOOL_IMAGES_PREFIX} (${images.length}):` },
              ...images.map((i) => ({ type: "file" as const, data: i.data, mediaType: i.mediaType })),
            ],
          },
        ]);
      }
      if (stopped !== null) throw stopped;
      // Not after a stop: what the host hands over counts as delivered, and no request would carry it.
      if (this.opts.boundary?.arrivals && !signal?.aborted) {
        let arrived: TurnMessage[] | null = null;
        try {
          arrived = await this.opts.boundary.arrivals();
        } catch {
          // a hiccup in the host's inbox never breaks the turn; it can deliver at the next batch
        }
        if (arrived?.length) await keep([arrivalsMessage(inParts(arrived, !!this.opts.vision))]);
      }
    }
    // Nothing follows the last model call here (no process to wait for), so the result is known exactly when
    // the run returns: `onResult` fires right before it, for a host that delivers from there.
    const out: AdapterRunResult = { text: text.trim(), backendSessionId: id, usage };
    opts.onResult?.(out);
    return out;
  }

  /**
   * Compact when the context is past the threshold: the compacted history, already stored, or null.
   *
   * Not again in the same turn until the agent has taken enough new steps to be worth it: a history the
   * compactor cannot get under the threshold (a huge current step) would otherwise be compacted, and pay for
   * a summary, before every single call. Unless it would not fit the window at all: that request would fail, so
   * it is compacted now, but without asking again for a summary that has just failed.
   */
  private async compactIfNeeded(
    id: string,
    messages: ModelMessage[],
    used: number,
    overhead: number,
    model: LanguageModel,
    /** Steps since the last attempt of this turn, and since the last one that asked for a summary in vain. */
    since: { attempt: number; failed: number },
    signal: AbortSignal | undefined,
    onCompaction?: (event: CompactionEvent) => void,
  ): Promise<{ next: ModelMessage[] | null; failed: boolean } | null> {
    const c = this.opts.compaction;
    if (!c || !this.opts.store.compact) return null;
    const threshold = c.threshold ?? 0.75;
    const keepRecentSteps = c.keepRecentSteps ?? 8;
    if (used <= c.contextWindow * threshold) return null;
    if (since.attempt < keepRecentSteps && used <= c.contextWindow * WINDOW_LIMIT) return null;
    let summarized = false;
    let summaryError: string | undefined;
    let summaryTokens = 0;
    let droppedSteps = 0;
    let failed = false;
    const input = { messages, usedTokens: used, overheadTokens: overhead };
    const next = await (c.compactor ?? defaultCompactor)({
      ...input,
      contextWindow: c.contextWindow,
      target: c.target ?? 0.5,
      keepRecentSteps,
      summarize: async (older) => {
        const problems: string[] = [];
        if (since.failed < keepRecentSteps) {
          summaryError = "not asked for again so soon after it failed";
          return "";
        }
        for (const request of summaryRequests(older)) {
          try {
            const r = await generateText({
              model: c.summaryModel ? this.chat(c.summaryModel) : model,
              instructions: SUMMARY_INSTRUCTIONS,
              messages: request,
              ...(signal ? { abortSignal: signal } : {}),
            });
            summaryTokens += (r.usage.inputTokens ?? 0) + (r.usage.outputTokens ?? 0);
            const problem = summaryProblem(r.text, r.finishReason);
            if (!problem) {
              summarized = true;
              return r.text;
            }
            problems.push(problem);
          } catch (e) {
            // A stop is a stop. Anything else (the summary endpoint down, a wrong summary model, a
            // transcript too long for a smaller one) must not fail a turn whose request would still fit.
            if (signal?.aborted) throw e;
            problems.push(e instanceof Error ? e.message : String(e));
          }
        }
        // No summary is better than a wrong one, which would replace the older turns for good: answer "" and
        // the compactor keeps what pruning got.
        failed = true;
        summaryError = [...new Set(problems)].join("; then ");
        return "";
      },
      onDropped: (steps) => (droppedSteps = steps),
    });
    if (!next) {
      // Nothing changed, but a summary that failed is still news: the context stays over its threshold.
      if (summaryError) this.opts.onCompaction?.({ beforeTokens: used, afterTokens: used, summarized: false, ...(summaryTokens ? { summaryTokens } : {}), summaryError });
      return { next: null, failed };
    }
    // A compacted history is stored for good, so it must be one an endpoint will take: a host's compactor
    // is checked as strictly as the default (which never trips this).
    const problem = malformedHistory(next);
    if (problem) {
      this.opts.onCompaction?.({ beforeTokens: used, afterTokens: used, summarized: false, rejected: problem });
      return { next: null, failed };
    }
    await this.opts.store.compact(id, next);
    const afterTokens = Math.round(sizeOf(input)(next));
    this.opts.onCompaction?.({
      beforeTokens: used,
      afterTokens,
      summarized,
      ...(droppedSteps ? { droppedSteps } : {}),
      ...(summaryTokens ? { summaryTokens } : {}),
      ...(summaryError ? { summaryError } : {}),
    });
    // The host-facing report, the same shape the Claude driver gives (adapter.ts `CompactionEvent`). Only
    // a compaction that happened: one that failed or was refused left the conversation as it was.
    onCompaction?.({ trigger: "auto", tokensBefore: used, tokensAfter: afterTokens, summarized });
    return { next, failed };
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private toolSet(bundles: ToolBundle<any>[]): { tools: ToolSet; defs: Map<string, { def: ToolDef; recordedName: string }> } {
    const tools: ToolSet = {};
    const defs = new Map<string, { def: ToolDef; recordedName: string }>();
    for (const bundle of bundles) {
      for (const def of bundle.tools as ToolDef[]) {
        const wire = wireToolName(bundle.serverName, def.name);
        // No `execute`: the SDK then returns the call instead of running it, and the loop above runs it.
        tools[wire] = tool({ description: def.description, inputSchema: z.object(def.inputSchema) });
        defs.set(wire, { def, recordedName: this.opts.recordAs ? this.opts.recordAs(bundle.serverName, def.name) : def.name });
      }
    }
    return { tools, defs };
  }
}
