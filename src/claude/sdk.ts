import { query, type Options, type SDKMessage, type SDKUserMessage } from "@anthropic-ai/claude-agent-sdk";
import { EFFORT_LEVELS, type EffortLevel } from "../effort.ts";
import { LostSessionError, usageOfFailedTurn, withTurnUsage, type CompactionEvent, type ModelChoice, type TurnResultInfo, type TurnUsage } from "../adapter.ts";
import type { ToolBoundary } from "../boundary.ts";
import type { TurnMessage } from "../message.ts";
import type { Prompt } from "../tool.ts";
import { arrivalsHook, type ArrivalsTurn, ClaudeInput, claudeOpening, claudeUserMessage } from "./input.ts";
import { ClaudeStreamTranslator } from "./stream.ts";

/**
 * The Claude Agent SDK, driven for a host that owns its own tools. Knows nothing about any store: it runs
 * one turn and returns the conclusion and the SDK's session id.
 *
 * WHICH LOGIN a turn runs on is a CLAUDE_CONFIG_DIR (where `claude auth login` left its credentials):
 * `configDir` here. Absent leaves the environment as it is, which is the login of the user the process
 * runs as. Picking among several logins is a host's policy, not this module's.
 *
 * No settings FILE is read (`settingSources: []`), so `<configDir>/settings.json` is ignored too. A login
 * that needs a setting to authenticate (an `apiKeyHelper` that prints a Console API key) names a settings
 * file in `settings`: Claude Code loads it as its flag settings (`--settings`), which apply even with no
 * setting sources. It is passed on every entry point (a turn, `listClaudeModels`, `probeClaudeAccount`),
 * since each one starts its own Claude Code process.
 */

/**
 * The environment for every Claude Code subprocess. The CLI otherwise fetches the logged-in claude.ai
 * account's connectors (Notion, Linear, …) and loads them as MCP servers in EVERY session: callable tools
 * and "needs authentication" notices the host never granted, which also bypass `tools: []`.
 * `settingSources: []` means the `disableClaudeAiConnectors` setting is never read, so the env var is the
 * only switch. The SDK's `env` REPLACES the child's environment rather than merging, hence the spread.
 */
export function claudeSubprocessEnv(configDir: string | null | undefined = null): NonNullable<Options["env"]> {
  return { ...process.env, ENABLE_CLAUDEAI_MCP_SERVERS: "false", ...(configDir ? { CLAUDE_CONFIG_DIR: configDir } : {}) };
}

/**
 * The models the SDK reports for a login. `supportedModels()` lives on the Query object, so this boots a
 * throwaway query (empty prompt, never iterated → the prompt never runs), pulls the list, and aborts.
 * Cheap enough to call once and cache at the caller.
 */
export async function listClaudeModels(configDir: string | null = null, settings: string | null = null): Promise<ModelChoice[]> {
  const ac = new AbortController();
  const q = query({ prompt: "", options: { tools: [], settingSources: [], permissionMode: "dontAsk", abortController: ac, env: claudeSubprocessEnv(configDir), ...(settings ? { settings } : {}) } });
  try {
    const models = await q.supportedModels();
    return models.map((m) => ({
      id: m.value,
      canonicalId: m.resolvedModel,
      label: m.displayName,
      description: m.description,
      // Only what ModelInfo actually carries. There is deliberately no "vision" here: the SDK reports no
      // such field, and inventing the label from a guess is the kind of claim that goes stale silently.
      capabilities: [
        ...(m.supportsEffort && m.supportedEffortLevels?.length ? [`effort ${m.supportedEffortLevels[0]}–${m.supportedEffortLevels[m.supportedEffortLevels.length - 1]}`] : []),
        ...(m.supportsAdaptiveThinking ? ["adaptive thinking"] : []),
        ...(m.supportsFastMode ? ["fast mode"] : []),
      ],
      // Narrowed to the levels this package has a name for, in OUR order rather than the SDK's.
      effortLevels: m.supportsEffort ? EFFORT_LEVELS.filter((l) => m.supportedEffortLevels?.includes(l)) : [],
    }));
  } finally {
    ac.abort(); // discard the throwaway session; the empty prompt never ran
  }
}

/** How full one limit window is, in percent (0–100), and when it resets. */
export interface UsageWindow {
  utilization: number | null;
  resetsAt: string | null;
}

/** What a login says about itself. */
export interface AccountProbe {
  email: string | null;
  plan: string | null;
  fiveHour: UsageWindow | null;
  sevenDay: UsageWindow | null;
}

/**
 * Ask a login about itself, the way `listClaudeModels` asks for models: a throwaway query whose empty
 * prompt never runs, so no model is called and no quota is spent. The plan comes from `accountInfo()`; the
 * windows from Claude Code's own /usage data, which the SDK marks experimental, so a failure there leaves
 * them null rather than failing the probe.
 */
export async function probeClaudeAccount(configDir: string | null, timeoutMs = 15_000, settings: string | null = null): Promise<AccountProbe> {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), timeoutMs);
  const q = query({ prompt: "", options: { tools: [], settingSources: [], permissionMode: "dontAsk", abortController: ac, env: claudeSubprocessEnv(configDir), ...(settings ? { settings } : {}) } });
  try {
    const info = await q.accountInfo();
    let windows: { five_hour?: { utilization: number | null; resets_at: string | null } | null; seven_day?: { utilization: number | null; resets_at: string | null } | null } | null = null;
    let plan = info.subscriptionType ?? null;
    try {
      const usage = await q.usage_EXPERIMENTAL_MAY_CHANGE_DO_NOT_RELY_ON_THIS_API_YET({ skipBehaviors: true });
      windows = usage.rate_limits ?? null;
      plan = plan ?? usage.subscription_type ?? null;
    } catch {
      // The usage call is experimental; the plan alone is still worth showing.
    }
    const win = (w: { utilization: number | null; resets_at: string | null } | null | undefined): UsageWindow | null =>
      w ? { utilization: w.utilization, resetsAt: w.resets_at } : null;
    return { email: info.email ?? null, plan, fiveHour: win(windows?.five_hour), sevenDay: win(windows?.seven_day) };
  } finally {
    clearTimeout(timer);
    ac.abort(); // discard the throwaway session; the empty prompt never ran
  }
}

/** One reading of how full a limit window is, from a turn's `rate_limit_event`. */
export interface RateLimitReading {
  window: "five_hour" | "seven_day";
  /** 0–100 (the event says 0–1; normalised here). */
  percent: number;
  /** Epoch ms, or null when the event did not say. */
  resetsAt: number | null;
}

export interface RunClaudeAgentInput {
  /** The login to run on (absent: the process's own environment). */
  configDir?: string | null;
  /** A settings file Claude Code loads as its flag settings, e.g. an `apiKeyHelper` (see the header). */
  settings?: string | null;
  /** Text, or text and images (sent as one user message of content blocks; see `claudePrompt`). */
  prompt: Prompt;
  /** What opens the turn instead of `prompt`, with authors (`AdapterRunInput.messages`). */
  messages?: TurnMessage[];
  /** For its `arrivals` and `undelivered` only: the tools pass through it by themselves (`adaptTools`). */
  boundary?: ToolBoundary;
  systemPrompt?: string;
  /**
   * `false`: Claude Code renders `systemPrompt` fresh on every request instead of recording it in the
   * session and replaying the record. A resume then sends the prompt it is given, not the one the
   * conversation started with (by default a recorded prompt is kept until compaction, and a
   * `--system-prompt` passed on resume is ignored). Absent: Claude Code's default (recorded).
   */
  systemPromptSnapshot?: boolean;
  /** Absent: the SDK's own default. A host with a configured default passes it here. */
  model?: string;
  /** How hard the model should think. Absent leaves the model's own default (not the same as any level). */
  effort?: EffortLevel;
  /** Continue a prior conversation by its session id. */
  resumeSessionId?: string;
  /** With resumeSessionId, branch into a new session id instead of continuing in place. */
  forkSession?: boolean;
  /** SDK MCP servers to expose (see claude/mcp.ts `adaptTools`). */
  mcpServers?: Options["mcpServers"];
  /** Tools the agent may call without asking. Defaults to none (conversation-only). */
  allowedTools?: string[];
  /**
   * Claude Code's BUILT-IN tools (Bash, Read, WebSearch, …) to expose. Default: NONE, and that default is
   * the safety boundary: without `tools: []` they default to the full claude_code preset and the agent can
   * read the host's cwd or run bash, even under `dontAsk` (which only denies execution, it does not hide
   * the tools). A host that wants some names them here, and must also list them in `allowedTools`.
   */
  builtinTools?: string[];
  onToken?: (text: string, thinking?: boolean) => void;
  onTool?: (name: string, input?: unknown) => void;
  onToolDraft?: (name: string) => void;
  /** Fired once, the first time the SDK reveals its session_id (every message carries it). */
  onSessionId?: (id: string) => void;
  /** Each `rate_limit_event`: how full a window of this login is, as of this request. */
  onRateLimit?: (reading: RateLimitReading) => void;
  /** Claude Code compacted the conversation (a `compact_boundary` message; stream.ts `compactionOf`). */
  onCompaction?: (event: CompactionEvent) => void;
  /**
   * The turn's `result` arrived, successfully: fired before the run resolves, and before the Claude Code
   * process has exited (the run resolves only once it has, about half a second later).
   */
  onResult?: (info: TurnResultInfo) => void;
  /** Abort the run mid-flight (user stop). */
  signal?: AbortSignal;
}

export interface RunClaudeAgentResult {
  text: string;
  sessionId: string;
  usage: TurnUsage;
}

/** The SDK options a run is started with. Exported for tests: these flags ARE the behaviour. */
export function claudeQueryOptions(input: RunClaudeAgentInput): Options {
  const options: Options = {
    ...(input.model ? { model: input.model } : {}),
    tools: input.builtinTools ?? [],
    // Auto-allow the host's MCP tools (they would otherwise be gated by dontAsk).
    allowedTools: input.allowedTools ?? [],
    permissionMode: "dontAsk",
    settingSources: [],
    // Ask for thinking SUMMARIES instead of the default empty blocks. Newer models (Opus 5.5 and its
    // generation) write their user-facing notes between tool calls as progress-update `thinking` blocks
    // rather than `text`, so at the default `omitted` display a turn's mid-way commentary never reaches
    // the host. `updates` is what the API recommends, but the bundled Claude Code rejects it, so
    // `summarized` it is: reasoning summaries come along too, and stream.ts shows both as prose. Passed
    // as a raw CLI flag rather than the SDK's `thinking` option, which would also force a thinking TYPE
    // and override each model's default.
    extraArgs: { "thinking-display": "summarized" },
    env: claudeSubprocessEnv(input.configDir ?? null),
    ...(input.settings ? { settings: input.settings } : {}),
    ...(input.onToken || input.onTool || input.onToolDraft ? { includePartialMessages: true } : {}),
    ...(input.mcpServers ? { mcpServers: input.mcpServers } : {}),
    ...(input.effort ? { effort: input.effort } : {}),
    ...(input.systemPrompt
      ? { systemPrompt: input.systemPromptSnapshot === false ? { type: "custom" as const, prompt: input.systemPrompt, snapshot: false } : input.systemPrompt }
      : {}),
    ...(input.resumeSessionId ? { resume: input.resumeSessionId } : {}),
    ...(input.forkSession ? { forkSession: true } : {}),
  };
  return options;
}

/**
 * The prompt as `query` takes it. A string goes as it always has. Parts go as ONE user message of content
 * blocks, through the SDK's streaming input (an iterable of user messages): a string prompt cannot carry an
 * image. The iterable ends after that message, so the turn is still a single user turn: the SDK closes the
 * CLI's input once the first result arrives (it waits for it because in-process MCP tools need the channel).
 * The same holds on a resume: the message is the next user message of the resumed session.
 */
export function claudePrompt(prompt: Prompt): string | AsyncIterable<SDKUserMessage> {
  if (typeof prompt === "string") return prompt;
  const message = claudeUserMessage(prompt);
  return (async function* () {
    yield message;
  })();
}

/** Why a non-success `result` ended the run: its subtype, then the CLI's own errors when it gave some. */
export function resultErrorMessage(result: { subtype: string; errors?: unknown }): string {
  const errors = Array.isArray(result.errors) ? result.errors.filter((e): e is string => typeof e === "string" && e.length > 0) : [];
  return `Claude Agent SDK run ended with "${result.subtype}"${errors.length ? `: ${errors.join("; ")}` : ""}`;
}

/**
 * The Claude Code CLI's own words when the session to resume does not exist (a new machine, a cleaned config
 * dir). Only this text counts as a lost session: a generic failure may be an outage or an expired login.
 */
export const LOST_SESSION_TEXT = "No conversation found with session ID";

/**
 * The error a non-success `result` ends the run with: `LostSessionError` when the run resumed
 * `resumeSessionId` and one of the CLI's errors IS its lost-session message for that id (it starts with
 * `LOST_SESSION_TEXT` and names the id), a plain Error otherwise: an upstream error that merely quotes the
 * phrase is not a lost session. Its message is `resultErrorMessage` either way.
 */
export function resultError(result: { subtype: string; errors?: unknown }, resumeSessionId?: string): Error {
  const message = resultErrorMessage(result);
  const errors = Array.isArray(result.errors) ? result.errors.filter((e): e is string => typeof e === "string") : [];
  const lost = !!resumeSessionId && errors.some((e) => e.trimStart().startsWith(LOST_SESSION_TEXT) && e.includes(resumeSessionId));
  return lost ? new LostSessionError(resumeSessionId!, message) : new Error(message);
}

/**
 * The error of an `is_error` result: Claude Code's report of an API error (credit too low, a 500, an
 * overloaded API, ...), which comes as subtype "success" with the error's text as its `result`. Worded as
 * the SDK words the error it throws for one on a one-shot query, so both paths read the same; the CLI's
 * `errors`, when it gave some, are added.
 */
export function errorResultError(result: { subtype: string; result?: unknown; errors?: unknown }): Error {
  const text = typeof result.result === "string" && result.result.trim() ? result.result.trim() : null;
  const errors = Array.isArray(result.errors) ? result.errors.filter((e): e is string => typeof e === "string" && e.length > 0 && e !== text) : [];
  const why = [text, ...errors].filter(Boolean).join("; ") || `"${result.subtype}" with is_error`;
  return new Error(`Claude Code returned an error result: ${why}`);
}

/**
 * What ONE turn cost, from its `result`.
 *
 * `total_cost_usd` is NOT that. It is the conversation's running total as the process counts it, and a
 * process that RESUMES a conversation starts from the total restored from the session file (its
 * `cost-state`), so even a one-shot turn on a resume reports every earlier turn's cost too (measured: 225,
 * 450, 675 µ$ over three resumes of 225 µ$ turns); on a resident CLI it also grows turn by turn.
 *
 * The turn's own cost is `model_usage_since_last_result`: per model, what the process counted since its
 * previous result (since it started, for its first), with nothing carried over from a resume. Claude Code
 * states each call on at most one result, so summing it over a conversation's results is its true cost.
 * It is an `@internal` field, absent from the SDK's types, and read defensively: the CLI bundled with
 * SDK 0.3.322 states it (and newer ones; this package develops and tests against 0.3.322), that of 0.3.280
 * does not, nor does an error result the CLI builds by hand (a start-up failure).
 *
 * FALLBACK, for a host on an OLDER SDK (the peer range still admits >=0.3.280): without the field, the
 * cost is the rise of `total_cost_usd` over `base` (the process's previous result's total, 0 for its
 * first). That is exact on a fresh conversation and between turns of one process, but the FIRST turn of
 * a process that RESUMED a conversation OVER-REPORTS: it includes every earlier turn's cost, because no
 * message states the restored baseline. A host metering spend on resumes should run SDK >=0.3.322.
 */
export function turnCostUsd(result: unknown, base = 0): number {
  const r = result as { total_cost_usd?: unknown; model_usage_since_last_result?: unknown };
  const since = r.model_usage_since_last_result;
  if (since && typeof since === "object" && !Array.isArray(since)) {
    let sum = 0;
    for (const u of Object.values(since as Record<string, unknown>)) {
      const c = (u as { costUSD?: unknown } | null)?.costUSD;
      if (typeof c === "number" && Number.isFinite(c)) sum += c;
    }
    return sum;
  }
  const total = typeof r.total_cost_usd === "number" ? r.total_cost_usd : 0;
  return Math.max(0, total - base);
}

/** The per-turn callbacks a turn's messages are reported through (a subset of `RunClaudeAgentInput`). */
export type ClaudeTurnCallbacks = Pick<RunClaudeAgentInput, "onToken" | "onTool" | "onToolDraft" | "onSessionId" | "onRateLimit" | "onCompaction" | "onResult">;

/**
 * ONE turn's reading of the SDK's message stream: callbacks out, and the turn's conclusion when its `result`
 * arrives. Shared by `runClaudeAgent` (one process per turn) and `ClaudeSession` (one process, many turns),
 * so both report a turn the same way.
 */
export class ClaudeTurn {
  text = "";
  sessionId = "";
  usage: TurnUsage;
  /**
   * Whether a `result` has priced the turn. Claude Code reports an API error (credit too low, a 500) as a
   * result with subtype "success" and is_error set, and the SDK then throws its own error for it, with
   * nothing on it: once a result has arrived, whatever ends the run carries what the turn cost.
   */
  priced = false;
  /** The error of an is_error result (see `errorResultError`), once one arrived. */
  error: Error | null = null;
  /** Whether this turn's `result` arrived (success or not). */
  done = false;
  /**
   * The LAST assistant message's usage = the size of the final prompt = current context occupancy. Used for
   * the token counts instead of the `result` message's usage, which aggregates the whole turn across every
   * tool round-trip (that sums cache-reads, so a heavy multi-tool turn reads as a huge, misleading "context
   * %"). Cost still comes from the result (its total_cost_usd is the turn total).
   */
  private ctxUsage: { input: number; cacheRead: number; cacheCreation: number; output: number } | null = null;
  /** Prose and tool calls, from the stream or (on Claude Code's non-streaming fallback) from the complete assistant message — see stream.ts. */
  private readonly translator: ClaudeStreamTranslator;
  /** Results still expected from opening messages that asked the model nothing (`opts.quietResults`). */
  private quiet: number;
  /** Whether the model has said anything in this turn yet. */
  private spoke = false;

  constructor(
    private readonly cb: ClaudeTurnCallbacks,
    private readonly model: string,
    private readonly resumeSessionId?: string,
    /**
     * `handle` records an is_error result's error in `error` instead of throwing it, because the SDK will
     * throw its own for it (a one-shot query does; a streaming input that stays open does not).
     */
    private readonly opts: {
      sdkThrowsOnErrorResult?: boolean;
      /**
       * The `total_cost_usd` of the process's previous result (0 for its first): the fallback baseline of
       * `turnCostUsd`, used only when a result does not say its own cost. A resident session passes it.
       */
      costBase?: number;
      /**
       * How many of the turn's opening messages were sent `shouldQuery: false` (input.ts). Claude Code
       * reports an empty successful `result` for each before the model is asked anything; those are not the
       * turn's, and reading one as such would end it before it began.
       */
      quietResults?: number;
    } = {},
  ) {
    this.quiet = opts.quietResults ?? 0;
    this.usage = { model, costUsd: 0, inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheCreationTokens: 0 };
    this.translator = new ClaudeStreamTranslator({ onToken: cb.onToken, onTool: cb.onTool, onToolDraft: cb.onToolDraft, onCompaction: cb.onCompaction });
  }

  /** Read one message. Throws the turn's error on a non-success `result` (with its usage attached). */
  handle(message: SDKMessage): void {
    // Every message carries session_id: surface it from the FIRST one, not at `result`. A run killed
    // mid-flight (a restart) must still be resumable.
    const mid = (message as { session_id?: string }).session_id;
    if (mid && !this.sessionId) {
      this.sessionId = mid;
      this.cb.onSessionId?.(this.sessionId);
    }
    this.translator.handle(message as { type: string; event?: unknown; message?: unknown; subtype?: unknown; compact_metadata?: unknown });
    if (message.type === "rate_limit_event") {
      const info = (message as { rate_limit_info?: { rateLimitType?: string; utilization?: number; resetsAt?: number } }).rate_limit_info;
      const window = info?.rateLimitType === "five_hour" || info?.rateLimitType === "seven_day" ? info.rateLimitType : null;
      if (window && typeof info?.utilization === "number") {
        this.cb.onRateLimit?.({ window, percent: info.utilization * 100, resetsAt: typeof info.resetsAt === "number" ? info.resetsAt * 1000 : null });
      }
    } else if (message.type === "assistant") {
      this.spoke = true;
      // Each assistant message carries the usage of the API request that produced it; keep the latest so
      // `result` can report context occupancy (final prompt size), not the turn sum.
      const mu = (message.message as {
        usage?: { input_tokens?: number; output_tokens?: number; cache_read_input_tokens?: number; cache_creation_input_tokens?: number };
      }).usage;
      if (mu) {
        this.ctxUsage = {
          input: mu.input_tokens ?? 0,
          output: mu.output_tokens ?? 0,
          cacheRead: mu.cache_read_input_tokens ?? 0,
          cacheCreation: mu.cache_creation_input_tokens ?? 0,
        };
      }
    } else if (message.type === "result") {
      if (this.quiet > 0 && !this.spoke && message.subtype === "success" && !message.is_error) {
        this.quiet--;
        return;
      }
      this.sessionId = message.session_id;
      // cost/usage live on the final result message; guard each field (beta surface).
      const m = message as {
        total_cost_usd?: number;
        usage?: { input_tokens?: number; output_tokens?: number; cache_read_input_tokens?: number; cache_creation_input_tokens?: number };
      };
      const u = m.usage ?? {};
      const ctx = this.ctxUsage;
      this.usage = {
        model: this.model,
        costUsd: turnCostUsd(message, this.opts.costBase ?? 0),
        inputTokens: ctx?.input ?? u.input_tokens ?? 0,
        outputTokens: ctx?.output ?? u.output_tokens ?? 0,
        cacheReadTokens: ctx?.cacheRead ?? u.cache_read_input_tokens ?? 0,
        cacheCreationTokens: ctx?.cacheCreation ?? u.cache_creation_input_tokens ?? 0,
      };
      this.priced = true;
      this.done = true;
      const isError = (message as { is_error?: unknown }).is_error === true;
      if (message.subtype === "success" && !isError) {
        this.text = message.result;
        this.cb.onResult?.({ text: this.text.trim(), backendSessionId: this.sessionId, usage: this.usage });
      } else if (message.subtype === "success") {
        // An API error (credit too low, a 500, ...): Claude Code reports it as a "success" result with
        // is_error set and the error's text as its result. It is NOT the turn's reply: no onResult, and the
        // turn fails with the usage it had (see `errorResultError`).
        this.error = withTurnUsage(errorResultError(message), this.usage);
        if (!this.opts.sdkThrowsOnErrorResult) throw this.error;
      } else {
        // The turn failed, but what it spent is known: the error carries it (adapter.ts usageOfFailedTurn).
        throw withTurnUsage(resultError(message, this.resumeSessionId), this.usage);
      }
    }
  }

  /** An error that ended the turn, with the turn's usage on it when a result had priced it. */
  failure(e: unknown): unknown {
    if (this.priced && e instanceof Error && !usageOfFailedTurn(e)) return withTurnUsage(e, this.usage);
    return e;
  }

  result(): RunClaudeAgentResult {
    return { text: this.text.trim(), sessionId: this.sessionId, usage: this.usage };
  }
}

export async function runClaudeAgent(input: RunClaudeAgentInput): Promise<RunClaudeAgentResult> {
  const options = claudeQueryOptions(input);

  // Bridge the caller's AbortSignal to the SDK's AbortController so a stop aborts the query.
  if (input.signal) {
    const ac = new AbortController();
    if (input.signal.aborted) ac.abort();
    else input.signal.addEventListener("abort", () => ac.abort(), { once: true });
    options.abortController = ac;
  }

  // A one-shot query's SDK throws by itself on an is_error result, and that throw (its message, the usage
  // `failure` attaches) is what a failed turn has always ended with here, so the turn lets it through.
  // With an input held open (below) it does not throw, and `turn.error` fails the turn after the loop.
  const opening = input.messages?.length ? claudeOpening(input.messages) : null;
  const turn = new ClaudeTurn(input, input.model ?? "", input.resumeSessionId, { sdkThrowsOnErrorResult: true, quietResults: opening ? opening.length - 1 : 0 });
  // A plain prompt with nothing to deliver mid-turn keeps the one-shot form. Otherwise the input stays open
  // until the turn's own result, and is closed there: that is what lets the CLI exit.
  const arriving: ArrivalsTurn | null = input.boundary?.arrivals ? { boundary: input.boundary, stopped: () => !!input.signal?.aborted } : null;
  const live = opening || arriving ? new ClaudeInput() : null;
  if (live) for (const m of opening ?? [claudeUserMessage(input.prompt)]) void live.push(m);
  if (live && arriving) options.hooks = arrivalsHook(live, () => arriving);
  try {
    for await (const message of query({ prompt: live ?? claudePrompt(input.prompt), options })) {
      turn.handle(message);
      if (turn.done) live?.close();
    }
  } catch (e) {
    throw turn.failure(e);
  } finally {
    live?.abandon();
    await arriving?.delivering;
  }
  if (turn.error) throw turn.error;
  return turn.result();
}
