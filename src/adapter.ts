import type { EffortLevel } from "./effort.ts";
import type { TurnMessage } from "./message.ts";
import type { Prompt, ToolBundle } from "./tool.ts";

/**
 * The backend-neutral driver contract. A host talks only to a BackendAdapter, so adding or swapping a
 * driver never touches the caller. Each call is one TURN: the adapter exposes the tools, drives the model,
 * streams its output through `opts`, and returns the conclusion and usage.
 *
 * Conversation identity:
 *   - `run` starts a fresh conversation; result.backendSessionId is its id.
 *   - `continueRun` resumes an existing conversation in place.
 * Ids are NOT portable between drivers.
 *
 * A LOST conversation: `continueRun` on an id whose conversation no longer exists throws `LostSessionError`,
 * whatever the driver. It is the only error that means that, so a host can start over fresh on it and treat
 * every other failure (an outage, an expired login) as one that must not discard the conversation.
 */

/** `continueRun`'s conversation no longer exists (the session file or the stored history is gone). */
export class LostSessionError extends Error {
  constructor(
    readonly backendSessionId: string,
    message = `conversation ${backendSessionId} no longer exists`,
  ) {
    super(message);
    this.name = "LostSessionError";
  }
}

export interface AdapterRunOptions {
  /**
   * Live token deltas. `thinking` marks the model's thinking as opposed to its reply. Every driver must
   * tag it: a switch between the two is where a transcript starts a new row.
   */
  onToken?: (text: string, thinking?: boolean) => void;
  /** Each tool invocation, with its parsed input, once its arguments are complete. */
  onTool?: (name: string, input?: unknown) => void;
  /**
   * A tool call's arguments STARTED streaming, before `onTool`. The gap is the model writing, not the
   * tool running, and for a big write it is seconds long. For a live status only.
   */
  onToolDraft?: (name: string) => void;
  /**
   * The conversation id, fired AS SOON as it is known (not at run end), so a run interrupted mid-flight
   * (a process restart) is still resumable.
   */
  onSessionId?: (backendSessionId: string) => void;
  /** Abort the in-flight turn (a user stop). Every driver must honour it. */
  signal?: AbortSignal;
  /**
   * The driver compacted the conversation during this turn: from here on the model sees a summary of what
   * came before, not the messages themselves. Every driver that compacts reports it here, in one shape, so a
   * host can mark the point in a transcript. Fired once per compaction, at the point in the turn it happened.
   */
  onCompaction?: (event: CompactionEvent) => void;
  /**
   * The turn's conclusion, fired once as soon as the driver has it and BEFORE the run's promise resolves.
   * On Claude that is the SDK's `result` message, which arrives some hundreds of ms before the Claude Code
   * process has exited and the run can resolve: a host can deliver the reply from here. Not called for a
   * turn that failed (that run rejects instead), including an API error that Claude Code reports as a
   * "success" result with `is_error`.
   *
   * onResult is NOT the run's verdict: the run may still REJECT after it has fired. On Claude the process
   * goes on after the `result` (it writes its session file and exits), and if that fails (the CLI exits
   * non-zero, it is killed, the SDK throws), the run rejects although onResult already delivered a
   * successful reply. A host that acts on onResult (sends the reply on) must decide what a later
   * rejection of the same run means to it, e.g. keep what was delivered and record the failure, rather
   * than assume a rejection means no reply went out.
   */
  onResult?: (info: TurnResultInfo) => void;
}

/** What `onResult` is told: the same as the run's result. */
export interface TurnResultInfo {
  /** The agent's final text for the turn (trimmed, as the run returns it). */
  text: string;
  /** The conversation id. */
  backendSessionId: string;
  usage: TurnUsage;
}

/** A compaction, as a driver reports it to the host (`AdapterRunOptions.onCompaction`). */
export interface CompactionEvent {
  /** `auto`: the driver's own threshold; `manual`: someone asked for it (Claude Code's `/compact`). */
  trigger: "auto" | "manual";
  /** The context before it, in tokens, as the driver measured it. */
  tokensBefore: number;
  /** The context after it, when the driver reports that. */
  tokensAfter?: number;
  /** Whether the older part was summarized by the model (true) or only pruned (false); absent when unknown. */
  summarized?: boolean;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface AdapterRunInput<B extends ToolBundle<any> = ToolBundle> {
  /**
   * The user message that opens the turn: text, or text and images in order (`PromptPart`). Images go to
   * the model as images; a driver whose model cannot take them replaces each with a short note.
   */
  prompt: Prompt;
  /**
   * What opens the turn when it is not simply the user's one message: messages with their authors, in order
   * (message.ts). They reach the model in one request, each told apart from the others. When given (and not
   * empty), they are sent INSTEAD of `prompt`.
   */
  messages?: TurnMessage[];
  /** Optional per-run system prompt; absent = the driver's default. */
  systemPrompt?: string;
  /** Optional per-run model; absent = the driver's configured default. */
  model?: string;
  /** Reasoning effort for this turn; absent = the driver's own default. */
  effort?: EffortLevel;
  /** The tools to expose for this run. */
  tools: B[];
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface AdapterContinueInput<B extends ToolBundle<any> = ToolBundle> extends AdapterRunInput<B> {
  /** The conversation id returned by a previous run/continue. */
  backendSessionId: string;
  /**
   * The context the previous turn ENDED at, in tokens, if the host recorded it (its last usage: input,
   * cached included, plus output). A driver that manages its own context starts the turn from this
   * measurement rather than from an estimate; one that does not ignores it. When a turn failed since, it is
   * still the last one recorded: the driver allows for what that turn left behind.
   */
  contextTokens?: number;
}

/** One turn's usage. `inputTokens`/`cache*` describe the FINAL request (= context occupancy). */
export interface TurnUsage {
  model: string;
  costUsd: number;
  inputTokens: number; // fresh (uncached) input
  outputTokens: number;
  cacheReadTokens: number; // input served from cache
  cacheCreationTokens: number; // input written to cache
}

/**
 * What a turn that FAILED had already cost, when the driver knows: a host that meters spend (a per-token
 * account with a budget) would otherwise count only the turns that succeed. The Claude driver attaches it
 * to the error a non-success `result` ends the run with (that message still carries the turn's total).
 * The OpenAI-compatible driver attaches none: it prices nothing, so a failed turn there reads as null, as
 * does a turn stopped before any result arrived.
 */
export function usageOfFailedTurn(err: unknown): TurnUsage | null {
  const usage = (err as { turnUsage?: unknown } | null)?.turnUsage;
  return usage && typeof usage === "object" && typeof (usage as TurnUsage).costUsd === "number" ? (usage as TurnUsage) : null;
}

/** Attach a failed turn's usage to the error it ends with (see usageOfFailedTurn). */
export function withTurnUsage<E extends Error>(err: E, usage: TurnUsage): E {
  Object.defineProperty(err, "turnUsage", { value: usage, enumerable: false });
  return err;
}

export interface AdapterRunResult {
  /** The agent's final text for the turn. */
  text: string;
  /** Conversation id: fresh for `run`, the same as the input's for `continueRun`. */
  backendSessionId: string;
  usage: TurnUsage;
}

/** A model a driver offers, for a picker. */
export interface ModelChoice {
  id: string; // the value passed as AdapterRunInput.model
  label: string; // human-readable name for the picker
  provider?: string; // grouping hint
  description?: string;
  /**
   * Short factual labels about what this model can do. Pre-rendered strings rather than flags, because
   * drivers do not know the same things: a `vision?: boolean` would be undefined on a driver that cannot
   * tell and read as "no" at a glance. An empty list means "this driver does not report it".
   */
  capabilities?: string[];
  /** The effort levels this model actually accepts, low → high. Absent or empty = do not offer the choice. */
  effortLevels?: EffortLevel[];
  /** The canonical wire id this row resolves to (`opus` → `claude-opus-…`), when the driver reports one. */
  canonicalId?: string;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface BackendAdapter<B extends ToolBundle<any> = ToolBundle> {
  readonly id: string;
  run(input: AdapterRunInput<B>, opts: AdapterRunOptions): Promise<AdapterRunResult>;
  continueRun(input: AdapterContinueInput<B>, opts: AdapterRunOptions): Promise<AdapterRunResult>;
}
