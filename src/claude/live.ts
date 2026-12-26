import { spawn, type ChildProcess } from "node:child_process";
import { createHash } from "node:crypto";
import { createSdkMcpServer, query, tool, type Query, type SDKMessage, type SpawnedProcess, type SpawnOptions } from "@anthropic-ai/claude-agent-sdk";
import { z } from "zod";
import { LostSessionError } from "../adapter.ts";
import { runAtBoundary, type ToolBoundary } from "../boundary.ts";
import type { EffortLevel } from "../effort.ts";
import type { TurnMessage } from "../message.ts";
import type { Prompt, ToolBundle, ToolDef, ToolResult } from "../tool.ts";
import type { ClaudeTools } from "./mcp.ts";
import { arrivalsHook, type ArrivalsTurn, ClaudeInput, claudeOpening, claudeUserMessage } from "./input.ts";
import { claudeQueryOptions, ClaudeTurn, LOST_SESSION_TEXT, type ClaudeTurnCallbacks, type RunClaudeAgentInput, type RunClaudeAgentResult } from "./sdk.ts";

/**
 * A RESIDENT Claude Code CLI: one process kept running across many turns of one conversation.
 *
 * `runClaudeAgent` starts a new CLI per turn, and the start-up is most of a short turn's latency (about half
 * a second, more in production), plus the reply only reaches the host once the CLI has exited. A session
 * starts ONE `query()` whose prompt is a streaming input that stays open; each `send` pushes the next user
 * message into it and resolves when that turn's `result` arrives. The CLI never restarts between turns.
 *
 * What is FIXED for the life of a session, because a running CLI cannot change it:
 *   - the system prompt (the SDK has no setter): a host that needs another closes this session and opens one;
 *   - the MCP servers and the tool LIST (names, descriptions, schemas). Only the HANDLERS a call reaches can
 *     be swapped (`setTools`): each tool forwards to the current bundle's ToolDef of that name. A host
 *     compares `toolsFingerprint` to know whether its tools still fit a session without opening one;
 *   - the login (configDir), the settings file, the built-in tools.
 * What can change between turns: the model (`setModel`) and the effort (`setEffort`), applied before the
 * next `send`.
 *
 * ABORT: a turn's `signal` interrupts that turn only (`Query.interrupt()`, Claude Code's Esc): the CLI ends
 * the request in flight and reports a `result`, the turn rejects with an AbortError (carrying the turn's
 * usage when the result priced it), and the SESSION STAYS ALIVE for the next `send`; the conversation keeps
 * what the turn had done before the stop, as an interrupted turn in the Claude Code UI does. If the CLI does
 * not report the interrupted turn's `result` within `interruptTimeoutMs`, it can no longer be trusted to be
 * between turns: the session is CLOSED (process killed) and the turn rejects with the AbortError all the same.
 * So is one stopped while a message that arrived mid-turn was still on its way into it: the CLI would run it
 * as a turn of its own. A host tells the two apart by `alive` after the rejection.
 *
 * A FAILED turn (a non-success `result`, or an API error, which Claude Code reports as a "success" result
 * with `is_error`: credit too low, a 500, ...) rejects that turn with the turn's usage on the error and never
 * fires `onResult`; the CLI goes on running, so the session STAYS ALIVE and the next `send` works. Only a CLI
 * that exited ends the session (`alive` false), which a host checks after any rejection.
 *
 * Process and lifecycle POLICY (when to keep one, idle timeouts) is the host's; this only runs the process.
 */

/** Opening a session: the inputs a turn takes today, minus the per-turn ones. */
export interface ClaudeSessionOptions {
  /** The login to run on (absent: the process's own environment). */
  configDir?: string | null;
  /** A settings file Claude Code loads as its flag settings (`RunClaudeAgentInput.settings`). */
  settings?: string | null;
  /** FIXED for the session (see the header). */
  systemPrompt?: string;
  /** As `RunClaudeAgentInput.systemPromptSnapshot`. */
  systemPromptSnapshot?: boolean;
  /** The model of the first turn (absent: the SDK's default); `setModel` changes it. */
  model?: string;
  /** The effort of the first turn (absent: the model's default); `setEffort` changes it. */
  effort?: EffortLevel;
  /** Continue a prior conversation by its session id. */
  resumeSessionId?: string;
  /** With resumeSessionId, branch into a new session id instead of continuing in place. */
  forkSession?: boolean;
  /** Claude Code built-in tools to expose (default none; see `RunClaudeAgentInput.builtinTools`). */
  builtinTools?: string[];
  /** The host's tools. Their LIST is fixed for the session; `setTools` swaps the handlers. */
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  tools?: ToolBundle<any>[];
  /** What every tool call passes through, unless a turn names its own. */
  boundary?: ToolBoundary;
  /** The name a call is recorded under, unless a turn names its own. Default: the bare tool name. */
  recordAs?: (serverName: string, toolName: string) => string;
  /** How long an interrupted turn may take to report its `result` before the session is closed. Default 5 s. */
  interruptTimeoutMs?: number;
  /** Every SDK message of the session, raw, before it is dispatched (diagnostics). */
  onMessage?: (message: SDKMessage) => void;
}

/** One turn's callbacks, signal and tool boundary: they apply to that turn only. */
export interface ClaudeSessionTurn extends ClaudeTurnCallbacks {
  /** Aborts this turn only (see the header for what happens to the session). */
  signal?: AbortSignal;
  /** The boundary this turn's tool calls pass through (default: the session's). */
  boundary?: ToolBoundary;
  /** The name this turn's calls are recorded under (default: the session's). */
  recordAs?: (serverName: string, toolName: string) => string;
}

/** How the CLI process ended. */
export interface ClaudeSessionExit {
  code: number | null;
  signal: NodeJS.Signals | null;
}

/**
 * A stable fingerprint of a tool set as the model sees it: server names, tool names, descriptions and JSON
 * schemas, in order. Two sets with the same fingerprint can share a session (`setTools`); handlers do not
 * count. A host compares it without opening a session.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function toolsFingerprint(bundles: ToolBundle<any>[]): string {
  const shape = bundles.map((b) => [
    b.serverName,
    (b.tools as ToolDef[]).map((t) => [t.name, t.description, z.toJSONSchema(z.object(t.inputSchema), { unrepresentable: "any" })]),
  ]);
  return createHash("sha256").update(JSON.stringify(shape)).digest("hex");
}

const abortError = (): Error => new DOMException("This operation was aborted", "AbortError");

/** The turn in flight. */
interface Running {
  turn: ClaudeTurn | null; // null while the model/effort are being applied, before the message is pushed
  opts: ClaudeSessionTurn;
  aborted: boolean;
  /** What arrived during it and went to the CLI (`arrivalsHook`). */
  sending: NonNullable<ArrivalsTurn["sending"]>;
  settle: (err: unknown, result?: RunClaudeAgentResult) => void;
}

/** The stderr kept from the CLI, for an exit error (bytes). */
const STDERR_TAIL = 8192;

export class ClaudeSession {
  /** The conversation id, once the CLI has said it (from the first message of the first turn). */
  sessionId: string | null = null;
  /** The CLI's pid, once spawned. */
  pid: number | null = null;
  /** Resolves when the CLI process has exited (never rejects). */
  readonly exited: Promise<ClaudeSessionExit>;
  /** The fingerprint of the tool list the session was opened with (`toolsFingerprint`). */
  readonly toolsFingerprint: string;
  readonly systemPrompt: string | undefined;

  private readonly q: Query;
  private readonly inbox = new ClaudeInput();
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private handlers = new Map<string, Map<string, ToolDef<any>>>();
  private running: Running | null = null;
  private model: string | undefined;
  private effort: EffortLevel | null;
  private pendingModel: { model: string | undefined } | null = null;
  private pendingEffort: { level: EffortLevel | null } | null = null;
  private ended = false;
  /** The process's `total_cost_usd` as of its last result: what the turns so far cost, together. */
  private costSoFar = 0;
  private closing = false;
  private hasExited = false;
  private failure: unknown = null;
  private stderrTail = "";
  private resolveExited!: (e: ClaudeSessionExit) => void;

  /** Starts the CLI (it starts working on the first `send`). */
  constructor(private readonly opts: ClaudeSessionOptions = {}) {
    this.exited = new Promise((r) => (this.resolveExited = r));
    this.systemPrompt = opts.systemPrompt;
    this.model = opts.model;
    this.effort = opts.effort ?? null;
    const bundles = opts.tools ?? [];
    this.toolsFingerprint = toolsFingerprint(bundles);
    this.setHandlers(bundles);
    const tools = this.forwardingTools(bundles);
    const builtin = opts.builtinTools ?? [];
    const input: RunClaudeAgentInput = {
      prompt: "",
      configDir: opts.configDir ?? null,
      ...(opts.settings ? { settings: opts.settings } : {}),
      ...(opts.systemPrompt ? { systemPrompt: opts.systemPrompt } : {}),
      ...(opts.systemPromptSnapshot !== undefined ? { systemPromptSnapshot: opts.systemPromptSnapshot } : {}),
      ...(opts.model ? { model: opts.model } : {}),
      ...(opts.effort ? { effort: opts.effort } : {}),
      ...(opts.resumeSessionId ? { resumeSessionId: opts.resumeSessionId } : {}),
      ...(opts.forkSession ? { forkSession: true } : {}),
      mcpServers: tools.mcpServers,
      allowedTools: [...tools.allowedTools, ...builtin],
      ...(builtin.length ? { builtinTools: builtin } : {}),
    };
    const options = claudeQueryOptions(input);
    // Callbacks are per turn, so stream events are always asked for.
    options.includePartialMessages = true;
    options.spawnClaudeCodeProcess = (o) => this.spawn(o);
    // The boundary is the turn's, so it is looked up when a batch of its calls is done.
    options.hooks = arrivalsHook(this.inbox, () => {
      const running = this.running;
      const boundary = running?.opts.boundary ?? this.opts.boundary;
      return running && boundary ? { boundary, stopped: () => running.aborted, sending: running.sending } : null;
    });
    this.q = query({ prompt: this.inbox, options });
    void this.pump();
  }

  /** False once the CLI has exited or failed, or `close` was called. */
  get alive(): boolean {
    return !this.ended && !this.hasExited && !this.closing;
  }

  /** Whether a turn is in flight. */
  get busy(): boolean {
    return this.running !== null;
  }

  /** The model the next turn runs on (absent: the SDK's default). */
  get currentModel(): string | undefined {
    return this.pendingModel ? this.pendingModel.model : this.model;
  }

  /** The effort the next turn runs at (null: the model's default). */
  get currentEffort(): EffortLevel | null {
    return this.pendingEffort ? this.pendingEffort.level : this.effort;
  }

  /** The conversation the session was opened to resume, if any. */
  get resumeSessionId(): string | undefined {
    return this.opts.resumeSessionId;
  }

  /**
   * Run one turn: push `prompt` as the next user message (or the messages that open it, with their
   * authors), resolve with the turn's conclusion when its `result` arrives. Rejects as
   * `runClaudeAgent` does (a failed result: its error with the turn's usage; a missing resume:
   * `LostSessionError`), with an AbortError when `turn.signal` stopped it, and at once
   * when a turn is already running or the session is not alive.
   */
  send(prompt: Prompt | { messages: TurnMessage[] }, turn: ClaudeSessionTurn = {}): Promise<RunClaudeAgentResult> {
    if (!this.alive) return Promise.reject(this.failure instanceof Error ? this.failure : new Error("Claude session is not alive"));
    if (this.running) return Promise.reject(new Error("Claude session: a turn is already running"));
    if (turn.signal?.aborted) return Promise.reject(abortError());
    return new Promise<RunClaudeAgentResult>((resolve, reject) => {
      let settled = false;
      let timer: ReturnType<typeof setTimeout> | undefined;
      const onAbort = (): void => {
        const r = this.running;
        if (!r || r !== running) return;
        r.aborted = true;
        if (!r.turn) return; // not pushed yet: `start` sees `aborted` and stops before pushing
        // A stuck CLI cannot be trusted to be between turns: close it rather than leave it half-way.
        timer = setTimeout(() => {
          if (this.running === running) {
            running.settle(running.turn?.failure(abortError()) ?? abortError());
            void this.kill();
          }
        }, this.opts.interruptTimeoutMs ?? 5_000);
        const giveUp = (): void => {
          running.settle(running.turn?.failure(abortError()) ?? abortError());
          void this.kill();
        };
        // A message that arrived mid-turn and that the CLI has not taken into it would run as a turn of its
        // own, and its result be taken for the next `send`'s. So a stop that finds one closes the session.
        // One still being written may land behind the interrupt, where no receipt names it (its sender,
        // `arrivalsHook`, tells the host).
        if ([...running.sending.values()].some((m) => !m.written)) return giveUp();
        this.q.interrupt().then(
          (receipt) => {
            const queued = (receipt?.still_queued ?? []).flatMap((uuid) => running.sending.get(uuid)?.message ?? []);
            if (!queued.length) return;
            giveUp();
            (turn.boundary ?? this.opts.boundary)?.undelivered?.(queued);
          },
          () => this.running === running && giveUp(),
        );
      };
      const running: Running = {
        turn: null,
        opts: turn,
        aborted: false,
        sending: new Map(),
        settle: (err, result) => {
          if (settled) return;
          settled = true;
          if (timer) clearTimeout(timer);
          turn.signal?.removeEventListener("abort", onAbort);
          if (this.running === running) this.running = null;
          if (err !== null && err !== undefined) reject(err);
          else resolve(result!);
        },
      };
      this.running = running;
      turn.signal?.addEventListener("abort", onAbort, { once: true });
      void this.start(running, prompt);
    });
  }

  /** The model of the next turn (undefined: the SDK's default). Applied before the next `send`. */
  setModel(model: string | undefined): void {
    this.pendingModel = { model };
  }

  /** The effort of the next turn (null: the model's default). Applied before the next `send`. */
  setEffort(level: EffortLevel | null): void {
    this.pendingEffort = { level };
  }

  /**
   * Swap the HANDLERS the session's tools reach, from the next call on (a call in flight finishes on the
   * handler it started on). Throws when `bundles` is not the same tool list the session was opened with
   * (`toolsFingerprint`): a running CLI's tool list cannot change.
   */
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  setTools(bundles: ToolBundle<any>[]): void {
    const fp = toolsFingerprint(bundles);
    if (fp !== this.toolsFingerprint) throw new Error("Claude session: setTools with a tool list other than the one the session was opened with");
    this.setHandlers(bundles);
  }

  /**
   * End the input and wait for the CLI to exit; past `timeoutMs` it is killed. A turn in flight rejects.
   * Resolves once the process is gone.
   */
  async close(timeoutMs = 10_000): Promise<ClaudeSessionExit> {
    this.closing = true;
    this.running?.settle(new Error("Claude session closed"));
    this.inbox.close();
    const timedOut = Symbol("timeout");
    let timer: ReturnType<typeof setTimeout> | undefined;
    const first = await Promise.race([this.exited, new Promise<typeof timedOut>((r) => (timer = setTimeout(() => r(timedOut), timeoutMs)))]);
    clearTimeout(timer);
    if (first !== timedOut) return first;
    return this.kill();
  }

  /** Kill the process now. */
  private async kill(): Promise<ClaudeSessionExit> {
    this.closing = true;
    this.inbox.close();
    this.q.close();
    return this.exited;
  }

  private async start(running: Running, prompt: Prompt | { messages: TurnMessage[] }): Promise<void> {
    try {
      if (this.pendingModel) {
        const { model } = this.pendingModel;
        this.pendingModel = null;
        if (model !== this.model) {
          await this.q.setModel(model);
          this.model = model;
        }
      }
      if (this.pendingEffort) {
        const { level } = this.pendingEffort;
        this.pendingEffort = null;
        if (level !== this.effort) {
          await this.q.applyFlagSettings({ effortLevel: level });
          this.effort = level;
        }
      }
    } catch (e) {
      running.settle(e);
      return;
    }
    if (this.running !== running) return; // closed meanwhile
    if (running.aborted) {
      running.settle(abortError());
      return;
    }
    const cb = running.opts;
    const opening = typeof prompt === "object" && "messages" in prompt ? claudeOpening(prompt.messages) : [claudeUserMessage(prompt)];
    running.turn = new ClaudeTurn(
      {
        onToken: cb.onToken,
        onTool: cb.onTool,
        onToolDraft: cb.onToolDraft,
        onSessionId: cb.onSessionId,
        onRateLimit: cb.onRateLimit,
        onCompaction: cb.onCompaction,
        // A stopped turn is not concluded, even when the model had finished as the stop arrived.
        onResult: (info) => {
          if (!running.aborted) cb.onResult?.(info);
        },
      },
      this.model ?? "",
      this.opts.resumeSessionId,
      // The turn's own cost comes from its result (sdk.ts turnCostUsd); the process's previous total is
      // the fallback baseline for a CLI whose results do not state it.
      { costBase: this.costSoFar, quietResults: opening.length - 1 },
    );
    for (const m of opening) void this.inbox.push(m);
  }

  /** Read the CLI's messages for the life of the session, handing each to the turn in flight. */
  private async pump(): Promise<void> {
    let error: unknown = null;
    try {
      for await (const message of this.q) {
        this.opts.onMessage?.(message);
        const sid = (message as { session_id?: string }).session_id;
        if (sid) this.sessionId = sid;
        const total = message.type === "result" ? (message as { total_cost_usd?: unknown }).total_cost_usd : undefined;
        const running = this.running;
        try {
          // Between turns (a late message of an interrupted turn): nobody to tell.
          if (!running?.turn) continue;
          const turn = running.turn;
          try {
            turn.handle(message);
          } catch (e) {
            running.settle(running.aborted ? turn.failure(abortError()) : e);
            continue;
          }
          if (turn.done) running.settle(running.aborted ? turn.failure(abortError()) : null, turn.result());
        } finally {
          if (typeof total === "number") this.costSoFar = total;
        }
      }
    } catch (e) {
      error = e;
    }
    this.ended = true;
    // The process is gone (or going): a turn in flight ends with why.
    const running = this.running;
    if (running) {
      let err: unknown = error ?? new Error(`Claude Code exited${this.stderrTail ? `: ${this.stderrTail.trim().slice(-500)}` : ""}`);
      const resume = this.opts.resumeSessionId;
      if (resume && this.stderrTail.includes(LOST_SESSION_TEXT) && this.stderrTail.includes(resume)) err = new LostSessionError(resume, (err as Error).message);
      if (running.aborted) err = abortError();
      running.settle(running.turn ? running.turn.failure(err) : err);
    }
    if (!this.closing) this.failure = error;
    if (this.pid === null && !this.hasExited) {
      // Never spawned (failed before): nothing to wait for.
      this.hasExited = true;
      this.resolveExited({ code: null, signal: null });
    }
  }

  /** Spawn the CLI as the SDK would, keeping hold of the child to know its pid and when it is gone. */
  private spawn(o: SpawnOptions): SpawnedProcess {
    const child: ChildProcess = spawn(o.command, o.args, { cwd: o.cwd, env: o.env, signal: o.signal, stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
    this.pid = child.pid ?? null;
    child.stderr?.setEncoding("utf8");
    child.stderr?.on("data", (d: string) => {
      this.stderrTail = (this.stderrTail + d).slice(-STDERR_TAIL);
    });
    child.once("exit", (code, signal) => {
      this.hasExited = true;
      this.resolveExited({ code, signal });
    });
    child.once("error", () => {
      if (child.pid === undefined) {
        this.hasExited = true;
        this.resolveExited({ code: null, signal: null });
      }
    });
    return child as unknown as SpawnedProcess;
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private setHandlers(bundles: ToolBundle<any>[]): void {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const next = new Map<string, Map<string, ToolDef<any>>>();
    for (const b of bundles) next.set(b.serverName, new Map((b.tools as ToolDef[]).map((t) => [t.name, t])));
    this.handlers = next;
  }

  /**
   * The session's MCP servers: the tool list as opened, each tool forwarding to the CURRENT handler of its
   * name, through the boundary of the turn in flight.
   */
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private forwardingTools(bundles: ToolBundle<any>[]): ClaudeTools {
    const mcpServers: ClaudeTools["mcpServers"] = {};
    const allowedTools: string[] = [];
    for (const bundle of bundles) {
      const server = bundle.serverName;
      const sdkTools = (bundle.tools as ToolDef[]).map((def) =>
        tool(def.name, def.description, def.inputSchema, async (args, extra) => {
          const current = this.handlers.get(server)?.get(def.name) ?? def;
          const t = this.running?.opts;
          const boundary = t?.boundary ?? this.opts.boundary;
          const recordAs = t?.recordAs ?? this.opts.recordAs;
          const signal = (extra as { signal?: unknown } | undefined)?.signal;
          const res = await runAtBoundary(
            boundary,
            { name: def.name, recordedName: recordAs ? recordAs(server, def.name) : def.name, args, ...(signal instanceof AbortSignal ? { signal } : {}) },
            async () => (await current.handler(args)) as ToolResult,
          );
          // ToolResult is the SDK's `{ content, isError? }`; its declared type carries an index signature.
          return res as unknown as { content: ToolResult["content"]; isError?: boolean; [k: string]: unknown };
        }),
      );
      mcpServers[server] = createSdkMcpServer({ name: server, tools: sdkTools });
      for (const t of bundle.tools as ToolDef[]) allowedTools.push(`mcp__${server}__${t.name}`);
    }
    return { mcpServers, allowedTools };
  }
}
