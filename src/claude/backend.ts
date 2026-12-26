import type { AdapterContinueInput, AdapterRunInput, AdapterRunOptions, AdapterRunResult, BackendAdapter } from "../adapter.ts";
import type { ToolBoundary } from "../boundary.ts";
import type { ClaudeSession } from "./live.ts";
import { adaptTools } from "./mcp.ts";
import { runClaudeAgent, type RateLimitReading } from "./sdk.ts";

export interface ClaudeBackendOptions {
  /** The login turns run on (absent: the process's own environment). */
  configDir?: string | null;
  /** A settings file every turn loads as Claude Code's flag settings (`RunClaudeAgentInput.settings`). */
  settings?: string | null;
  /** The model when a run names none (absent: the SDK's default). */
  defaultModel?: string;
  /** What every tool call passes through. */
  boundary?: ToolBoundary;
  /** The name a call is recorded under. Default: the bare tool name. */
  recordAs?: (serverName: string, toolName: string) => string;
  /** Claude Code built-in tools to expose (default none; see `RunClaudeAgentInput.builtinTools`). */
  builtinTools?: string[];
  /** Each `rate_limit_event` of a turn. */
  onRateLimit?: (reading: RateLimitReading) => void;
  /**
   * The system prompt is the TURN's, not the conversation's: it is sent on `continueRun` too and rendered
   * fresh on every request (`systemPromptSnapshot: false`), so a host that edits it mid-conversation is
   * heard from the next turn on. An unchanged prompt sends the same bytes, so the prompt cache holds; a
   * changed one costs the cache once. Default off: a resume keeps the prompt the conversation began with.
   */
  liveSystemPrompt?: boolean;
  /**
   * A resident Claude Code CLI (live.ts) to run the turns on, instead of a new process per turn. A backend
   * with a session serves THAT conversation: `run` only while the session has not started one (opened
   * without `resumeSessionId`, no turn yet), `continueRun` only for the session's own conversation id. Each
   * turn applies the input's model and effort to the session (`setModel`/`setEffort`) and swaps its tool
   * handlers (`setTools`), which throws when the tool LIST differs from the session's. The system prompt
   * cannot change on a running CLI: a turn whose prompt would be sent and differs from the session's throws
   * (a fresh `run`, or any turn under `liveSystemPrompt`). The session's own boundary/login settings are the
   * session's; this backend's `boundary` and `recordAs`, when set, apply per turn. Lifecycle (opening,
   * closing, replacing a session) stays the host's. Without a session nothing changes.
   */
  session?: ClaudeSession;
}

/**
 * The Claude Agent SDK as a BackendAdapter. Tools are in-process SDK MCP servers; there is no subprocess
 * of the host's to start. The conversation id IS the SDK's session_id.
 *
 * Built-in tools are hidden (`tools: []`) unless the host names some, so by default the only callable
 * surface is the host's own tools: that is the safety boundary.
 */
export class ClaudeBackend implements BackendAdapter {
  readonly id: string = "claude-agent-sdk";

  constructor(private readonly opts: ClaudeBackendOptions = {}) {}

  run(input: AdapterRunInput, opts: AdapterRunOptions): Promise<AdapterRunResult> {
    return this.turn(input, opts, undefined);
  }

  continueRun(input: AdapterContinueInput, opts: AdapterRunOptions): Promise<AdapterRunResult> {
    return this.turn(input, opts, input.backendSessionId); // continue in place — no fork
  }

  private async turn(input: AdapterRunInput, opts: AdapterRunOptions, resumeSessionId: string | undefined): Promise<AdapterRunResult> {
    if (this.opts.session) return this.sessionTurn(this.opts.session, input, opts, resumeSessionId);
    const tools = adaptTools(input.tools, { boundary: this.opts.boundary, recordAs: this.opts.recordAs });
    const builtin = this.opts.builtinTools ?? [];
    const r = await runClaudeAgent({
      configDir: this.opts.configDir ?? null,
      ...(this.opts.settings ? { settings: this.opts.settings } : {}),
      prompt: input.prompt,
      ...(input.messages?.length ? { messages: input.messages } : {}),
      ...(this.opts.boundary ? { boundary: this.opts.boundary } : {}),
      // By default the system prompt is the conversation's: a resume keeps the one it started with (Claude
      // Code replays its recorded copy). With `liveSystemPrompt` it is the turn's: see the option.
      ...(this.opts.liveSystemPrompt
        ? input.systemPrompt
          ? { systemPrompt: input.systemPrompt, systemPromptSnapshot: false }
          : {}
        : input.systemPrompt && !resumeSessionId
          ? { systemPrompt: input.systemPrompt }
          : {}),
      // The model is forwarded on a resume too: dropping it there moved a resumed conversation onto the
      // default model from turn two.
      model: input.model ?? this.opts.defaultModel,
      effort: input.effort,
      ...(resumeSessionId ? { resumeSessionId } : {}),
      mcpServers: tools.mcpServers,
      allowedTools: [...tools.allowedTools, ...builtin],
      ...(builtin.length ? { builtinTools: builtin } : {}),
      onToken: opts.onToken,
      onTool: opts.onTool,
      onToolDraft: opts.onToolDraft,
      onSessionId: opts.onSessionId,
      ...(opts.onCompaction ? { onCompaction: opts.onCompaction } : {}),
      ...(opts.onResult ? { onResult: opts.onResult } : {}),
      onRateLimit: this.opts.onRateLimit,
      signal: opts.signal,
    });
    return { text: r.text, backendSessionId: r.sessionId, usage: r.usage };
  }

  /** A turn on the resident CLI (`ClaudeBackendOptions.session`). */
  private async sessionTurn(session: ClaudeSession, input: AdapterRunInput, opts: AdapterRunOptions, resumeSessionId: string | undefined): Promise<AdapterRunResult> {
    const conversation = session.sessionId ?? session.resumeSessionId ?? null;
    if ((resumeSessionId ?? null) !== conversation) {
      throw new Error(
        resumeSessionId
          ? `Claude session serves conversation ${conversation ?? "(a new one)"}, not ${resumeSessionId}`
          : `Claude session already serves conversation ${conversation}; run starts a new one`,
      );
    }
    const sendsPrompt = this.opts.liveSystemPrompt || !resumeSessionId;
    if (sendsPrompt && input.systemPrompt !== undefined && input.systemPrompt !== session.systemPrompt) {
      throw new Error("Claude session: the system prompt differs from the one the session was opened with (it cannot change on a running CLI)");
    }
    session.setTools(input.tools);
    const model = input.model ?? this.opts.defaultModel;
    if (model !== session.currentModel) session.setModel(model);
    const effort = input.effort ?? null;
    if (effort !== session.currentEffort) session.setEffort(effort);
    const r = await session.send(input.messages?.length ? { messages: input.messages } : input.prompt, {
      onToken: opts.onToken,
      onTool: opts.onTool,
      onToolDraft: opts.onToolDraft,
      onSessionId: opts.onSessionId,
      ...(opts.onCompaction ? { onCompaction: opts.onCompaction } : {}),
      ...(opts.onResult ? { onResult: opts.onResult } : {}),
      ...(this.opts.onRateLimit ? { onRateLimit: this.opts.onRateLimit } : {}),
      ...(opts.signal ? { signal: opts.signal } : {}),
      ...(this.opts.boundary ? { boundary: this.opts.boundary } : {}),
      ...(this.opts.recordAs ? { recordAs: this.opts.recordAs } : {}),
    });
    return { text: r.text, backendSessionId: r.sessionId, usage: r.usage };
  }
}
