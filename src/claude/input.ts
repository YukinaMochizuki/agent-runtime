import { randomUUID } from "node:crypto";
import type { HookCallbackMatcher, HookEvent, SDKUserMessage } from "@anthropic-ai/claude-agent-sdk";
import type { ToolBoundary } from "../boundary.ts";
import type { TurnMessage } from "../message.ts";
import type { Prompt, PromptPart } from "../tool.ts";

/**
 * What a host's messages become on Claude Code's streaming input, and when they are written to it.
 * Measured against the real CLI (2.1.354) with a fake API; test/claude-messages.test.ts holds it there.
 *
 * WHO IT IS FROM is the message's fields, never its text:
 *   - `user`: an ordinary user message. While a turn runs, Claude Code puts it in a text block of its own
 *     after the tool results, under "The user sent a new message while you were working".
 *   - `host`: `isSynthetic`, which Claude Code heads "[MESSAGE FROM NON-USER SOURCE - NOT USER INPUT]".
 *     NOT the `origin` field: a `peer`, `channel` or `task-notification` origin is still worded "The user
 *     sent ...".
 *   - both: `client_composed`, or a text that opens with `/` runs as a slash command, in a turn of its own.
 * On a model that takes no mid-conversation system message (Haiku 4.5), Claude Code folds both kinds into
 * the tool result as reminders. That is the CLI's choice, and nothing here can change it.
 *
 * WHEN: from a `PostToolBatch` hook, which fires once per batch of calls, after the last one and before the
 * next model request. A message written there always has a request to go into. One written at any other time
 * can miss the turn's last request, and Claude Code then answers it in a second turn nobody is reading.
 *
 * AN OPENING OF SEVERAL messages: all but the last are sent `shouldQuery: false`, so they wait and go to the
 * model in the same request as the last. Each of those reports an empty `result` of its own
 * (`ClaudeTurn`'s `quietResults`).
 */

/** Prompt parts as Messages API content blocks: an image as a base64 source. */
export function claudeContentBlocks(parts: PromptPart[]): Array<Record<string, unknown>> {
  return parts.map((p) =>
    p.type === "text" ? { type: "text", text: p.text } : { type: "image", source: { type: "base64", media_type: p.mimeType, data: p.data } },
  );
}

/** A prompt as one plain user message. */
export function claudeUserMessage(prompt: Prompt): SDKUserMessage {
  return {
    type: "user",
    message: { role: "user", content: typeof prompt === "string" ? prompt : claudeContentBlocks(prompt) },
    parent_tool_use_id: null,
  } as unknown as SDKUserMessage; // the block shapes are the Messages API's; the SDK types them from its own copy
}

/** A host's message, marked as from its author. */
export function claudeTurnMessage(m: TurnMessage): SDKUserMessage {
  return { ...claudeUserMessage(m.content), client_composed: true, ...(m.author === "host" ? { isSynthetic: true } : { origin: { kind: "human" } }) } as SDKUserMessage;
}

/** The messages that open a turn: one model request, for the last of them. */
export function claudeOpening(messages: TurnMessage[]): SDKUserMessage[] {
  return messages.map((m, i) => ({ ...claudeTurnMessage(m), ...(i < messages.length - 1 ? { shouldQuery: false } : {}) }));
}

/** A push-able async iterable: the CLI's streaming input, open until `close`. */
export class ClaudeInput implements AsyncIterable<SDKUserMessage> {
  private readonly queue: Array<{ message: SDKUserMessage; written: (ok: boolean) => void }> = [];
  private writing: ((ok: boolean) => void) | null = null;
  private wake: (() => void) | null = null;
  private closed = false;

  /**
   * Queue a message. Resolves once the SDK has WRITTEN it to the CLI (it asks for the next one only then),
   * so what is written afterwards, a hook's answer say, reaches the CLI after it. False when the input is
   * closed, or its reader left first: the message went nowhere.
   */
  push(message: SDKUserMessage): Promise<boolean> {
    if (this.closed) return Promise.resolve(false);
    return new Promise<boolean>((written) => {
      this.queue.push({ message, written });
      this.wake?.();
    });
  }

  close(): void {
    this.closed = true;
    this.wake?.();
  }

  /** Close it because its reader is gone (the CLI exited): nobody may wait for a write that will not happen. */
  abandon(): void {
    this.close();
    this.writing?.(false);
    for (const { written } of this.queue.splice(0)) written(false);
  }

  async *[Symbol.asyncIterator](): AsyncIterator<SDKUserMessage> {
    try {
      for (;;) {
        for (let next = this.queue.shift(); next; next = this.queue.shift()) {
          this.writing = next.written;
          yield next.message;
          this.writing = null;
          next.written(true);
        }
        if (this.closed) return;
        await new Promise<void>((r) => (this.wake = r));
        this.wake = null;
      }
    } finally {
      this.abandon();
    }
  }
}

/** The turn a batch of calls belongs to, as `arrivalsHook` needs it. */
export interface ArrivalsTurn {
  boundary: ToolBoundary;
  /** Whether the turn is being stopped: nothing more is sent to it. */
  stopped(): boolean;
  /** The messages on their way to the CLI, by the uuid each was stamped with, and whether each is written. */
  sending?: Map<string, { message: TurnMessage; written: boolean }>;
  /** The latest batch's messages being asked for and sent. A turn waits for it before it ends, so that what a
   *  stop kept back is with the host by then: its process may exit right after. */
  delivering?: Promise<void>;
}

/** Ask the host for what arrived and write it to the input. */
async function deliver(input: ClaudeInput, turn: ArrivalsTurn): Promise<void> {
  let messages: TurnMessage[] = [];
  try {
    messages = (await turn.boundary.arrivals?.()) ?? [];
  } catch {
    // a hiccup in the host's inbox never breaks the turn; it can deliver at the next batch
  }
  for (const message of messages) {
    const uuid = randomUUID();
    const sent = { message, written: false };
    if (!turn.stopped()) {
      turn.sending?.set(uuid, sent);
      sent.written = await input.push({ ...claudeTurnMessage(message), uuid });
    }
    // Checked after the write too: a stop during it ends the CLI (per turn, or `ClaudeSession`'s abort).
    // The CLI takes nothing in before the hook answers, so none of them reached the conversation.
    if (!sent.written || turn.stopped()) return turn.boundary.undelivered?.(messages);
  }
}

/**
 * The hook that asks the host what has arrived and writes it to the input. A host that throws has delivered
 * nothing; the turn goes on. What a stop keeps from being written goes back to the host (`undelivered`).
 *
 * Each message is stamped with a uuid because Claude Code names only those in an interrupt's receipt: without
 * one, a message still in its queue when a resident session's turn is stopped cannot be seen there.
 */
export function arrivalsHook(input: ClaudeInput, current: () => ArrivalsTurn | null): Partial<Record<HookEvent, HookCallbackMatcher[]>> {
  return {
    PostToolBatch: [
      {
        hooks: [
          async (event) => {
            if ((event as { agent_id?: string }).agent_id) return {}; // a subagent's batch, not this conversation's
            const turn = current();
            if (!turn?.boundary.arrivals || turn.stopped()) return {};
            turn.delivering = deliver(input, turn).catch(() => {}); // a host that throws at `undelivered`
            await turn.delivering;
            return {};
          },
        ],
      },
    ],
  };
}
