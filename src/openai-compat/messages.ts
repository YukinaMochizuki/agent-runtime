import type { UserModelMessage } from "ai";
import type { TurnMessage } from "../message.ts";
import { promptParts, type Prompt } from "../tool.ts";

/**
 * What a host's messages become for an OpenAI-compatible endpoint (../message.ts has what they are).
 *
 * A Chat Completions request has no field that says who a user message is really from, and a `system`
 * message in the middle of a conversation is refused by some chat templates. So the DRIVER says it, in a
 * header line of its own above each message, and takes that line away from everybody else: a line of a
 * message's text that reads as one of these headers is written so that it no longer does (`plain`). They
 * share one user message, because two in a row are refused by some templates too.
 *
 * A turn opened by nothing but one message from the user needs no header: it is what a user message is.
 */

/** How the user message carrying what arrived mid-turn opens. Recognised by this, not by position (compaction.ts). */
export const ARRIVALS_PREFIX = "[Messages that arrived while you were working]";
export const USER_HEADER = "[Message from the user]";
export const HOST_HEADER = "[Message NOT from the user]";

export type Parts = Exclude<UserModelMessage["content"], string>;

/** `text` with every line that reads as one of the driver's own (these headers, and those of compaction.ts) written so that it does not. */
export const plain = (text: string): string =>
  text.replace(/^(\s*)\[(?=Messages? (?:from the user|NOT from the user|that arrived while you were working)\]|Images returned by the tool calls above\]|Summary of the earlier conversation, written to save context\.)/gim, "$1[\\");

/**
 * A prompt's parts as content parts; without `vision`, a note where an image was. Their text is escaped even when
 * no header goes above it: a stored list of parts that opens with a header is read as the driver's (compaction.ts).
 */
export function contentParts(prompt: Prompt, vision: boolean): Parts {
  return promptParts(prompt).map((p) =>
    p.type === "text"
      ? { type: "text" as const, text: plain(p.text) }
      : vision
        ? { type: "file" as const, data: p.data, mediaType: p.mimeType }
        : { type: "text" as const, text: `[an image (${p.mimeType}) was attached; this model does not take images, so it was not sent]` },
  );
}

/** A message already in content parts, with its author. */
export interface AuthoredParts {
  author: TurnMessage["author"];
  parts: Parts;
}

/** `messages` under their headers, in order. A message's header and its first text share a part, so nothing can come between them. */
export function headedParts(messages: AuthoredParts[]): Parts {
  return messages.flatMap((m) => {
    const parts = m.parts.map((p) => (p.type === "text" ? { ...p, text: plain(p.text) } : p));
    const header = m.author === "user" ? USER_HEADER : HOST_HEADER;
    const [first, ...rest] = parts;
    return first?.type === "text" ? [{ type: "text" as const, text: `${header}\n${first.text}` }, ...rest] : [{ type: "text" as const, text: header }, ...parts];
  });
}

/** The user message that opens a turn with `messages`. */
export function openingMessage(messages: TurnMessage[], vision: boolean): UserModelMessage {
  const only = messages.length === 1 && messages[0]!.author === "user" ? messages[0]! : null;
  if (only) return { role: "user", content: typeof only.content === "string" ? only.content : contentParts(only.content, vision) };
  return { role: "user", content: headedParts(inParts(messages, vision)) };
}

/** The user message that carries what arrived while the turn ran, after the results of the calls it arrived during. */
export function arrivalsMessage(messages: AuthoredParts[]): UserModelMessage {
  return { role: "user", content: [{ type: "text", text: ARRIVALS_PREFIX }, ...headedParts(messages)] };
}

export const inParts = (messages: TurnMessage[], vision: boolean): AuthoredParts[] => messages.map((m) => ({ author: m.author, parts: contentParts(m.content, vision) }));
