import type { ModelMessage, ToolModelMessage, ToolResultPart } from "ai";
import { ARRIVALS_PREFIX, HOST_HEADER, plain, USER_HEADER, type Parts } from "./messages.ts";

/**
 * Keeping a conversation inside the model's context window, without throwing away the prompt cache.
 *
 * The two pull against each other. A provider caches the PREFIX of a request, so the cheapest history is
 * one that only ever grows at the end; every rewrite loses the cache from the rewritten point on. Trimming
 * a little every turn (a sliding window) would therefore miss the cache on every request. So history is
 * left alone until it crosses a threshold, then compacted ONCE, by enough to buy a long stretch of
 * append-only turns again, and the compacted version is stored (`ConversationStore.compact`) so the next
 * turn starts from it instead of compacting again.
 *
 * The default compactor works in two stages toward its target, cheapest first:
 *   1. PRUNE: in the older turns, a long tool output becomes a one-line placeholder and an image becomes a
 *      note. What was said and what was called stay; what a tool printed is usually what fills a context.
 *   2. SUMMARIZE, only if pruning was not enough: the older turns become one summary written by the model,
 *      with what the agent was asked in them kept word for word (up to a budget), followed by the recent
 *      turns as they were. The summary is written from the messages BEFORE pruning, or it could only repeat
 *      what the pruned history already says; and it is checked (`summaryProblem`), because the older turns
 *      are gone once it replaces them.
 *
 * It keeps the last few STEPS (an assistant message and the tool results that answer it) exactly as they
 * are (fewer when, with all else that stays, they are over the target: the others are better summarized whole
 * than cut later; and unless even a summary is not enough: then their tool output is pruned too, all but the latest
 * step's), and only ever cuts before an assistant message or a user turn, so a tool call is never separated
 * from its result. Steps, not turns: one turn of an agent at work can hold hundreds of tool calls, and a
 * compactor that only cut between turns would have nothing to cut in exactly the session that needs it.
 * A history that would not even FIT the window (`WINDOW_LIMIT`) fails its turn and every one after it, so for
 * that one a third stage gives up more, in this order (`cutToFit`): the inputs of older calls, the agent's own
 * older prose, its oldest steps whole (with a note that they are missing, and a count in the report), and last
 * the results the agent is about to read. Those go first only when they do not fit beside what always stays.
 *
 * When the cut falls inside a turn, that turn's opening user message is kept word for word after the
 * summary: the request being worked on is the one thing a summary must not paraphrase away.
 */

export interface CompactionOptions {
  /** The model's context window, in tokens. */
  contextWindow: number;
  /** Compact when the estimated context exceeds this fraction of the window. Default 0.75. */
  threshold?: number;
  /** What compaction aims to get under, as a fraction of the window. Default 0.5. */
  target?: number;
  /** Steps at the end kept exactly as they are. Default 8. */
  keepRecentSteps?: number;
  /** Replace the default two-stage compactor. */
  compactor?: Compactor;
  /** The model the summary is written by (default: the turn's own model). */
  summaryModel?: string;
}

export interface CompactionInput {
  messages: ModelMessage[];
  /** The best estimate of the context those messages take, in tokens. */
  usedTokens: number;
  /** What of `usedTokens` is not these messages (the system prompt, the tools), and so stays whatever is cut. */
  overheadTokens?: number;
  contextWindow: number;
  target: number;
  keepRecentSteps: number;
  /** Ask the model for a summary of `messages` (whole steps, as stored). "" when no usable one could be had. */
  summarize: (messages: ModelMessage[]) => Promise<string>;
  /** Told how many steps the new history leaves out that no summary covers, when there are any. */
  onDropped?: (steps: number) => void;
}

/** A new history to continue from, or null to leave it as it is. */
export type Compactor = (input: CompactionInput) => Promise<ModelMessage[] | null>;

/** The opening of the message a summary is carried in: how it is recognised later (a cache breakpoint, a re-summary). */
export const SUMMARY_PREFIX = "[Summary of the earlier conversation, written to save context. The recent turns follow it unchanged.]";

/** Says whose work the summary describes: an agent told of "another" agent's work may redo or undo its own. */
const SUMMARY_CONTINUITY = "It describes your own work earlier in this same conversation; files and systems already reflect that work.";

/** The part of the summary message after which each message the agent was given follows, one part each. */
export const KEPT_MESSAGES_PREFIX = "[Messages you were given in that part, word for word, oldest first; where they were too long, some are cut or left out. The summary above already takes them into account.]";

/** The most that is kept word for word of the messages the agent was given, in tokens, ... */
const KEEP_GIVEN_TOKENS = 20_000;
/** ... and as a fraction of what compaction aims for, so that a small window is not filled by them. */
const KEEP_GIVEN_FRACTION = 0.2;
/** What a summary is taken to need, when there is no earlier one to go by, as a fraction of what compaction aims for. */
const SUMMARY_FRACTION = 0.05;
/** The least a summary must save to be worth asking for, as a fraction of the same: it costs a request as long as what it covers. */
const WORTH_FRACTION = 0.1;

/** Tokens an image is counted as: its base64 length would wildly overstate what a model bills for it. */
const IMAGE_TOKENS = 1_500;
/** A tool output longer than this (in characters) is pruned in the older turns. */
const PRUNE_OVER_CHARS = 400;
/** A tool output, or a text in a call's input, is cut to this many characters for whoever writes the summary. */
const SUMMARY_INPUT_CHARS = 2_000;

/**
 * A rough token count of a text: about four ASCII characters a token, and about one token for every other
 * character. Counting everything at four a character undercounts CJK text three to four times over, which
 * would let a conversation in Chinese overflow before the estimate ever crossed a threshold.
 */
function textTokens(s: string): number {
  let ascii = 0;
  let other = 0;
  for (const ch of s) {
    if (ch.charCodeAt(0) < 128) ascii++;
    else other++;
  }
  return ascii / 4 + other;
}

/** A rough token count for messages (see textTokens), images at a flat rate. */
export function estimateTokens(messages: ModelMessage[]): number {
  let tokens = 0;
  for (const m of messages) {
    if (typeof m.content === "string") {
      tokens += textTokens(m.content);
      continue;
    }
    for (const p of m.content as Array<Record<string, unknown>>) {
      tokens += p.type === "file" || p.type === "image" ? IMAGE_TOKENS : textTokens(JSON.stringify(p));
    }
  }
  return Math.ceil(tokens);
}

/**
 * How the user message carrying a tool's images opens (the loop writes it right after the tool results).
 * It is recognised by this, not by position: a user message after a tool message is ALSO what a new turn
 * looks like when the turn before it was stopped, failed, or repaired after its tool results.
 */
export const TOOL_IMAGES_PREFIX = "[Images returned by the tool calls above]";

export function isToolImages(m: ModelMessage): boolean {
  if (m.role !== "user" || typeof m.content === "string") return false;
  const first = m.content[0];
  return first?.type === "text" && first.text.startsWith(TOOL_IMAGES_PREFIX);
}

/** Whether `m` carries what arrived while a turn ran (messages.ts): part of that turn, not the start of one. */
export function isArrivals(m: ModelMessage): boolean {
  if (m.role !== "user" || typeof m.content === "string") return false;
  const first = m.content[0];
  return first?.type === "text" && first.text === ARRIVALS_PREFIX;
}

/** Whether `m` is the message a compaction left in place of the older turns. */
export function isSummary(m: { role: string; content?: unknown }): boolean {
  if (m.role !== "user") return false;
  const first = Array.isArray(m.content) ? (m.content[0] as { text?: unknown } | undefined)?.text : m.content;
  return typeof first === "string" && first.startsWith(SUMMARY_PREFIX);
}

/** How many characters are missing once `cut`, `length` characters, is taken out: when an earlier cut was made in it, what that one took, not its note. */
function missing(cut: string, length = cut.length): number {
  const note = /\n?\[… (\d+) characters (?:of this result were )?left out[^\n]*…\]\n?/.exec(cut);
  return note ? length - note[0].length + Number(note[1]) : length;
}

/** `text` cut to about `max` characters: its start and its end, and between them how much is missing. */
export function clipMiddle(text: string, max: number): string {
  if (text.length <= max) return text;
  let head = Math.ceil(max * 0.7);
  let tail = text.length - (max - head);
  // Never through a surrogate pair: half of one is not valid text, and some endpoints refuse the request.
  if (/[\uD800-\uDBFF]/.test(text[head - 1] ?? "")) head--;
  if (/[\uDC00-\uDFFF]/.test(text[tail] ?? "")) tail++;
  return `${text.slice(0, head)}\n[… ${missing(text.slice(head, tail))} characters left out …]\n${text.slice(tail)}`;
}

/** Where each turn starts: a user message, unless it carries a tool's images or what arrived mid-turn. */
export function turnStarts(messages: ModelMessage[]): number[] {
  const starts: number[] = [];
  messages.forEach((m, i) => {
    if (m.role === "user" && !isToolImages(m) && !isArrivals(m)) starts.push(i);
  });
  return starts;
}

/**
 * Split into the older part (may be compacted) and the recent part (kept exactly): the recent part starts at
 * the `keepRecentSteps`-th assistant message from the end, or at the start of that step's turn if the turn
 * begins right before it. `opening` is the user message that opened the turn the cut falls inside, when it
 * falls inside one: it is in `older`, and a summary keeps it word for word.
 */
export function splitRecent(messages: ModelMessage[], keepRecentSteps: number): { older: ModelMessage[]; recent: ModelMessage[]; opening: ModelMessage | null } {
  const assistants: number[] = [];
  messages.forEach((m, i) => m.role === "assistant" && assistants.push(i));
  if (assistants.length <= keepRecentSteps) return { older: [], recent: messages, opening: null };
  let cut = assistants[assistants.length - Math.max(1, keepRecentSteps)]!;
  const starts = turnStarts(messages);
  const turn = starts.filter((s) => s < cut).at(-1);
  // The step opens its turn: cut before the turn's user message instead, so nothing is left dangling.
  if (turn !== undefined && turn === cut - 1) cut = turn;
  const opening = turn !== undefined && turn < cut ? messages[turn]! : null;
  return { older: messages.slice(0, cut), recent: messages.slice(cut), opening };
}

/** Stage 1: the older turns with long tool outputs and images replaced by short notes. */
export function prune(older: ModelMessage[]): ModelMessage[] {
  return older.map((m): ModelMessage => {
    if (m.role === "tool") {
      return {
        ...m,
        content: m.content.map((p) => {
          if (p.type !== "tool-result") return p;
          const text = p.output.type === "text" || p.output.type === "error-text" ? p.output.value : JSON.stringify(p.output);
          if (text.length <= PRUNE_OVER_CHARS) return p;
          const note = `[earlier ${p.toolName} output, ${text.length} characters, omitted to save context. Its start: ${text.slice(0, 160).replace(/\s+/g, " ")}…]`;
          const output: ToolResultPart["output"] = p.output.type === "error-text" ? { type: "error-text", value: note } : { type: "text", value: note };
          return { ...p, output };
        }),
      };
    }
    if (m.role === "user" && typeof m.content !== "string") {
      return {
        ...m,
        content: m.content.map((p) => (p.type === "file" || p.type === "image" ? { type: "text" as const, text: IMAGE_NOTE } : p)),
      };
    }
    return m;
  });
}

/** Past this fraction of the window a request is taken not to fit: the rest is for the answer, and for what the estimate misses. */
export const WINDOW_LIMIT = 0.9;
/** The most tokens of one tool result that are kept when it arrives, whatever the window. */
const TOOL_RESULT_TOKENS = 25_000;
/** An input or a prose text is cut to this many characters when a history does not fit. */
const TIGHT_CHARS = 1_000;

/** How large a tool result may be, in tokens, for a model with this window: a quarter of a small one. */
export const toolResultLimit = (contextWindow = Infinity): number => Math.min(TOOL_RESULT_TOKENS, contextWindow / 4);

/** A tool result's text cut to about `max` tokens: its start and its end, and between them what the agent has to know. */
export function clipResult(text: string, max: number): string {
  if (textTokens(text) <= max) return text;
  const chars = [...text];
  const cost = (ch: string) => (ch.charCodeAt(0) < 128 ? 0.25 : 1);
  let head = 0;
  let tail = chars.length;
  for (let left = max * 0.7; head < tail && (left -= cost(chars[head]!)) >= 0; ) head++;
  for (let left = max * 0.3; tail > head && (left -= cost(chars[tail - 1]!)) >= 0; ) tail--;
  return `${chars.slice(0, head).join("")}\n[… ${missing(chars.slice(head, tail).join(""), tail - head)} characters of this result were left out here, because it is too long for your context. If you need them, ask again for less at a time: a narrower query, a filter, a range …]\n${chars.slice(tail).join("")}`;
}

/** The size in tokens of any version of a history, on the scale its measured size gives, so a rough count does not decide on its own. */
export function sizeOf(input: Pick<CompactionInput, "messages" | "usedTokens" | "overheadTokens">): (messages: ModelMessage[]) => number {
  const { usedTokens: used, overheadTokens = 0 } = input;
  const fixed = used > overheadTokens ? overheadTokens : 0;
  const scale = used > 0 ? (used - fixed) / Math.max(1, estimateTokens(input.messages)) : 1;
  return (messages) => fixed + estimateTokens(messages) * scale;
}

/** What an image is in anything written for a summary, or kept beside one. */
const IMAGE_NOTE = "[an earlier image, omitted to save context]";

const textOfOutput = (o: ToolResultPart["output"]): string => (o.type === "text" || o.type === "error-text" ? o.value : JSON.stringify("value" in o ? o.value : o));

/** A call's input as it is, or, when it is longer than `max` characters, an object holding its text cut to that. */
function shortInput(input: unknown, max: number): unknown {
  const before = input && typeof input === "object" && Object.keys(input).length === 1 ? (input as { shortened?: unknown }).shortened : undefined;
  const json = typeof before === "string" ? before : (JSON.stringify(input) ?? "");
  const cut = clipMiddle(json, max);
  return cut === json ? input : { shortened: cut };
}

/**
 * The older turns as the messages a summary is asked about: the same messages, with long tool outputs, inputs
 * and reasoning cut in the middle, and images as notes. Reasoning is cut, not dropped: some endpoints refuse an
 * assistant message that made tool calls without it.
 */
function shortened(messages: ModelMessage[], max = SUMMARY_INPUT_CHARS): ModelMessage[] {
  return messages.map((m): ModelMessage => {
    if (m.role === "tool") {
      return {
        ...m,
        content: m.content.map((p) => (p.type === "tool-result" ? { ...p, output: { type: p.output.type === "error-text" ? ("error-text" as const) : ("text" as const), value: clipMiddle(textOfOutput(p.output), max) } } : p)),
      };
    }
    if (m.role === "assistant" && typeof m.content !== "string") {
      return { ...m, content: m.content.map((p) => (p.type === "tool-call" ? { ...p, input: shortInput(p.input, max) } : p.type === "reasoning" ? { ...p, text: clipMiddle(p.text, max) } : p)) };
    }
    if (m.role === "user" && typeof m.content !== "string") {
      return { ...m, content: m.content.map((p) => (p.type === "text" ? p : { type: "text" as const, text: IMAGE_NOTE })) };
    }
    return m;
  });
}

/**
 * The older turns as a plain-text transcript, for the summary: no tool schemas, no wire format to get right.
 * A call is told in words, not written as one: a transcript full of calls invites the model to write the next.
 */
export function transcriptOf(messages: ModelMessage[], max = SUMMARY_INPUT_CHARS): string {
  const lines: string[] = [];
  for (const m of messages) {
    if (typeof m.content === "string") {
      lines.push(`${m.role.toUpperCase()}: ${m.content}`);
      continue;
    }
    for (const p of m.content as Array<Record<string, unknown>>) {
      if (p.type === "text") lines.push(`${m.role.toUpperCase()}: ${p.text as string}`);
      else if (p.type === "reasoning") continue;
      else if (p.type === "tool-call") lines.push(`ASSISTANT used the tool ${p.toolName as string}, with the input ${clipMiddle(JSON.stringify(p.input) ?? "", max)}`);
      else if (p.type === "tool-result") {
        const out = p.output as ToolResultPart["output"];
        lines.push(`TOOL ${p.toolName as string}${out.type === "error-text" ? " (error)" : ""}: ${clipMiddle(textOfOutput(out), max)}`);
      } else if (p.type === "file" || p.type === "image") lines.push(`${m.role.toUpperCase()}: [an image]`);
    }
  }
  return lines.join("\n");
}

/**
 * The headings a summary is written under, in order. They are also how a summary is told from anything else
 * a model answers with (`summaryProblem`), so a change here changes both.
 */
export const SUMMARY_SECTIONS = [
  ["Goal", "what the user wants, in full"],
  ["Decisions and constraints", "what was decided, by whom and why; what must or must not be done"],
  ["Done", "what you did, and its result"],
  ["Files and references", "paths, ids, commands and values needed to go on, and why each matters"],
  ["Failed or ruled out", "what was tried and did not work, with the exact error"],
  ["Open", "what is unfinished, unanswered or unverified"],
  ["Next step", "what you were about to do"],
] as const;

/** The system prompt of a summary request. */
export const SUMMARY_INSTRUCTIONS =
  "You write the summary that lets an AI agent go on with a long working conversation after its earlier part is removed from its context. " +
  "You do not take part in the conversation and you have no tools.";

/** What ends every summary request. Last on purpose: a request that ends on the conversation gets its next step, not its summary. */
const SUMMARY_REQUEST = [
  "The part of the conversation to summarize ends here. Do not go on with it: do not take the next step, do not answer it, and do not call a tool or write anything in the form of a tool call (to mention such markup, put it in backticks).",
  "",
  "Reply with the summary only, as plain text, under exactly these headings, in this order and in English, each present even when there is nothing to say (write \"none\"):",
  "",
  ...SUMMARY_SECTIONS.map(([title, what]) => `## ${title}\n(${what})`),
  "",
  "You are writing to yourself: the agent reads it INSTEAD of that part, as its own earlier work. Copy paths, ids, commands, numbers and error messages exactly. Say what was verified and what was only assumed. " +
    "If the conversation opens with an earlier summary, update it: keep what still holds, drop what is superseded, add what is new. " +
    "Use short bullets, and stay under about 1,500 words: when it gets long, condense what is finished before what is open.",
].join("\n");

/**
 * The requests to try for a summary of `messages`, best first. The messages themselves show who said what;
 * the transcript is for a model that answered them with a tool call, or an endpoint that refuses tool
 * messages when no tools are declared.
 */
export function summaryRequests(messages: ModelMessage[]): ModelMessage[][] {
  const asked = shortened(messages);
  // Two user messages in a row are refused by some chat templates: the request joins one that is already last.
  const last = asked.at(-1);
  const before = last?.role === "user" ? (typeof last.content === "string" ? textParts([last.content]) : last.content) : null;
  if (before) asked.pop();
  return [
    [...asked, { role: "user", content: before ? [...before, ...textParts([SUMMARY_REQUEST])] : SUMMARY_REQUEST }],
    [{ role: "user", content: `<transcript>\n${transcriptOf(messages)}\n</transcript>\n\n${SUMMARY_REQUEST}` }],
  ];
}

/**
 * Tool-call markup, as models write it when nothing parses it: DeepSeek's, in the spellings seen, anywhere; the
 * common tags at the start of a line, or anywhere with what makes one a call (a JSON body, a `name=`), since prose
 * about code names such things too.
 */
const TOOL_CALL_MARKUP = /<\/?\s*[|｜]+\s*(?:DSML|tool[_▁]call)|^\s*<\/?(?:antml:)?(?:tool_calls?|tool_use|function_calls?|invoke)(?:\s[^>\n]*)?>|<(?:antml:)?(?:tool_calls?|tool_use|function_calls?|invoke)(?:>\s*\{\s*"|\s[^>\n]*\bname=)/im;

/** `text` without what it quotes: fenced blocks and code spans. */
const withoutQuotes = (text: string): string => text.replace(/^[ \t]*```[\s\S]*?^[ \t]*```/gm, "").replace(/(`+)[^`\n]+\1/g, "");

/**
 * Where each heading of a summary is in `text`, or -1. A marked line (`#`, `**`) is one by its first word, as
 * models reword the rest (`## Open questions`); an unmarked one must be the whole title (`Next steps:`). A list
 * item is never one.
 */
const headingsIn = (text: string): Array<{ start: number; end: number }> =>
  SUMMARY_SECTIONS.map(([title]) => {
    const first = title.split(" ")[0]!;
    const m = new RegExp(`^(?:[^\\p{L}\\n-]*#|\\*\\*)[^\\p{L}\\n]*${first}\\b|^[^\\p{L}\\n-]*${title}s?(?=[^\\p{L}\\n]*$|[*_ \\t]*[:(])`, "imu").exec(text);
    return m ? { start: m.index, end: m.index + m[0].length } : { start: -1, end: -1 };
  });

/**
 * Why `text` cannot stand in for the older turns, or null when it can. First of all it must HAVE what a summary
 * has, every heading and a goal under the first: a wrong answer can look like anything, and a line about what
 * comes next is as useless as a tool call. The last heading also shows the text was not cut off. Then it must not
 * hold a tool call as well, before or after; one it quotes is only talked about.
 */
export function summaryProblem(text: string, finishReason?: string): string | null {
  const t = text.trim();
  if (!t) return "the model wrote no text";
  if (finishReason === "length") return "the summary was cut off at the model's output limit";
  const starts = t.slice(0, 80).replace(/\s+/g, " ");
  const at = headingsIn(t);
  if (at.some((h) => h.start < 0)) return `the model did not write a summary; its answer starts: ${starts}`;
  const next = Math.min(...at.slice(1).map((h) => (h.start > at[0]!.start ? h.start : t.length)));
  const goal = t.slice(at[0]!.end, next).replace(`(${SUMMARY_SECTIONS[0][1]})`, "");
  if (!/[\p{L}\p{N}]/u.test(goal.replace(/\bnone\b/i, ""))) return "the model wrote the summary's headings with no goal under them";
  // Quotes count from the first heading on: a fence opened before it holds the whole answer.
  if (TOOL_CALL_MARKUP.test(t.slice(0, at[0]!.start)) || TOOL_CALL_MARKUP.test(withoutQuotes(t.slice(at[0]!.start)))) return "the model wrote a tool call beside the summary";
  return null;
}

/** A message the agent was given, under its author's header. */
interface Given {
  author: "user" | "host";
  text: string;
}

const partTexts = (m: ModelMessage): string[] => (typeof m.content === "string" ? [m.content] : (m.content as Parts).map((p) => (p.type === "text" ? p.text : IMAGE_NOTE)));

/** Messages under their headers (messages.ts), taken apart again: a part that does not open with one goes on with the message before it. */
function underHeaders(parts: string[]): Given[] {
  const out: Given[] = [];
  for (const text of parts) {
    const author = text.startsWith(HOST_HEADER) ? "host" : text.startsWith(USER_HEADER) ? "user" : null;
    if (author) out.push({ author, text });
    else if (out.length) out.at(-1)!.text += `\n${text}`;
  }
  return out;
}

/**
 * The messages a user message carries. One the user alone wrote has no header, and a header in ITS text is the
 * user's own typing, escaped here: a string is always such a message, and so are a list's parts up to the first
 * header. One after that is the driver's: a message that followed was merged in when the conversation was carried
 * to Claude (../convert/messages.ts). (Except in a list stored before headers in it were escaped, which looks the
 * same: a header pasted there takes the user's words for the host's, the less harmful of the two mistakes.)
 */
function givenIn(m: ModelMessage): Given[] {
  if (m.role !== "user" || isToolImages(m)) return [];
  const { own, late } = splitOpening(m);
  const parts = partTexts(own);
  if (isArrivals(m)) return underHeaders(parts.slice(1));
  const at = typeof own.content === "string" ? -1 : parts.findIndex((t) => t.startsWith(HOST_HEADER) || t.startsWith(USER_HEADER));
  const theirs = at < 0 ? parts : parts.slice(0, at);
  return [...(theirs.length ? [{ author: "user" as const, text: `${USER_HEADER}\n${plain(theirs.join("\n"))}` }] : []), ...(at < 0 ? [] : underHeaders(parts.slice(at))), ...late];
}

/** A message that opened a turn, without what a compaction put after it (`summarized`), and that apart. */
function splitOpening(opening: ModelMessage): { own: ModelMessage; late: Given[] } {
  const at = typeof opening.content === "string" ? -1 : partTexts(opening).indexOf(ARRIVALS_PREFIX);
  if (at < 1) return { own: opening, late: [] };
  return { own: { role: "user", content: (opening.content as Parts).slice(0, at) }, late: underHeaders(partTexts(opening).slice(at + 1)) };
}

/** What of `given` fits in `budget` tokens, in its own order: the user's own words first, the newest first; the one that crosses it is cut. */
function withinBudget<T extends Given>(given: T[], budget: number): T[] {
  const kept = new Map<T, T>();
  let left = budget;
  for (const g of [...given.filter((x) => x.author === "user").reverse(), ...given.filter((x) => x.author === "host").reverse()]) {
    const tokens = textTokens(g.text);
    if (tokens <= left) kept.set(g, g);
    else if (left >= 100) kept.set(g, { ...g, text: clipMiddle(g.text, Math.floor((g.text.length * left) / tokens)) });
    left -= tokens;
    if (left <= 0) break;
  }
  return given.flatMap((g) => kept.get(g) ?? []);
}

const textParts = (texts: string[]): Parts => texts.map((text) => ({ type: "text" as const, text }));

/**
 * What replaces `older`: the summary with the messages the agent was given earlier, then the message that opened
 * the turn being worked on, with what arrived later in that turn after it. In that order, because a correction
 * read before the request it corrects would read as overruled by it.
 */
function summarized(older: ModelMessage[], turnOpening: ModelMessage | null, summary: string, budget: number): ModelMessage[] {
  // An earlier summary with the request merged into it (a conversation carried to Claude and back) is replaced
  // like any summary: the request is one of the messages kept from it.
  const opening = turnOpening && turnOpening === older[0] && isSummary(turnOpening) ? null : turnOpening;
  const turnAt = opening ? older.lastIndexOf(opening) : older.length;
  // Apart from the request itself, what an earlier compaction put after it counts again: the budget is for all
  // that is kept, not for what each compaction adds.
  const split = opening ? splitOpening(opening) : null;
  const given = older.flatMap((m, i) => {
    // Only the first message can be an earlier summary: anywhere else its opening line is somebody's words.
    const those = i === turnAt ? split!.late : i === 0 && isSummary(m) ? underHeaders(partTexts(m).slice(1).filter((t) => t !== ARRIVALS_PREFIX)) : givenIn(m);
    return those.map((g) => ({ ...g, late: i >= turnAt }));
  });
  const kept = withinBudget(given, budget);
  const before = kept.filter((g) => !g.late).map((g) => g.text);
  const after = kept.filter((g) => g.late).map((g) => g.text);
  const text = `${SUMMARY_PREFIX}\n${SUMMARY_CONTINUITY}\n\n${plain(summary)}`;
  const head: ModelMessage = { role: "user", content: before.length ? textParts([text, KEPT_MESSAGES_PREFIX, ...before]) : text };
  if (!split) return [head];
  // Pruned, so an image it carried does not come back at full weight.
  const [open] = prune([split.own]);
  if (!after.length) return [head, open!];
  // A string is always the user's; as a part it has to say so, or a header they typed would read as the driver's.
  const own: Parts = typeof open!.content === "string" ? textParts([plain(open!.content)]) : (open!.content as Parts);
  return [head, { role: "user", content: [...own, ...textParts([ARRIVALS_PREFIX, ...after])] }];
}

/**
 * The default: prune the older steps; if that is not enough, summarize them; if even that is not enough
 * (a few huge steps, all recent), prune the tool output of every step but the latest as a last resort.
 * A summary that cannot be had (`summarize` answered "") leaves the pruned history, and `cutToFit` sees to it
 * that whatever is left fits the window.
 */
export const defaultCompactor: Compactor = async (input) => {
  const goal = input.contextWindow * input.target;
  const limit = input.contextWindow * WINDOW_LIMIT;
  const size = sizeOf(input);
  const fits = (ms: ModelMessage[]) => size(ms) <= goal;
  const messages = fits(input.messages) ? input.messages : latestInItsShare(input.messages, size, goal, limit);
  const { older, recent } = splitRecent(messages, input.keepRecentSteps);
  let next: ModelMessage[] = messages;
  if (older.length) next = [...prune(older), ...recent];
  if (!fits(next)) {
    // An earlier summary is updated, so the new one is taken to be as long: replacing it saves nothing.
    const first = messages[0]!;
    const earlier = isSummary(first) ? size([{ role: "user", content: partTexts(first)[0]! }]) - size([]) : 0;
    const room = Math.max(goal * SUMMARY_FRACTION, earlier); // it may grow
    // How large the history would be with a summary (the request and all else that stays included), and how large
    // without the tool output that can still be pruned.
    const withSummary = (keep: number) => {
      const { older, recent, opening } = splitRecent(messages, keep);
      const all = [...summarized(older, opening, "", givenBudget(goal)), ...recent];
      return { whole: size(all) + (earlier || room), pruned: size(pruneAllButLastStep(all)) + room };
    };
    const mostWithin = (aim: number) => {
      let keep = Math.max(1, input.keepRecentSteps);
      while (keep > 1 && withSummary(keep).pruned > aim) keep >>= 1;
      return keep;
    };
    // The target decides, unless it leaves less than half of the steps to keep: a large request does not cost them all.
    let keep = mostWithin(goal);
    if (keep < input.keepRecentSteps >> 1) keep = mostWithin(withRoom(withSummary(1).pruned, goal, limit));
    const split = splitRecent(messages, keep);
    // Where tool output fills the window, pruning it does nearly all a summary would, and a summary of the few
    // words between would be paid for again at every compaction: they wait until there are more of them. Not when
    // the summary alone is enough, and so saves the recent output from being pruned.
    const pruned = size(pruneAllButLastStep(messages));
    const { whole, pruned: least } = withSummary(keep);
    const worth = whole <= goal || pruned > limit || pruned - least >= goal * WORTH_FRACTION;
    const summary = split.older.length && worth ? (await input.summarize(split.older)).trim() : "";
    if (summary) next = [...summarized(split.older, split.opening, summary, givenBudget(goal)), ...split.recent];
  }
  if (!fits(next)) next = pruneAllButLastStep(next);
  next = cutToFit(next, input.keepRecentSteps, size, goal, limit, input.onDropped);
  return JSON.stringify(next) === JSON.stringify(input.messages) ? null : next;
};

/** How large a history may stay when the least it can be is `least`: `goal`, or half way from there to the limit when that is more, so that both what is kept and the next steps have some room. */
const withRoom = (least: number, goal: number, limit: number): number => Math.max(goal, least + Math.max(0, limit - least) / 2);

const givenBudget = (goal: number): number => Math.min(KEEP_GIVEN_TOKENS, goal * KEEP_GIVEN_FRACTION);

/** Stands where steps were dropped with no summary of them. */
export const GAP_NOTE =
  "A part of your earlier work is missing here: it did not fit your context, and no summary covers it. " +
  "Do not guess what was done in it. Check files and systems before you rely on it or do it again.";

/**
 * `messages`, when they are over `limit` (what the window takes), with more given up. Once it has to cut, it cuts
 * down to `goal`, or the next step would be over again: the inputs, then the prose, then whole steps, of all but
 * the last `keepRecentSteps`; when even that would not reach it, of all but half as many, and so on down to one.
 * Steps are only dropped where dropping them is enough.
 */
function cutToFit(messages: ModelMessage[], keepRecentSteps: number, size: (messages: ModelMessage[]) => number, goal: number, limit: number, onDropped?: (steps: number) => void): ModelMessage[] {
  if (size(messages) <= limit) return messages;
  let next = messages;
  for (let keep = Math.max(1, keepRecentSteps); ; keep = keep >> 1) {
    const { older, recent } = splitRecent(next, keep);
    const inputs = older.map((m) => tightened(m, "tool-call"));
    const prose = inputs.map((m) => tightened(m, "text"));
    const cut = [inputs, prose].map((o) => [...o, ...recent]).find((ms) => size(ms) <= goal);
    if (cut) return cut;
    const dropping = droppingOldest(prose, recent, givenBudget(goal));
    const least = size(dropping.at(-1)!.messages());
    if (keep > 1 && least > goal) {
      next = [...prose, ...recent];
      continue;
    }
    const aim = least <= goal ? goal : withRoom(least, goal, limit);
    let lo = 0;
    let hi = dropping.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (size(dropping[mid]!.messages()) <= aim) hi = mid;
      else lo = mid + 1;
    }
    if (dropping[lo]!.steps) onDropped?.(dropping[lo]!.steps);
    return returnedWithin(dropping[lo]!.messages(), (ms) => size(ms) <= limit);
  }
}

/**
 * `messages`, with what the latest step returned cut when it does not fit beside what always stays (the current
 * request, an earlier summary, what the agent was given): dropping every older step would not save it. It gets
 * half of the room there is then, or up to `goal`, and the older steps have the rest.
 */
function latestInItsShare(messages: ModelMessage[], size: (messages: ModelMessage[]) => number, goal: number, limit: number): ModelMessage[] {
  const { older, recent } = splitRecent(messages, 1);
  const least = older.length ? droppingOldest(older, recent, givenBudget(goal)).at(-1)!.messages() : messages;
  if (size(messages) <= limit || size(least) <= limit) return messages;
  const share = withRoom(size(returnedWithin(least, () => false)), goal, limit);
  const cut = returnedWithin(least, (ms) => size(ms) <= share);
  const after = messages.length - 1 - messages.findLastIndex((m) => m.role === "assistant");
  return [...messages.slice(0, messages.length - after), ...cut.slice(cut.length - after)];
}

/** `messages` with what the latest step returned cut until `fits`: its results, all to one size, then its images, the first ones first. */
function returnedWithin(messages: ModelMessage[], fits: (messages: ModelMessage[]) => boolean): ModelMessage[] {
  const last = messages.findLastIndex((m) => m.role === "assistant");
  let next = messages;
  for (let max = TOOL_RESULT_TOKENS; !fits(next) && max >= 100; max *= 0.9) {
    next = next.map((m, i) => (i > last && m.role === "tool" ? clippedResults(m, max) : m));
  }
  for (;;) {
    const at = next.findIndex((m, i) => i > last && isToolImages(m) && (m.content as Parts).some((p) => p.type !== "text"));
    if (at < 0 || fits(next)) return next;
    const parts = next[at]!.content as Parts;
    const first = parts.findIndex((p) => p.type !== "text");
    next = next.with(at, { role: "user", content: parts.with(first, { type: "text", text: "[an image left out: too many for your context. Ask for fewer at a time to see it]" }) });
  }
}

/** An assistant message with its calls' inputs, or what it wrote and thought, cut to `TIGHT_CHARS` each. */
function tightened(m: ModelMessage, what: "tool-call" | "text"): ModelMessage {
  if (m.role !== "assistant") return m;
  if (typeof m.content === "string") return what === "text" ? { ...m, content: clipMiddle(m.content, TIGHT_CHARS) } : m;
  return {
    ...m,
    content: m.content.map((p) => {
      if (what === "tool-call") return p.type === "tool-call" ? { ...p, input: shortInput(p.input, TIGHT_CHARS) } : p;
      return p.type === "text" || p.type === "reasoning" ? { ...p, text: clipMiddle(p.text, TIGHT_CHARS) } : p;
    }),
  };
}

function clippedResults(m: ToolModelMessage, max: number): ToolModelMessage {
  return {
    ...m,
    content: m.content.map((p) => {
      if (p.type !== "tool-result") return p;
      const text = textOfOutput(p.output);
      const cut = clipResult(text, max);
      return cut === text ? p : { ...p, output: { type: p.output.type === "error-text" ? ("error-text" as const) : ("text" as const), value: cut } };
    }),
  };
}

/**
 * `older` and `recent` with none, then more and more, of the oldest steps dropped. An earlier summary, what the
 * agent was given (within `budget`) and the current request stay, and a note says a part is missing.
 */
function droppingOldest(older: ModelMessage[], recent: ModelMessage[], budget: number): Array<{ steps: number; messages: () => ModelMessage[] }> {
  const starts = new Set(turnStarts(older));
  const first = older[0];
  const before = first && isSummary(first) ? partTexts(first)[0]!.slice(SUMMARY_PREFIX.length).replace(SUMMARY_CONTINUITY, "").replace(GAP_NOTE, "").trim() : "";
  const text = before ? `${before}\n\n${GAP_NOTE}` : GAP_NOTE;
  const out = [{ steps: 0, messages: () => [...older, ...recent] }];
  let steps = 0;
  let turn: number | undefined;
  for (let cut = 1; cut <= older.length; cut++) {
    if (starts.has(cut - 1)) turn = cut - 1;
    if (older[cut - 1]!.role === "assistant") steps++;
    // Between steps or turns, as in `splitRecent`: never right after the message that opens a turn.
    const between = cut === older.length || starts.has(cut) || (older[cut]!.role === "assistant" && !starts.has(cut - 1));
    if (!steps || !between) continue;
    const inside = cut < older.length ? !starts.has(cut) : recent[0]?.role === "assistant";
    const opening = inside && turn !== undefined ? older[turn]! : null;
    out.push({ steps, messages: () => [...summarized(older.slice(0, cut), opening, text, budget), ...older.slice(cut), ...recent] });
  }
  return out;
}

/** Prune everything before the latest assistant message: the latest step is what the agent is acting on. */
export function pruneAllButLastStep(messages: ModelMessage[]): ModelMessage[] {
  let last = -1;
  messages.forEach((m, i) => m.role === "assistant" && (last = i));
  return last <= 0 ? messages : [...prune(messages.slice(0, last)), ...messages.slice(last)];
}
