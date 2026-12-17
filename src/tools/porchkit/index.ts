import { z, type ZodRawShape } from "zod";
import { err, ok, type ToolBundle, type ToolContent, type ToolDef, type ToolResult } from "../../tool.ts";
import { Porchkit, PorchkitError, type CallOptions, type FetchStatus, type Probe, type ReadAnswer, type ReadRequest, type SheetAnswer, type SheetRequest } from "./client.ts";
import { emptyRead, readContent, renderRead } from "./read.ts";
import { describe, describeRead, describeSong, parseTime, probeText, SHEET_DESCRIPTION, sheetPlan, sheetSchema, songResult, subsText, wordingOf, type PorchkitWording, type SheetArgs, type SheetPlan } from "./text.ts";

/**
 * Looking tools through porchkit (`agent-runtime/tools/porchkit`): what a link says and what a video shows, shared by
 * every host. Like the web tools they are stateless external calls: the host passes in its configuration (porchkit's
 * URL and its token, the priority of its runs, which tools) and decides which runs get them. This module reads no
 * environment and keeps no state.
 *
 *   read_link(url, comments?, offset?, video?)   any link through porchkit's `/read`: a post (with its images AS
 *                                                IMAGES, its videos' details, transcript, poster and sheet), a page
 *                                                as markdown, raw text, an account (read.ts); an answer with nothing
 *                                                in it (a JavaScript shell) is an error, never a page
 *   video_probe(url)                             what a video is, as a few lines
 *   video_subs(url, lang?, from?, to?)           its subtitles as `[mm:ss] line` text, in pages
 *   video_sheet(url, every|count|scene, from?, to?, grid?, source?)
 *                                                contact sheets as images (fetched with the token, never shown as
 *                                                URLs); a 409 `needs_file` is waited for (`sheetWaitMs`) once
 *   video_song(url, at?)                         the song it plays (Shazam)
 *
 * PRIORITY (`priority`). "interactive" (the default): somebody waits on the answer, and requests go as they are.
 * "background": a run nobody watches; requests carry `wait` (`backgroundWaitSec`, porchkit's queue for its site's
 * budget) and, on `/read` and `/media/probe`, `speculative` (a slot only while the site's budget is at most half
 * used), so background work never takes what people need.
 *
 * WHAT A HOST CAN ADD, without forking a tool:
 *   - `join`: its own way to get an answer (a read or probe it started earlier and can join, single-flight); given
 *     the request the tool would send, it answers in its place.
 *   - `onAnswer`: told of each answer read_link and video_probe hand the model (what a turn used).
 *   - `signal`: read_link's call's abort signal (a read the host gives up on, a framework read with a deadline, say,
 *     aborts porchkit's requests).
 *   - `readOnNote` / `retryHint` / `wording`: its own sentences (where the whole page can go, another way in when a
 *     link cannot be read anonymously, whose token and connection it is).
 *   - `video.<tool>.sources`: OTHER SOURCES for a video tool besides `url`. Each names an argument (a file of the
 *     host's, say); a call gives exactly one of `url` and the sources, the tool checks the arguments it shares (a
 *     sheet's spacing, a song's `at`) and hands a source's call to the host's handler. This is also where a source
 *     porchkit itself may come to read (a stored copy of a video) goes, as one more source, when it exists.
 *   - `video.<tool>.description` / `oneOf`: the description, and the refusal when not exactly one source is given.
 *
 * What goes back to the model is capped: a subtitle page at `SUBS_MAX_CHARS`, a read's images at `maxReadImages`, a
 * description at `DESCRIPTION_MAX_CHARS`; porchkit's own page cut (with `offset` to read on) bounds a page.
 */

export * from "./client.ts";
export * from "./text.ts";
export * from "./read.ts";

export type PorchkitToolName = "read_link" | "video_probe" | "video_subs" | "video_sheet" | "video_song";
export const PORCHKIT_TOOLS: readonly PorchkitToolName[] = ["read_link", "video_probe", "video_subs", "video_sheet", "video_song"];

export type Priority = "interactive" | "background";
/** How long a background request may wait for its site's budget, by default (porchkit takes 0 to 300). */
export const BACKGROUND_WAIT_SEC = 120;
/** How long video_sheet waits for a download porchkit started for it before saying to ask again, by default. */
export const SHEET_WAIT_MS = 60_000;

/** Another source for a video tool (`VideoToolOptions.sources`). */
export interface VideoSource {
  /** The argument that names it (e.g. "path"); a call gives exactly one of `url` and the sources' args. */
  arg: string;
  /** Its argument's schema (optional, as `url` is then), placed after `url`. */
  schema: ZodRawShape;
  /** Arguments only it takes, placed after the tool's own. */
  extra?: ZodRawShape;
  /**
   * The call, once the shared checks passed: `checked` is what the tool parsed of its shared arguments (video_sheet:
   * its `SheetPlan`; video_song: `{ at }`; video_probe / video_subs: `{}`).
   */
  handle(args: Record<string, unknown>, checked: Record<string, unknown>): Promise<ToolResult>;
}

export interface VideoToolOptions {
  description?: string;
  sources?: VideoSource[];
  /** The refusal when a call gives none or more than one of `url` and the sources. */
  oneOf?: string;
}

export interface PorchkitToolsConfig {
  /** porchkit's base URL and the caller's token there (or `client`). */
  url?: string;
  token?: string;
  /** A client the host already has (its own subclass, a fake fetch); `url` / `token` are then not needed. */
  client?: Porchkit;
  /** How long one call may take (default 120 s; a background wait adds to it). */
  timeoutMs?: number;
  /** Default "interactive". */
  priority?: Priority;
  /** With "background": how long each request may wait for its site's budget (default `BACKGROUND_WAIT_SEC`). */
  backgroundWaitSec?: number;
  /** Which tools (default all of `PORCHKIT_TOOLS`); a tool left out is not in the bundle. */
  tools?: readonly PorchkitToolName[];
  /** The bundle's server name (the `mcp__<name>__…` prefix on Claude). Default `porchkit`. */
  serverName?: string;
  wording?: Partial<PorchkitWording>;
  /** Images one read_link returns at most (default `MAX_READ_IMAGES`). */
  maxReadImages?: number;
  /** read_link: said after a cut page's read-on line. */
  readOnNote?: string;
  /** read_link: another way in, said after the errors it may get past (`describeRead`'s `retryHint`). */
  retryHint?: string;
  sheetWaitMs?: number;
  /** Answer a request in porchkit's place (a host's single-flight join of work it started). */
  join?: {
    read?: (req: ReadRequest, signal?: AbortSignal) => Promise<ReadAnswer>;
    probe?: (url: string, opts: CallOptions) => Promise<Probe>;
  };
  /** Told of each answer read_link (`via: "read"`) and video_probe (`via: "probe"`) hand the model. */
  onAnswer?: (a: { via: "read" | "probe"; url: string; answer: ReadAnswer | Probe }) => void;
  /** read_link: the current call's abort signal, asked at each call (its read and the images it fetches stop with it). */
  signal?: () => AbortSignal | undefined;
  /** Per video tool: description, other sources, the one-of refusal. */
  video?: Partial<Record<"video_probe" | "video_subs" | "video_sheet" | "video_song", VideoToolOptions>>;
}

/** A link: http(s) only (anything else is refused before porchkit sees it). */
export const linkSchema = (what: string) =>
  z
    .string()
    .min(1)
    .regex(/^https?:\/\/\S+$/i, "an http(s) link")
    .describe(what);

const mb = (n: number) => `${(n / 1e6).toFixed(1)} MB`;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Wait (up to `ms`) for porchkit's download `key` to end. */
async function awaitFetch(porch: Porchkit, key: string, ms: number, everyMs = 2_000): Promise<FetchStatus | undefined> {
  const end = Date.now() + ms;
  let st: FetchStatus | undefined;
  for (;;) {
    try {
      st = await porch.fetchStatus(key);
    } catch {
      return st;
    }
    if (st.state === "done" || st.state === "failed" || Date.now() + everyMs > end) return st;
    await sleep(everyMs);
  }
}

/**
 * video_sheet of a link: porchkit's sheets, fetched with the token and handed over as images with the index. A 409
 * `needs_file` (the download it needs has started) is waited for up to `waitMs`, then tried once more; still not
 * there, the model is told to ask again shortly, and what it can do meanwhile.
 */
export async function urlSheet(porch: Porchkit, req: SheetRequest, waitMs: number, opts: CallOptions = {}, wording?: Partial<PorchkitWording>): Promise<ToolResult> {
  const say = (e: unknown) => describe(e, wording);
  let ans: SheetAnswer;
  try {
    ans = await porch.sheet(req, opts);
  } catch (e) {
    if (!(e instanceof PorchkitError && e.code === "needs_file")) return err(say(e));
    const started = e.body.fetch as FetchStatus | undefined;
    const st = started?.key ? await awaitFetch(porch, started.key, waitMs) : undefined;
    if (st?.state === "failed") return err(`The video had to be downloaded for that sheet, and the download failed. ${say(new PorchkitError(0, st.error?.error ?? "failed", st.error?.detail ?? "", (st.error ?? {}) as Record<string, unknown>, st.error?.retry_after))}`);
    if (st?.state !== "done") {
      const progress = st?.bytes ? `${mb(st.bytes)}${st.total ? ` of ${mb(st.total)}` : ""} so far` : "just started";
      return ok(
        `No sheets yet: the video has to be downloaded for that sheet, and its download is under way on the media service (${progress}). Call video_sheet again with the same arguments in a minute or two. Meanwhile video_probe and video_subs work, and source: "storyboard" gives a quick low-resolution sheet where the site has previews.`,
      );
    }
    try {
      ans = await porch.sheet(req, opts);
    } catch (e2) {
      return err(say(e2));
    }
  }
  let images: Uint8Array[];
  try {
    images = await Promise.all(ans.sheets.map((s) => porch.sheetImage(s.url, opts.signal)));
  } catch (e) {
    return err(`The sheets were made but could not be read back: ${say(e)}`);
  }
  const later = ans.source === "storyboard" && ans.fetch ? `\n(These are from the site's low-resolution previews; the video is downloading, so in a few minutes video_sheet with source: "file" gives sharp frames.)` : "";
  const content: ToolContent[] = [
    { type: "text", text: `${ans.index.trimEnd()}\n${images.length} sheet(s), in order:${later}` },
    ...images.map((b) => ({ type: "image" as const, data: Buffer.from(b).toString("base64"), mimeType: "image/jpeg" })),
  ];
  return { content };
}

/** The porchkit client a configuration names. */
export function porchkitClient(cfg: PorchkitToolsConfig): Porchkit {
  if (cfg.client) return cfg.client;
  if (!cfg.url || !cfg.token) throw new Error("porchkitTools: give `client`, or `url` and `token`");
  return new Porchkit({ url: cfg.url.replace(/\/+$/, ""), token: cfg.token, ...(cfg.timeoutMs ? { timeoutMs: cfg.timeoutMs } : {}) });
}

type Args = Record<string, unknown>;

/**
 * The sources a video tool's call names: exactly one of `url` and the host's, or the refusal. `sourceless`: the tool
 * has no other source, so `url` is required by its schema and not checked here (as a plain url tool).
 */
function pickSource(a: Args, opts: VideoToolOptions | undefined, fallback: string): { source: VideoSource | null } | { error: string } {
  const sources = opts?.sources ?? [];
  const named = [...(a.url !== undefined ? [null] : []), ...sources.filter((s) => a[s.arg] !== undefined)];
  if (named.length !== 1) return { error: opts?.oneOf ?? fallback };
  return { source: named[0]! };
}

const sourceArgs = (opts: VideoToolOptions | undefined): ZodRawShape => Object.assign({}, ...(opts?.sources ?? []).map((s) => s.schema));
const sourceExtras = (opts: VideoToolOptions | undefined): ZodRawShape => Object.assign({}, ...(opts?.sources ?? []).map((s) => s.extra ?? {}));
const oneOfDefault = (opts: VideoToolOptions | undefined) => {
  const args = ["url", ...(opts?.sources ?? []).map((s) => s.arg)];
  return args.length === 1 ? `Give the video's url.` : `Give exactly one of ${args.slice(0, -1).join(", ")} or ${args.at(-1)}.`;
};

/** The looking tools for a run, as one bundle (only those in `tools`). */
export function porchkitTools(cfg: PorchkitToolsConfig): ToolBundle {
  const porch = porchkitClient(cfg);
  const w = wordingOf(cfg.wording);
  const background = cfg.priority === "background";
  const wait = background ? (cfg.backgroundWaitSec ?? BACKGROUND_WAIT_SEC) : undefined;
  /** The priority fields of a call. */
  const callOpts = (speculative: boolean): CallOptions => ({ ...(background && speculative ? { speculative: true } : {}), ...(wait !== undefined ? { wait } : {}) });
  const want = new Set(cfg.tools ?? PORCHKIT_TOOLS);
  const v = cfg.video ?? {};
  const tools: ToolDef[] = [];

  if (want.has("read_link")) {
    const readLink: ToolDef<{ url: string; comments?: number; offset?: number; video?: "auto" | "summary" }> = {
      name: "read_link",
      description:
        `Read any http(s) link through ${w.relay}: a social post (X, Threads, Instagram, Facebook, Reddit, Bluesky…) comes whole, with its images shown to you, each video's details, transcript, poster and contact sheet, and the post it quotes; an article or any other page comes as markdown; JSON and plain text as they are. ` +
        "A long page is cut: the answer says the `offset` to read on from (free). `comments`: for a post, how many replies to include (default 0, at most 50). `video`: for a post, \"auto\" (default: details, transcript and frames of short videos), or \"summary\" (only what the post's own data says).",
      inputSchema: {
        url: linkSchema("The link, as it was sent"),
        comments: z.number().int().min(0).max(50).optional().describe("Posts: how many replies to include (0 to 50; default 0)"),
        offset: z.number().int().min(0).optional().describe("Pages and raw text: the character to start from, as a cut answer says"),
        video: z.enum(["auto", "summary"]).optional().describe('Posts: "auto" (default) or "summary"'),
      },
      async handler(a): Promise<ToolResult> {
        const o = callOpts(true);
        const signal = cfg.signal?.();
        const req: ReadRequest = {
          url: a.url,
          ...(a.comments ? { comments: a.comments } : {}),
          ...(a.offset ? { offset: a.offset } : {}),
          ...(a.video ? { video: a.video } : {}),
          ...(o.speculative ? { speculative: true } : {}),
          ...(o.wait !== undefined ? { wait: o.wait } : {}),
        };
        const say = (e: unknown) => describeRead(e, { wording: w, ...(cfg.retryHint ? { retryHint: cfg.retryHint } : {}) });
        let answer: ReadAnswer;
        try {
          answer = cfg.join?.read ? await cfg.join.read(req, signal) : await porch.read(req, signal);
        } catch (e) {
          return err(say(e));
        }
        if (!answer || !["post", "page", "raw", "account"].includes(answer.kind)) return err("The media service answered with something it should not have (no kind of answer read_link knows); nothing to show.");
        const empty = emptyRead(answer);
        if (empty) return err(say(empty));
        const content = await readContent(
          porch,
          renderRead(answer, { ...(cfg.readOnNote ? { readOnNote: cfg.readOnNote } : {}), ...(cfg.maxReadImages ? { maxImages: cfg.maxReadImages } : {}), ...(w.trackNote !== undefined ? { trackNote: w.trackNote } : {}) }),
          signal,
          w,
        );
        // Used: it goes into the turn now, unless whoever called has given up on it.
        if (!signal?.aborted) cfg.onAnswer?.({ via: "read", url: a.url, answer });
        return { content };
      },
    };
    tools.push(readLink);
  }

  if (want.has("video_probe")) {
    const o = v.video_probe;
    const plain = !o?.sources?.length;
    const probe: ToolDef<Args> = {
      name: "video_probe",
      description:
        o?.description ??
        "What a video link is, without downloading it: title, uploader, date, length, resolution, chapters, which subtitles and automatic captions exist. Fast, and cached: use it first on any video link (YouTube, X, Instagram, TikTok, Vimeo, Bilibili, short links…).",
      inputSchema: { url: plain ? linkSchema("The video's link, as it was sent") : linkSchema("The video's link, as it was sent").optional(), ...sourceArgs(o), ...sourceExtras(o) },
      async handler(a) {
        if (!plain) {
          const s = pickSource(a, o, oneOfDefault(o));
          if ("error" in s) return err(s.error);
          if (s.source) return s.source.handle(a, {});
        }
        const url = a.url as string;
        try {
          const co = callOpts(true);
          const p = cfg.join?.probe ? await cfg.join.probe(url, co) : await porch.probe(url, co);
          cfg.onAnswer?.({ via: "probe", url, answer: p });
          return ok(probeText(p));
        } catch (e) {
          return err(describe(e, w));
        }
      },
    };
    tools.push(probe);
  }

  if (want.has("video_subs")) {
    const o = v.video_subs;
    const plain = !o?.sources?.length;
    const subs: ToolDef<Args> = {
      name: "video_subs",
      description:
        o?.description ??
        "A video's subtitles as text, one `[mm:ss] line` per line: what is said, and when. Manual subtitles are preferred, then automatic captions in the video's own language; `lang` picks a language (e.g. en, ja; a machine translation only when named). " +
          "A long track comes in parts: the answer says where it was cut and the `from` to read on with; `from` / `to` also read just a window.",
      inputSchema: {
        url: plain ? linkSchema("The video's link") : linkSchema("The video's link").optional(),
        ...sourceArgs(o),
        lang: z.string().max(35).optional().describe("A language code, e.g. en, ja, zh-TW (default: the original language)"),
        from: z.union([z.number().nonnegative(), z.string()]).optional().describe('Start of the window: seconds, or "mm:ss" / "hh:mm:ss"'),
        to: z.union([z.number().nonnegative(), z.string()]).optional().describe("End of the window, as from"),
        ...sourceExtras(o),
      },
      async handler(a) {
        if (!plain) {
          const s = pickSource(a, o, oneOfDefault(o));
          if ("error" in s) return err(s.error);
          if (s.source) return s.source.handle(a, {});
        }
        try {
          const page = subsText(await porch.subs(a.url as string, a.lang as string | undefined, callOpts(false)), a as { from?: number | string; to?: number | string });
          return page.ok ? ok(page.text) : err(page.error);
        } catch (e) {
          return err(describe(e, w));
        }
      },
    };
    tools.push(subs);
  }

  if (want.has("video_sheet")) {
    const o = v.video_sheet;
    const sheet: ToolDef<Args> = {
      name: "video_sheet",
      description:
        o?.description ??
        `Look at a video as contact sheets: ${SHEET_DESCRIPTION} ` +
          "Give the video's `url` (the media service gets the frames, from the site's previews or by downloading it, and you get the sheets at once). " +
          '`source` picks where frames come from: "storyboard" (the site\'s low-resolution previews: seconds, no download), "file" (the downloaded video: sharp), or "auto" (the default).',
      inputSchema: {
        url: linkSchema("The video's link").optional(),
        ...sourceArgs(o),
        ...sheetSchema,
        source: z.enum(["auto", "file", "storyboard"]).optional().describe('With url: "storyboard", "file" or "auto" (default)'),
        ...sourceExtras(o),
      },
      async handler(a) {
        const s = pickSource(a, o, oneOfDefault(o));
        if ("error" in s) return err(s.error);
        const plan: SheetPlan = sheetPlan(a as SheetArgs);
        if (!plan.ok) return err(plan.error);
        if (s.source) return s.source.handle(a, plan as unknown as Record<string, unknown>);
        const req: SheetRequest = { url: a.url as string };
        for (const k of ["every", "count", "scene", "from", "to", "grid", "source"] as const) if (a[k] !== undefined) (req as Record<string, unknown>)[k] = a[k];
        return urlSheet(porch, req, cfg.sheetWaitMs ?? SHEET_WAIT_MS, callOpts(false), w);
      },
    };
    tools.push(sheet);
  }

  if (want.has("video_song")) {
    const o = v.video_song;
    const song: ToolDef<Args> = {
      name: "video_song",
      description:
        o?.description ??
        "Recognise the song a video plays (Shazam, through the media service): its title and artist in the song's own language with English beside them, album and year, and where in the song it was heard. A short video's song already comes with read_link. " +
          "Give the video's `url`. `at`: where in it to listen (default: the middle).",
      inputSchema: {
        url: linkSchema("A video's link").optional(),
        ...sourceArgs(o),
        at: z.union([z.number().nonnegative(), z.string()]).optional().describe('Where to listen: seconds, or "mm:ss" (default: the middle)'),
        ...sourceExtras(o),
      },
      async handler(a): Promise<ToolResult> {
        const s = pickSource(a, o, oneOfDefault(o));
        if ("error" in s) return err(s.error);
        let at: number | undefined;
        if (a.at !== undefined) {
          at = parseTime(a.at as number | string);
          if (at === undefined) return err(`at is not a time: ${JSON.stringify(a.at)}. Use seconds or mm:ss.`);
        }
        if (s.source) return s.source.handle(a, at !== undefined ? { at } : {});
        try {
          return ok(songResult(await porch.song({ url: a.url as string }, at, callOpts(false)), w.trackNote !== undefined ? { trackNote: w.trackNote } : {}));
        } catch (e) {
          return err(describeSong(e, w));
        }
      },
    };
    tools.push(song);
  }

  return { serverName: cfg.serverName ?? "porchkit", tools };
}
