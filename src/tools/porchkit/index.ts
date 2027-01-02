import { z, type ZodRawShape } from "zod";
import { err, ok, type ToolBundle, type ToolContent, type ToolDef, type ToolResult } from "../../tool.ts";
import { Porchkit, PorchkitError, READ_KINDS, type CallOptions, type FetchStatus, type Probe, type ReadAnswer, type ReadRequest, type SheetAnswer, type SheetRequest } from "./client.ts";
import { emptyRead, MAX_READ_IMAGES, readContent, renderRead } from "./read.ts";
import {
  BACKGROUND_WORDING,
  describe,
  describeRead,
  describeSong,
  parseTime,
  probeText,
  SHEET_DESCRIPTION,
  sheetPlan,
  sheetSchema,
  songResult,
  subsText,
  wordingOf,
  type PorchkitWording,
  type SheetArgs,
  type SheetPlan,
} from "./text.ts";

/**
 * Looking tools through porchkit (`agent-runtime/tools/porchkit`): what a link says and what a video shows, shared by
 * every host. Like the web tools they are stateless external calls: the host passes in its configuration (porchkit's
 * URL and its token, the priority of its runs, which tools) and decides which runs get them. This module reads no
 * environment and keeps no state.
 *
 *   read_link(url, comments?, offset?, video?, images_from?, links_from?)
 *                                                any link through `/read`: a post (with its images AS IMAGES, its
 *                                                videos' details, transcript, poster and sheet), a page as markdown,
 *                                                raw text, a picture, a PDF, a torrent's page, an account (read.ts);
 *                                                a JavaScript shell is an error, never a page
 *   video_probe(url)                             what a video is, as a few lines
 *   video_subs(url, lang?, from?, to?)           its subtitles as `[mm:ss] line` text, in pages
 *   video_sheet(url, every|count|scene, from?, to?, grid?, source?)
 *                                                contact sheets as images (never shown as URLs); a download porchkit
 *                                                starts for a sheet is waited for (`sheetWaitMs`) once
 *   video_song(url, at?)                         the song it plays (Shazam)
 *
 * PRIORITY (`priority`). "interactive" (the default): requests are sent as they are. "background" (a run nobody waits
 * on): every request carries `wait` (`backgroundWaitSec`: how long it may queue for its site's budget), and
 * `/media/probe` also carries `speculative` (lower priority than people's requests; a probe answers the same either
 * way). `/read` is never sent speculative, so read_link answers the same in both modes, and the other media calls
 * do not take it. In background a final "busy" answer is worded for a scheduled run (`BACKGROUND_WORDING`).
 *
 * WHAT A HOST CAN ADD, without forking a tool:
 *   - `join`: its own way to get an answer (a read or probe it started earlier and can join, single-flight); given
 *     the request the tool would send, priority fields included, it answers in its place.
 *   - `onAnswer`: told of each answer read_link and video_probe hand the model (what a turn used).
 *   - `signal`: read_link's call's abort signal (a read the host gives up on aborts porchkit's requests).
 *   - `readOnNote` / `retryHint` / `wording`: its own sentences (where the whole page can go, another way in when a
 *     link cannot be read anonymously, whose token and connection it is).
 *   - `signedLink`: an argument on every video tool naming something the host can turn into a short-lived link (an
 *     asset id, say): the tool asks the host's `sign` for the link and goes on with it exactly as with `url`.
 *   - `video.<tool>.sources`: other sources for a video tool besides `url`. A source that is a video at some URL
 *     RESOLVES to it (`UrlSource`), and the call goes on on the tool's own path (join, onAnswer, priority, wording);
 *     only a source that is not a URL at all (a file only the host can reach) makes the whole call itself
 *     (`CallSource`). Either way the tool first checks that exactly one source is given, and its own arguments.
 *   - `video.<tool>.description` / `oneOf`: the description, and the refusal when not exactly one source is given.
 *
 * What goes back to the model is capped: a subtitle page at `SUBS_MAX_CHARS`, a read's images at `maxReadImages`, a
 * description at `DESCRIPTION_MAX_CHARS`; a long page comes in parts (`offset` reads on).
 */

export * from "./client.ts";
export * from "./text.ts";
export * from "./read.ts";

export type VideoToolName = "video_probe" | "video_subs" | "video_sheet" | "video_song";
export type PorchkitToolName = "read_link" | VideoToolName;
export const PORCHKIT_TOOLS: readonly PorchkitToolName[] = ["read_link", "video_probe", "video_subs", "video_sheet", "video_song"];

export type Priority = "interactive" | "background";
/** How long a background request may wait for its site's budget, by default (0 to 300 seconds). */
export const BACKGROUND_WAIT_SEC = 120;
/** How long video_sheet waits for a download porchkit started for it before saying to ask again, by default. */
export const SHEET_WAIT_MS = 60_000;

/** What a source's resolver or signer is told about the call. */
export interface SourceContext {
  tool: VideoToolName;
}

interface SourceBase {
  /** The argument that names it (e.g. "asset"); a call gives exactly one of `url` and the sources' args. */
  arg: string;
  /** Its argument's schema (optional, as `url` is then), placed after `url`. */
  schema: ZodRawShape;
  /** Arguments only it takes, placed after the tool's own. */
  extra?: ZodRawShape;
}

/**
 * A source that is a video porchkit can read at some URL: `resolve` turns the call's argument into that URL (a string),
 * or answers an error (a `ToolResult`); with a URL the tool goes on exactly as if the model had passed `url`.
 */
export interface UrlSource extends SourceBase {
  resolve(args: Record<string, unknown>, ctx: SourceContext): Promise<string | ToolResult>;
}

/**
 * A source that is not a URL at all (a file only the host can reach): the host makes the whole call. `checked` is what
 * the tool parsed of its shared arguments (video_sheet: its `SheetPlan`; video_song: `{ at }`; probe / subs: `{}`).
 */
export interface CallSource extends SourceBase {
  handle(args: Record<string, unknown>, checked: Record<string, unknown>): Promise<ToolResult>;
}

export type VideoSource = UrlSource | CallSource;

export interface VideoToolOptions {
  description?: string;
  sources?: VideoSource[];
  /** The refusal when a call gives none or more than one of `url` and the sources. */
  oneOf?: string;
}

/** An argument on every video tool that the host turns into a short-lived link (`PorchkitToolsConfig.signedLink`). */
export interface SignedLink {
  /** The argument's name, e.g. "asset". */
  argument: string;
  /** Its description, e.g. "Or: an asset id (the host turns it into a short-lived link)". */
  describe: string;
  /** The link for `id` (http(s)); throw to refuse, with a message the model may read. */
  sign(id: string, ctx: SourceContext): Promise<string>;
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
  /** The host's sentences; in background, `BACKGROUND_WORDING` first, then these. */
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
  /**
   * Told of each answer read_link (`via: "read"`) and video_probe (`via: "probe"`) hand the model. `url` is the one
   * asked about; for a resolved source it is the resolved URL, and `source` names the argument the model gave.
   */
  onAnswer?: (a: { via: "read" | "probe"; url: string; answer: ReadAnswer | Probe; source?: { argument: string; value: unknown } }) => void;
  /** read_link: the current call's abort signal, asked at each call (its read and the images it fetches stop with it). */
  signal?: () => AbortSignal | undefined;
  /** An argument on every video tool that the host turns into a short-lived link. */
  signedLink?: SignedLink;
  /** Per video tool: description, other sources, the one-of refusal. */
  video?: Partial<Record<VideoToolName, VideoToolOptions>>;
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

/** The source `signedLink` adds to a video tool: its argument, resolved through the host's `sign`. */
export function signedLinkSource(s: SignedLink): UrlSource {
  return {
    arg: s.argument,
    schema: { [s.argument]: z.string().min(1).optional().describe(s.describe) },
    async resolve(a, ctx) {
      const id = String(a[s.argument]);
      let link: string;
      try {
        link = await s.sign(id, ctx);
      } catch (e) {
        return err(`No link could be had for that ${s.argument} (${e instanceof Error ? e.message : String(e)}), so nothing was looked at.`);
      }
      if (!/^https?:\/\/\S+$/i.test(link)) return err(`No link could be had for that ${s.argument}, so nothing was looked at.`);
      return link;
    },
  };
}

const isUrlSource = (s: VideoSource): s is UrlSource => "resolve" in s;

/** The sources of a video tool: the host's, then `signedLink`'s. */
function sourcesOf(cfg: PorchkitToolsConfig, tool: VideoToolName): VideoToolOptions {
  const o = cfg.video?.[tool] ?? {};
  const sources = [...(o.sources ?? []), ...(cfg.signedLink ? [signedLinkSource(cfg.signedLink)] : [])];
  return { ...o, sources };
}

/** The source a video tool's call names: exactly one of `url` (null) and the sources, or the refusal. */
function pickSource(a: Args, opts: VideoToolOptions): { source: VideoSource | null } | { error: string } {
  const sources = opts.sources ?? [];
  const named = [...(a.url !== undefined ? [null] : []), ...sources.filter((s) => a[s.arg] !== undefined)];
  if (named.length !== 1) return { error: opts.oneOf ?? oneOfDefault(opts) };
  return { source: named[0]! };
}

const sourceArgs = (opts: VideoToolOptions): ZodRawShape => Object.assign({}, ...(opts.sources ?? []).map((s) => s.schema));
const sourceExtras = (opts: VideoToolOptions): ZodRawShape => Object.assign({}, ...(opts.sources ?? []).map((s) => s.extra ?? {}));
const oneOfDefault = (opts: VideoToolOptions) => {
  const args = ["url", ...(opts.sources ?? []).map((s) => s.arg)];
  return args.length === 1 ? `Give the video's url.` : `Give exactly one of ${args.slice(0, -1).join(", ")} or ${args.at(-1)}.`;
};

/**
 * Where a video tool's call goes: the URL to use (the model's own `url`, or a source resolved to one), with the
 * source it came from; or the result to return (a refusal, a resolver's error, a whole call a `CallSource` made).
 */
async function locate(a: Args, opts: VideoToolOptions, tool: VideoToolName, plain: boolean, checked: () => Record<string, unknown> | ToolResult): Promise<{ url: string; source?: { argument: string; value: unknown } } | { result: ToolResult }> {
  let source: VideoSource | null = null;
  if (!plain) {
    const s = pickSource(a, opts);
    if ("error" in s) return { result: err(s.error) };
    source = s.source;
  }
  const c = checked();
  if ("content" in c) return { result: c as ToolResult };
  if (!source) return { url: a.url as string };
  if (!isUrlSource(source)) return { result: await source.handle(a, c) };
  const r = await source.resolve(a, { tool });
  if (typeof r !== "string") return { result: r };
  return { url: r, source: { argument: source.arg, value: a[source.arg] } };
}

/** The looking tools for a run, as one bundle (only those in `tools`). */
export function porchkitTools(cfg: PorchkitToolsConfig): ToolBundle {
  const porch = porchkitClient(cfg);
  const background = cfg.priority === "background";
  const w = wordingOf({ ...(background ? BACKGROUND_WORDING : {}), ...(cfg.wording ?? {}) });
  const wait = background ? (cfg.backgroundWaitSec ?? BACKGROUND_WAIT_SEC) : undefined;
  /** The priority fields of a call: `wait` on every call in background; `speculative` only where asked (the probe). */
  const callOpts = (speculative = false): CallOptions => ({ ...(background && speculative ? { speculative: true } : {}), ...(wait !== undefined ? { wait } : {}) });
  const want = new Set(cfg.tools ?? PORCHKIT_TOOLS);
  const tools: ToolDef[] = [];
  const none = (): Record<string, unknown> => ({});

  if (want.has("read_link")) {
    const readLink: ToolDef<{ url: string; comments?: number; offset?: number; video?: "auto" | "summary"; images_from?: number; links_from?: number }> = {
      name: "read_link",
      description:
        `Read any http(s) link through ${w.relay}: a social post (X, Threads, Instagram, Facebook, Reddit, Bluesky…) comes whole, with its images shown to you, each video's details, transcript, poster and contact sheet, and the post it quotes; an article or any other page comes as markdown; a picture is shown to you; a PDF comes as its text, page by page, its scanned pages as pictures; JSON and any text file as they are. An audio or video file is named, for the video tools. Office files, e-books and archives are not read. ` +
        "A long page or PDF is cut: the answer says the `offset` to read on from (free). `comments`: for a post, how many replies to include (default 0, at most 50). `video`: for a post, \"auto\" (default: details, transcript and frames of short videos), or \"summary\" (only what the post's own data says). " +
        `An answer shows at most ${cfg.maxReadImages ?? MAX_READ_IMAGES} images and lists a page's first images and links: \`images_from\` / \`links_from\` go on from the number it says.`,
      inputSchema: {
        url: linkSchema("The link, as it was sent"),
        comments: z.number().int().min(0).max(50).optional().describe("Posts: how many replies to include (0 to 50; default 0)"),
        offset: z.number().int().min(0).optional().describe("Pages, PDFs and raw text: the character to start from, as a cut answer says"),
        video: z.enum(["auto", "summary"]).optional().describe('Posts: "auto" (default) or "summary"'),
        images_from: z.number().int().min(1).optional().describe("Posts and PDFs: show the images from this number on. Pages: list only the images, from this number on"),
        links_from: z.number().int().min(1).optional().describe("Pages: list only the links, from this number on"),
      },
      async handler(a): Promise<ToolResult> {
        // Never speculative: a speculative read leaves out what read_link promises (a video's transcript, its frames).
        const o = callOpts();
        const signal = cfg.signal?.();
        const req: ReadRequest = {
          url: a.url,
          ...(a.comments ? { comments: a.comments } : {}),
          ...(a.offset ? { offset: a.offset } : {}),
          ...(a.video ? { video: a.video } : {}),
          ...(o.wait !== undefined ? { wait: o.wait } : {}),
        };
        const say = (e: unknown) => describeRead(e, { wording: w, ...(cfg.retryHint ? { retryHint: cfg.retryHint } : {}) });
        const read = (r: ReadRequest) => (cfg.join?.read ? cfg.join.read(r, signal) : porch.read(r, signal));
        const render = (x: ReadAnswer) =>
          renderRead(x, {
            ...(cfg.readOnNote ? { readOnNote: cfg.readOnNote } : {}),
            ...(cfg.maxReadImages ? { maxImages: cfg.maxReadImages } : {}),
            ...(w.trackNote !== undefined ? { trackNote: w.trackNote } : {}),
            ...(a.images_from ? { imagesFrom: a.images_from } : {}),
            ...(a.links_from ? { linksFrom: a.links_from } : {}),
          });
        let answer: ReadAnswer;
        try {
          answer = await read(req);
        } catch (e) {
          return err(say(e));
        }
        if (!answer || !READ_KINDS.includes(answer.kind)) return err("The media service answered with something it should not have (no kind of answer read_link knows); nothing to show.");
        const empty = emptyRead(answer, { offset: a.offset ?? 0 });
        if (empty) return err(say(empty));
        let rendered = render(answer);
        if (answer.kind === "post" && a.images_from && rendered.unfetched) {
          // porchkit fetches a post's first ten pictures, and every one only for a read that asks: this one does now.
          try {
            const whole = await read({ ...req, whole: true });
            if (whole?.kind === "post") rendered = render((answer = whole));
          } catch {
            // The first read still answers, and says which images it lacks.
          }
        }
        const content = await readContent(porch, rendered, signal, w);
        // Used: it goes into the turn now, unless whoever called has given up on it.
        if (!signal?.aborted) cfg.onAnswer?.({ via: "read", url: a.url, answer });
        return { content };
      },
    };
    tools.push(readLink);
  }

  if (want.has("video_probe")) {
    const o = sourcesOf(cfg, "video_probe");
    const plain = !o.sources?.length;
    const probe: ToolDef<Args> = {
      name: "video_probe",
      description:
        o.description ??
        "What a video link is, without downloading it: title, uploader, date, length, resolution, chapters, which subtitles and automatic captions exist. Fast, and cached: use it first on any video link (YouTube, X, Instagram, TikTok, Vimeo, Bilibili, short links…).",
      inputSchema: { url: plain ? linkSchema("The video's link, as it was sent") : linkSchema("The video's link, as it was sent").optional(), ...sourceArgs(o), ...sourceExtras(o) },
      async handler(a) {
        const at = await locate(a, o, "video_probe", plain, none);
        if ("result" in at) return at.result;
        try {
          // Speculative in background: the probe answers the same, and people's requests go first.
          const co = callOpts(true);
          const p = cfg.join?.probe ? await cfg.join.probe(at.url, co) : await porch.probe(at.url, co);
          cfg.onAnswer?.({ via: "probe", url: at.url, answer: p, ...(at.source ? { source: at.source } : {}) });
          return ok(probeText(p));
        } catch (e) {
          return err(describe(e, w));
        }
      },
    };
    tools.push(probe);
  }

  if (want.has("video_subs")) {
    const o = sourcesOf(cfg, "video_subs");
    const plain = !o.sources?.length;
    const subs: ToolDef<Args> = {
      name: "video_subs",
      description:
        o.description ??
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
        const at = await locate(a, o, "video_subs", plain, none);
        if ("result" in at) return at.result;
        try {
          const page = subsText(await porch.subs(at.url, a.lang as string | undefined, callOpts()), a as { from?: number | string; to?: number | string });
          return page.ok ? ok(page.text) : err(page.error);
        } catch (e) {
          return err(describe(e, w));
        }
      },
    };
    tools.push(subs);
  }

  if (want.has("video_sheet")) {
    const o = sourcesOf(cfg, "video_sheet");
    const sheet: ToolDef<Args> = {
      name: "video_sheet",
      description:
        o.description ??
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
        const at = await locate(a, o, "video_sheet", false, () => {
          const plan: SheetPlan = sheetPlan(a as SheetArgs);
          return plan.ok ? (plan as unknown as Record<string, unknown>) : err(plan.error);
        });
        if ("result" in at) return at.result;
        const req: SheetRequest = { url: at.url };
        for (const k of ["every", "count", "scene", "from", "to", "grid", "source"] as const) if (a[k] !== undefined) (req as Record<string, unknown>)[k] = a[k];
        return urlSheet(porch, req, cfg.sheetWaitMs ?? SHEET_WAIT_MS, callOpts(), w);
      },
    };
    tools.push(sheet);
  }

  if (want.has("video_song")) {
    const o = sourcesOf(cfg, "video_song");
    const song: ToolDef<Args> = {
      name: "video_song",
      description:
        o.description ??
        "Recognise the song a video plays (Shazam, through the media service): its title and artist in the song's own language with English beside them, album and year, and where in the song it was heard. A short video's song already comes with read_link. " +
          "Give the video's `url`. `at`: where in it to listen (default: the middle).",
      inputSchema: {
        url: linkSchema("A video's link").optional(),
        ...sourceArgs(o),
        at: z.union([z.number().nonnegative(), z.string()]).optional().describe('Where to listen: seconds, or "mm:ss" (default: the middle)'),
        ...sourceExtras(o),
      },
      async handler(a): Promise<ToolResult> {
        let at: number | undefined;
        const where = await locate(a, o, "video_song", false, () => {
          if (a.at === undefined) return {};
          at = parseTime(a.at as number | string);
          return at === undefined ? err(`at is not a time: ${JSON.stringify(a.at)}. Use seconds or mm:ss.`) : { at };
        });
        if ("result" in where) return where.result;
        try {
          return ok(songResult(await porch.song({ url: where.url }, at, callOpts()), w.trackNote !== undefined ? { trackNote: w.trackNote } : {}));
        } catch (e) {
          return err(describeSong(e, w));
        }
      },
    };
    tools.push(song);
  }

  return { serverName: cfg.serverName ?? "porchkit", tools };
}
