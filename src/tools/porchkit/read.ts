import type { ToolContent } from "../../tool.ts";
import { FILE_KEY, PorchkitError, type Account, type Page, type Porchkit, type Post, type PostImage, type PostVideo, type Raw, type ReadAnswer } from "./client.ts";
import { CUT_BY_PAYWALL, describeRead, probeText, songText, timeLabel, type PorchkitWording } from "./text.ts";

/**
 * READING A LINK: read_link asks porchkit's `POST /read` and hands the model compact text, never porchkit's JSON:
 *
 *   post     who, when, the whole text, metrics, the post it quotes, replies when asked, links, `via` when it came
 *            through a mirror, porchkit's notes. Each image comes as an IMAGE BLOCK, fetched from `GET /files/<key>`
 *            with the token (never shown as a URL or a key); each video as its probe lines (`probeText`), its
 *            transcript, its song when porchkit recognised one (`songText`), its poster and contact sheet as images,
 *            and a line saying that video_subs / video_sheet / video_song with its `media_url` give more. At most
 *            `MAX_READ_IMAGES` images per call, the rest counted and said so; a reply's images are counted, not
 *            fetched.
 *   page     title, byline, date, a warning when a paywall cut the text (`CUT_BY_PAYWALL`, above it, so that it is
 *            read first; in every window of a long page), the markdown; when porchkit's window cut it, how to
 *            read on (`offset`, free: from porchkit's cache), and a host's own sentence after it (`readOnNote`).
 *   raw      the text, with the same read-on line when cut.
 *   account  a social profile: name and @handle, verified / private, the link, the counts the site gave (a missing
 *            one is said to be missing, never filled in), its ids, the bio, the avatar as an image block.
 *
 * AN EMPTY READ IS NOT A PAGE (`emptyRead`). porchkit answers a JavaScript shell as an error itself; what still gets
 * through is caught here, and read_link answers an error instead of a page, so nothing is judged from
 * "Please wait...":
 * - always: a page or raw text that is a JavaScript shell, short text that is a shell's own words and little else
 *   (`shellText`: `SHELL_MARKERS`, the same list and rule as porchkit's own), or, for a page, no text and a title
 *   that is one;
 * - and only for a page that carries nothing else (no title, no videos, images or links) and is not a read-on (an
 *   `offset` read, whose last part may be short): no text at all, or almost none (under `MIN_TEXT` characters, and
 *   no CJK text, where a few characters say a lot).
 * A page with a title, a gallery of images, a video page with no text, the short end of a long page, and raw text of
 * any length (a short JSON answer is an answer) are rendered as they are.
 */

/** The most images one read_link call returns (a post's, its videos' posters and sheets, the quoted post's). */
export const MAX_READ_IMAGES = 8;
/** The most of a page's links / images listed. */
export const MAX_LISTED_LINKS = 30;
export const MAX_LISTED_IMAGES = 10;

// ---- the empty-read guard -----------------------------------------------------------------------------------

/** A bare page (`emptyRead`) with less text than this (whitespace collapsed, no CJK in it) is empty: a failed read. */
export const MIN_TEXT = 20;
const CJK = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
/** A JavaScript shell's own words, lower-case (porchkit's list), matched in text under `SHELL_MAX`. */
export const SHELL_MARKERS = [
  "please wait",
  "loading...",
  "loading…",
  "just a moment",
  "enable javascript",
  "javascript is required",
  "javascript is disabled",
  "turn on javascript",
  "checking your browser",
];
const SHELL_MAX = 100;
/** What may be left of a shell's text once its markers are out (letters and digits). */
const SHELL_REST = 30;

const MARK = "\u0000";
const letters = (s: string) => s.split(MARK).join("").replace(/[^\p{L}\p{N}]+/gu, "");

/**
 * Short text that is a shell's own words and nothing else: a marker in it, under `SHELL_REST` letters and digits
 * left without the markers, and no sentence without a marker ("Coming soon... please wait for our launch" is a page).
 */
export function shellText(text: string): boolean {
  let t = text
    .toLowerCase()
    .split(/\r?\n/)
    .map((l) => l.replace(/\s+/g, " ").trim())
    .filter(Boolean)
    .join("\n");
  if (!t || t.length >= SHELL_MAX || !SHELL_MARKERS.some((m) => t.includes(m))) return false;
  for (const m of SHELL_MARKERS) t = t.split(m).join(` ${MARK} `);
  if (letters(t).length >= SHELL_REST) return false;
  return t
    .split(/[.!?…:;\n]+/)
    .filter((s) => letters(s))
    .every((s) => s.includes(MARK));
}

/**
 * Why an answer is not a read, as a `PorchkitError` read_link answers instead (`upstream_shell` for a shell, as
 * porchkit's own; `empty_read` for a page with nothing in it), or null when it is a read. Posts and accounts are never
 * judged here. `offset`: the character the read started from (a read-on is never judged by its length).
 */
export function emptyRead(a: ReadAnswer, opts: { offset?: number } = {}): PorchkitError | null {
  if (a.kind !== "page" && a.kind !== "raw") return null;
  const body = a.kind === "page" ? (a.markdown ?? "") : (a.text ?? "");
  const title = a.kind === "page" ? (a.title ?? "") : "";
  const t = body.replace(/\s+/g, " ").trim();
  // shellText keeps the lines (a heading and a paragraph are two sentences), so it is given the text as it came.
  if (shellText(body) || (a.kind === "page" && !t && shellText(title))) {
    return new PorchkitError(502, "upstream_shell", `it holds only a JavaScript shell ("${t || title.trim()}"), not what the link shows`);
  }
  if (a.kind !== "page") return null;
  const readOn = (opts.offset ?? 0) > 0 || (a.offset ?? 0) > 0;
  const carries = !!title.trim() || !!a.videos?.length || !!a.images?.length || !!a.links?.length;
  // A page a paywall cut to nothing is known to be cut, and is rendered saying so.
  if (readOn || carries || a.cut_by_paywall) return null;
  if (!t) return new PorchkitError(502, "empty_read", "it holds no text");
  // A few CJK characters are a sentence: "almost no text" is judged on other scripts only.
  if (t.length < MIN_TEXT && !CJK.test(t)) return new PorchkitError(502, "empty_read", `it holds almost no text ("${t}")`);
  return null;
}

// ---- rendering --------------------------------------------------------------------------------------------

/** An image handed over after the text: a file of porchkit's cache, or a contact sheet. */
export type ImageSource = { file: string } | { sheet: string };

export interface Rendered {
  text: string;
  images: { label: string; source: ImageSource }[];
  /** Images past the cap, not returned. */
  leftOut: number;
}

export interface RenderOptions {
  /** Said after a cut page's or raw answer's read-on line (a host's way to have the whole text). */
  readOnNote?: string;
  maxImages?: number;
  /** Appended to a song line's track key (`songText`). */
  trackNote?: string;
}

/** Numbers the images of one answer, up to the cap. */
class Images {
  readonly list: { label: string; source: ImageSource }[] = [];
  leftOut = 0;
  constructor(readonly max: number) {}
  /** "image N", or null past the cap (counted). */
  add(label: string, source: ImageSource): string | null {
    if (this.list.length >= this.max) {
      this.leftOut++;
      return null;
    }
    this.list.push({ label, source });
    return `image ${this.list.length}`;
  }
}

const SOURCES: Record<string, string> = { x: "X", reddit: "Reddit", bluesky: "Bluesky", threads: "Threads", instagram: "Instagram", facebook: "Facebook", meta: "Meta", youtube: "YouTube", tiktok: "TikTok" };
const sourceName = (s?: string) => (s ? (SOURCES[s] ?? s) : undefined);

/** An ISO time as "2026-11-14 09:30 UTC"; anything else as it came. */
export function when(iso?: string | null): string | undefined {
  if (!iso) return undefined;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

const indent = (s: string, pad = "  ") =>
  s
    .split("\n")
    .map((l) => (l ? pad + l : l))
    .join("\n");

const n = (x: number) => x.toLocaleString("en-US");

function authorOf(p: Post): string {
  const a = p.author;
  const name = a?.name?.trim();
  const handle = a?.handle?.trim();
  if (name && handle && name !== handle) return `${name} (${handle})`;
  return name || handle || "an unknown author";
}

function metricsLine(m: Post["metrics"]): string | undefined {
  const parts = Object.entries(m ?? {})
    .filter((e): e is [string, number] => typeof e[1] === "number")
    .map(([k, v]) => `${n(v)} ${k}`);
  return parts.length ? parts.join(" · ") : undefined;
}

const viaMirror = (via?: string) => (via?.startsWith("mirror:") ? `Read through a mirror (${via.slice(7)}), not the site itself: it may lag behind it.` : undefined);

const size = (w?: number | null, h?: number | null) => (w && h ? `${w}x${h}` : undefined);

function imageLine(img: PostImage, i: number, imgs: Images): string {
  const what = [size(img.width, img.height), img.alt?.trim() ? `alt: ${JSON.stringify(img.alt.trim())}` : undefined].filter(Boolean).join(", ");
  const tail = what ? ` (${what})` : "";
  if (!img.key) return `Image ${i}: not fetched by the media service${tail}`;
  const shown = imgs.add(`picture ${i} of the post${img.alt?.trim() ? `, alt: ${img.alt.trim()}` : ""}`, { file: img.key });
  return shown ? `Image ${i}: ${shown}${tail}` : `Image ${i}: not shown (one read_link returns at most ${imgs.max} images)${tail}`;
}

function videoLines(v: PostVideo, i: number, imgs: Images, o: RenderOptions): string[] {
  const head = [typeof v.duration === "number" ? timeLabel(v.duration) : undefined, size(v.width, v.height)].filter(Boolean).join(" · ");
  let poster = "";
  if (v.poster?.key) {
    const shown = imgs.add(`video ${i}'s poster (its still image)`, { file: v.poster.key });
    poster = shown ? ` — poster: ${shown}` : " — poster not shown (image limit)";
  }
  const out = [`Video ${i}${head ? ` (${head})` : ""}${poster}`];
  if (v.probe) out.push(indent(probeText(v.probe)));
  const t = v.transcript;
  if (t?.text?.trim()) {
    const kind = t.kind === "manual" ? "subtitles" : t.kind === "auto" || t.kind === "automatic" ? "automatic captions" : t.kind;
    out.push(`  Transcript (${kind}, ${t.lang}):`, indent(t.text.trim(), "    "));
    if (t.truncated) out.push("    …(cut here; video_subs reads the rest)");
  }
  if (v.song) out.push(`  ${songText(v.song, { ...(o.trackNote !== undefined ? { trackNote: o.trackNote } : {}) })}`);
  const sheets = v.sheet?.sheets ?? [];
  if (sheets.length) {
    const shown = sheets.map((s, k) => imgs.add(`video ${i}'s contact sheet${sheets.length > 1 ? ` ${k + 1} of ${sheets.length}` : ""}${s.labels?.length ? `, frames at ${s.labels.join(" ")}` : ""}`, { sheet: s.url })).filter((x): x is string => !!x);
    out.push(`  Contact sheet: ${shown.length ? `${shown.join(", ")}, frames tiled in order with each one's time under it` : "not shown (image limit)"}${shown.length && shown.length < sheets.length ? ` (${sheets.length - shown.length} more not shown)` : ""}`);
    if (v.sheet?.index?.trim()) out.push(indent(v.sheet.index.trim(), "    "));
  }
  if (v.media_url) out.push(`  More from this video: video_subs (all it says, with times), video_sheet (more frames) and video_song (the song it plays${v.song ? ", heard at another point with at" : ""}) with url: ${v.media_url}`);
  return out;
}

/** A post's lines; `depth` "quoted" and "comment" leave out what only the top post carries. */
function postLines(p: Post, imgs: Images, o: RenderOptions, depth: "top" | "quoted" | "comment", authors: ReadonlyMap<string, string> = new Map()): string[] {
  const out: string[] = [];
  const at = when(p.created_at);
  const site = sourceName(p.source);
  const media = p.media ?? [];
  if (depth === "comment") {
    const m = metricsLine(p.metrics);
    // Replies are flat: one that answers another reply (not the post) says whose.
    const to = p.reply_to?.id ? authors.get(p.reply_to.id) : undefined;
    out.push(`- ${authorOf(p)}${at ? `, ${at}` : ""}${m ? ` (${m})` : ""}${to ? `, replying to ${to}` : ""}:`);
    out.push(indent(p.text?.trim() || "(no text)", "    "));
    const pics = media.filter((x) => x.type === "image").length;
    const vids = media.filter((x) => x.type === "video").length;
    const has = [pics ? `${pics} image(s)` : "", vids ? `${vids} video(s)` : ""].filter(Boolean).join(" and ");
    if (has) out.push(`    [${has}, not shown${p.canonical_url ? `; read_link on ${p.canonical_url} shows them` : ""}]`);
    return out;
  }
  out.push(`${depth === "quoted" ? "Quoted post" : "Post"}${site && depth === "top" ? ` on ${site}` : ""} by ${authorOf(p)}${at ? `, ${at}` : ""}`);
  if (p.canonical_url) out.push(`Link: ${p.canonical_url}`);
  if (depth === "top") {
    const mirror = viaMirror(p.via);
    if (mirror) out.push(mirror);
  }
  if (p.reply_to?.url || p.reply_to?.id) out.push(`Replying to: ${p.reply_to.url ?? p.reply_to.id}`);
  const m = metricsLine(p.metrics);
  if (m) out.push(m);
  out.push("", p.text?.trim() || "(no text)");
  if (media.length) out.push("");
  let pi = 0;
  let vi = 0;
  for (const x of media) {
    if (x.type === "image") out.push(imageLine(x, ++pi, imgs));
    else if (x.type === "video") out.push(...videoLines(x, ++vi, imgs, o));
  }
  if (depth === "top" && p.quoted) out.push("", ...postLines(p.quoted, imgs, o, "quoted").map((l) => (l ? `  ${l}` : l)));
  if (depth === "top" && p.comments?.length) {
    out.push("", `Replies (${p.comments.length}):`);
    const authors = new Map(p.comments.flatMap((c) => (c.id ? [[c.id, authorOf(c)] as const] : [])));
    for (const c of p.comments) out.push(...postLines(c, imgs, o, "comment", authors));
  }
  if (p.links?.length) out.push("", `Links: ${p.links.join(" ")}`);
  return out;
}

/** A field of an answer as trimmed text (a number as its digits: an id), or "" for anything else. */
export const field = (v: unknown): string => (typeof v === "string" ? v.trim() : typeof v === "number" && Number.isFinite(v) ? String(v) : "");

/** A handle with one `@` before it, or undefined. */
export const atHandle = (h: unknown): string | undefined => {
  const t = field(h).replace(/^@+/, "");
  return t ? `@${t}` : undefined;
};

/** An account's avatar key, when porchkit gave one of its own (a string or a `FileRef`; never a URL). */
export const avatarKey = (a: Account): string | undefined => {
  const v: unknown = a.avatar;
  const k = typeof v === "string" ? v : v && typeof v === "object" ? (v as { key?: unknown }).key : undefined;
  return typeof k === "string" && FILE_KEY.test(k) ? k : undefined;
};

const COUNTS = ["followers", "following", "likes", "videos"] as const;

/** A profile's lines: only what the site gave; a count it did not give is said to be missing, never guessed. */
function accountLines(a: Account, imgs: Images): string[] {
  const site = sourceName(a.source);
  const name = field(a.name) || undefined;
  const handle = atHandle(a.handle);
  const who = name && handle && name !== handle ? `${name} (${handle})` : name || handle;
  const out = [`Account${site ? ` on ${site}` : ""}: ${who ?? "(the site gave no name or handle)"}`];
  const flags = [a.verified === true ? "verified" : undefined, a.private === true ? "private (its posts are shown only to its followers)" : undefined].filter(Boolean);
  if (flags.length) out.push(flags.join(" · "));
  const link = field(a.canonical_url) || field(a.url);
  if (link) out.push(`Link: ${link}`);
  const mirror = viaMirror(a.via);
  if (mirror) out.push(mirror);
  const c = (a.counts && typeof a.counts === "object" ? a.counts : {}) as NonNullable<Account["counts"]>;
  const given = COUNTS.filter((k) => typeof c[k] === "number" && Number.isFinite(c[k]));
  const missing = COUNTS.filter((k) => !given.includes(k));
  if (given.length) out.push(`${given.map((k) => `${n(c[k]!)} ${k}`).join(" · ")}${missing.length ? ` (not given: ${missing.join(", ")})` : ""}`);
  else out.push("Counts: the site gave none (followers, likes and the rest are unknown, not zero).");
  const ids = [field(a.uid) ? `uid ${field(a.uid)}` : undefined, field(a.sec_uid) ? `sec_uid ${field(a.sec_uid)}` : undefined].filter(Boolean);
  if (ids.length) out.push(`IDs: ${ids.join(", ")}`);
  out.push("", field(a.bio) ? `Bio:\n${field(a.bio)}` : "(no bio)");
  const key = avatarKey(a);
  if (key) {
    const shown = imgs.add(`${who ?? "the account"}'s avatar`, { file: key });
    out.push("", `Avatar: ${shown ?? `not shown (one read_link returns at most ${imgs.max} images)`}`);
  }
  return out;
}

const notesLines = (notes?: string[]) => (notes?.length ? ["", "Notes:", ...notes.map((x) => `- ${x}`)] : []);

/** The read-on line of a cut page or raw answer. */
function cutLine(a: Page | Raw, note: string | undefined): string | undefined {
  if (!a.truncated) return undefined;
  const next = a.next_offset;
  const total = a.total_chars;
  const where = typeof next === "number" ? `at character ${n(next)}${typeof total === "number" ? ` of ${n(total)}` : ""}` : "here";
  const on = typeof next === "number" ? ` To read on, call read_link again with offset: ${next} (free: it comes from the cache).` : "";
  return `…(cut ${where}.${on}${note ? ` ${note}` : ""})`;
}

/** An answer as the model reads it: the text, and the images to hand over after it. */
export function renderRead(a: ReadAnswer, opts: RenderOptions = {}): Rendered {
  const imgs = new Images(opts.maxImages ?? MAX_READ_IMAGES);
  const out: string[] = [];
  if (a.kind === "post") {
    out.push(...postLines(a, imgs, opts, "top"));
  } else if (a.kind === "page") {
    out.push(`Page: ${a.title?.trim() || "(untitled)"}${a.site_name ? ` — ${a.site_name}` : ""}`);
    const by = [a.byline ? `By ${a.byline}` : undefined, a.published ? `published ${a.published}` : undefined, a.lang ? `language ${a.lang}` : undefined].filter(Boolean);
    if (by.length) out.push(by.join(" · "));
    if (a.canonical_url) out.push(`Link: ${a.canonical_url}`);
    const mirror = viaMirror(a.via);
    if (mirror) out.push(mirror);
    if (a.offset) out.push(`(from character ${n(a.offset)}${a.total_chars ? ` of ${n(a.total_chars)}` : ""})`);
    if (a.cut_by_paywall) out.push("", CUT_BY_PAYWALL);
    out.push("", a.markdown.trim() || "(no text could be read from it)");
    const cut = cutLine(a, opts.readOnNote);
    if (cut) out.push("", cut);
    if (a.videos?.length) out.push("", `Videos on the page: ${a.videos.map((v) => v.media_url).join(" ")} — video_probe, video_subs and video_sheet look at them.`);
    if (a.images?.length) {
      const shown = a.images.slice(0, MAX_LISTED_IMAGES).map((i) => `${i.url}${i.alt?.trim() ? ` (${JSON.stringify(i.alt.trim())})` : ""}`);
      out.push("", `Images on the page (${a.images.length}, listed, not fetched): ${shown.join(" ")}${a.images.length > MAX_LISTED_IMAGES ? ` …and ${a.images.length - MAX_LISTED_IMAGES} more` : ""}`);
    }
    if (a.links?.length) out.push("", `Links (${a.links.length}): ${a.links.slice(0, MAX_LISTED_LINKS).join(" ")}${a.links.length > MAX_LISTED_LINKS ? ` …and ${a.links.length - MAX_LISTED_LINKS} more` : ""}`);
  } else if (a.kind === "account") {
    out.push(...accountLines(a, imgs));
  } else {
    out.push(`Raw text${a.content_type ? ` (${a.content_type})` : ""}${a.canonical_url ? ` from ${a.canonical_url}` : ""}${a.offset ? `, from character ${n(a.offset)}` : ""}:`, "", a.text);
    const cut = cutLine(a, opts.readOnNote);
    if (cut) out.push("", cut);
  }
  out.push(...notesLines(a.notes));
  if (imgs.leftOut) out.push("", `(${imgs.leftOut} more image(s) not shown: one read_link returns at most ${imgs.max}.)`);
  else if (imgs.list.length) out.push("", `(${imgs.list.length} image(s) follow, in order.)`);
  return { text: out.join("\n").replace(/\n{3,}/g, "\n\n").trim(), images: imgs.list, leftOut: imgs.leftOut };
}

const imageType = (t: string | null) => {
  const m = (t ?? "").split(";")[0]!.trim().toLowerCase();
  return /^image\/(jpeg|png|gif|webp)$/.test(m) ? m : "image/jpeg";
};

/** The tool's content: the text, then each image (fetched with the token) after a line naming it. */
export async function readContent(porch: Porchkit, r: Rendered, signal?: AbortSignal, wording?: Partial<PorchkitWording>): Promise<ToolContent[]> {
  const got = await Promise.all(
    r.images.map(async (img) => {
      try {
        if ("sheet" in img.source) return { bytes: await porch.sheetImage(img.source.sheet, signal), type: "image/jpeg" };
        const f = await porch.file(img.source.file, signal);
        return { bytes: f.bytes, type: imageType(f.type) };
      } catch (e) {
        return { error: describeRead(e, { ...(wording ? { wording } : {}) }) };
      }
    }),
  );
  const content: ToolContent[] = [{ type: "text", text: r.text }];
  got.forEach((g, i) => {
    const label = `[image ${i + 1}: ${r.images[i]!.label}]`;
    if ("error" in g) content.push({ type: "text", text: `${label} could not be read back: ${g.error}` });
    else content.push({ type: "text", text: label }, { type: "image", data: Buffer.from(g.bytes).toString("base64"), mimeType: g.type });
  });
  return content;
}
