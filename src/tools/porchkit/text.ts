import { z } from "zod";
import { PorchkitError, type Probe, type SongAnswer, type Subs } from "./client.ts";

/**
 * What the looking tools say: compact text, never porchkit's JSON, and plain sentences for every failure (what
 * happened, what to do), never a status code alone, never the token or porchkit's address.
 *
 * A probe is a few lines; a subtitle track is cut at `SUBS_MAX_CHARS`, saying where and how to read on (`from` /
 * `to`, applied here to the `[mm:ss]` lines porchkit sends: its subtitles endpoint has no window, and its answer is
 * cached, so a second page costs nothing upstream). A song (`songText`) is one line, the same in read_link's video
 * lines and in video_song's answer: its names in its own language first, English (and Japanese) beside them when they
 * differ, and its Shazam track key when it is one (digits).
 *
 * WORDING. A few phrases depend on the host: who holds the token, what the requests go out through. They are a
 * `PorchkitWording`, with neutral defaults; every other sentence is the same for every host.
 */

export interface PorchkitWording {
  /** The whole sentence for a refused token (401). */
  unauthorized: string;
  /** What requests go out through: "videos are fetched through <connection>, which keeps a request budget for each site". */
  connection: string;
  /** What read_link reads through, in its description: "Read any http(s) link through <relay>: …". */
  relay: string;
  /** Appended to a song line that has a track key, after "track 123": e.g. which tool plays it. Default none. */
  trackNote?: string;
  /** The last sentence of a "busy" answer (a final 429): what to do about it. Default: tell whoever asked. */
  busy?: string;
  /** What a low-priority request is called when the budget turned it down. Default "a look-ahead". */
  lookAhead?: string;
}

export const DEFAULT_BUSY = "Tell whoever asked that it is busy right now and roughly how long, rather than trying again and again.";

/** The wording a background run starts from (`priority: "background"`): nobody is waiting on its answers. */
export const BACKGROUND_WORDING: Partial<PorchkitWording> = {
  busy: "This run is scheduled and nobody is waiting on it: the media service is busy for this site, so try it again later in this run or leave it, rather than trying again and again.",
  lookAhead: "a background request",
};

export const DEFAULT_WORDING: PorchkitWording = {
  unauthorized: "The media service refused this agent's credentials; whoever runs it needs to check its token. Nothing was fetched.",
  connection: "the media service's connection",
  relay: "the media service",
};

export const wordingOf = (w?: Partial<PorchkitWording>): PorchkitWording => ({ ...DEFAULT_WORDING, ...(w ?? {}) });

// ---- times ------------------------------------------------------------------------------------------------

/** Seconds from a number of seconds, `mm:ss` or `hh:mm:ss` (fractions allowed); undefined if neither. */
export function parseTime(v: number | string): number | undefined {
  if (typeof v === "number") return Number.isFinite(v) && v >= 0 ? v : undefined;
  const parts = v.trim().split(":");
  if (parts.length < 1 || parts.length > 3 || parts.some((p) => !/^\d+(\.\d+)?$/.test(p))) return undefined;
  // Only the last part may have a fraction, and minutes and seconds after the first part stay under 60.
  if (parts.slice(0, -1).some((p) => p.includes("."))) return undefined;
  if (parts.slice(1).some((p) => Number(p) >= 60)) return undefined;
  return parts.reduce((t, p) => t * 60 + Number(p), 0);
}

/** A time as the sheets label it: `mm:ss`, or `h:mm:ss` past an hour. */
export function timeLabel(sec: number): string {
  const t = Math.round(sec);
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const s = t % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

/** A wait, said the way a person would: "about 40 seconds", "about 3 minutes". */
export function waitLabel(sec: number): string {
  const s = Math.max(1, Math.round(sec));
  if (s < 90) return `about ${s} second${s === 1 ? "" : "s"}`;
  const m = Math.round(s / 60);
  if (m < 90) return `about ${m} minute${m === 1 ? "" : "s"}`;
  return `about ${Math.round(m / 60)} hours`;
}

// ---- errors -----------------------------------------------------------------------------------------------

/** What the model is told about a video behind a login (422 `unavailable`), before the site's own words. */
export const UNAVAILABLE =
  "This video can't be had: it is behind a login (members-only, age-restricted or private), or removed or region-locked, and videos are only ever fetched anonymously, without anyone's account. Say so plainly rather than guessing at what it shows.";

/**
 * What the model is told about a link the site refused (422 `unavailable` from `/read`: a login, or a refusal porchkit
 * cannot tell from one), before the site's own words.
 */
export const READ_UNAVAILABLE =
  "This link can't be read: links are only ever read anonymously, without anyone's account, and the site refused. It may be behind a login, private, removed or region-locked, or the site may refuse automated readers. Say so plainly rather than guessing at what it says, or at which of these it is unless the site says.";

/**
 * `READ_UNAVAILABLE` where the host has another way in (`describeRead`'s `retryHint`): read_link itself is still
 * anonymous, so "can't be read" is not yet true.
 */
export const READ_UNAVAILABLE_ANON =
  "read_link couldn't read this link: it reads anonymously, without anyone's account, and the site refused. It may be behind a login or shown only to some audiences, private, removed or region-locked, or the site may refuse automated readers.";

/**
 * What the model is told when a page is only a JavaScript shell (502 `upstream_shell` from `/read`, or an answer
 * read_link's own guard finds to be one): "Please wait…", "Enable JavaScript", a loading screen. Not a read: nothing
 * about the page or the account may be judged from it.
 */
export const READ_SHELL =
  "read_link couldn't read this link: the site sent only an empty shell that needs JavaScript to show anything (a loading or \"please wait\" screen), even once the media service had run the page's scripts. That is not what the page says: don't judge it, or whose it is, from that.";

/** What the model is told when the site answers a bot check instead of the page (502 `upstream_blocked` from `/read`). */
export const READ_BLOCKED =
  "read_link couldn't read this link: the site answered a check for automated readers (a bot check) instead of the page. That is not a login, and asking read_link again rarely helps; an ordinary browser usually opens the page.";

/** What stands above the text of a page a paywall cut (`cut_by_paywall`). */
export const CUT_BY_PAYWALL =
  "INCOMPLETE: a paywall cuts this article off. The text below is only from what the site shows for free (the article's beginning, or just its subscription offers), not the whole article. Say so when you use it, and don't guess at the rest.";

/** The codes of `/read` after which `describeRead` appends a host's `retryHint`. */
export const READ_RETRY_CODES: readonly string[] = ["unavailable", "upstream_failed", "upstream_timeout", "upstream_shell", "upstream_blocked"];

/** What the model is told when the site lists subtitles that cannot be read (502 `subs_unparsed`). */
export const SUBS_UNPARSED =
  "The site lists subtitles for this video, but they couldn't be read. Say so, without claiming the video has no subtitles, and look at it with video_sheet instead.";

/** The 429 sentence: `what` goes out through the wording's connection (`after` follows it), and why it is refused. */
function rateLimited(e: PorchkitError, w: PorchkitWording, what: string, after = ""): string {
  const wait = e.retryAfter !== undefined ? waitLabel(e.retryAfter) : "a while";
  const why =
    e.body.reason === "backoff"
      ? "the site asked it to slow down, so it is leaving that site alone for a while"
      : e.body.reason === "speculative"
        ? `that budget is more than half used, so ${w.lookAhead ?? "a look-ahead"} was turned down`
        : "that budget is used up for now";
  return `Not now: ${what} through ${w.connection}${after}, which keeps a request budget for each site, and ${why}. It should free up in ${wait}. ${w.busy ?? DEFAULT_BUSY}`;
}

const sentence = (detail: string) => detail.trim().replace(/\.?$/, ".");

/** What the model is told when a porchkit call failed. */
export function describe(e: unknown, wording?: Partial<PorchkitWording>): string {
  if (!(e instanceof PorchkitError)) return `The media service failed unexpectedly: ${e instanceof Error ? e.message : String(e)}.`;
  const w = wordingOf(wording);
  const detail = sentence(e.detail);
  switch (e.code) {
    case "unreachable":
      return `The media service could not be reached (${e.detail}). Nothing was fetched; try again later.`;
    case "timeout":
      return "The media service did not answer in time. Nothing was fetched; try again later.";
    case "unauthorized":
      return w.unauthorized;
    case "bad_request":
      return `The media service refused the request: ${detail}`;
    case "egress_refused":
      return "That link does not lead to the public internet (it, a redirect or its address is private), so it was not opened.";
    case "not_found":
      return `Not found: ${detail}`;
    case "too_large":
      return `The video is too large to fetch: ${detail}`;
    case "unavailable":
      return `${UNAVAILABLE} (The site said: ${detail})`;
    case "rate_limited":
      return rateLimited(e, w, "videos are fetched");
    case "subs_unparsed":
      // A 502 too, but not a passing failure: the track is there and cannot be read.
      return SUBS_UNPARSED;
    case "upstream_failed":
      return `The site (or the downloader) failed: ${detail} Trying again later may work.`;
    case "upstream_timeout":
      return `The site did not answer in time: ${detail} Trying again later may work.`;
    case "insufficient_storage":
      return `The media service has no room for downloads right now: ${detail} Try again later.`;
    case "needs_file":
      return `The video has to be downloaded first; its download has started. ${detail}`;
    default:
      return `The media service failed (${e.code}): ${detail}`;
  }
}

/**
 * `describe` for `POST /media/song` (video_song): a video or file with no sound (422 `no_audio`), sound that could not
 * be read (422 `audio_failed`), too large (413) or not audio or video (415), the budget (429: the video's site, or
 * Shazam's).
 */
export function describeSong(e: unknown, wording?: Partial<PorchkitWording>): string {
  if (!(e instanceof PorchkitError)) return describe(e, wording);
  const detail = sentence(e.detail);
  switch (e.code) {
    case "no_audio":
      return `There is no sound in it, so no song can be recognised (${detail.replace(/\.$/, "")}). Say so plainly.`;
    case "audio_failed":
      return `Its sound could not be read, so no song was recognised: ${detail} Say so; a different file of it may work.`;
    case "too_large":
      return `It is too large to listen to: ${detail} Nothing was recognised.`;
    case "unsupported_type":
      return `That is not a sound or video file the media service can listen to: ${detail} Nothing was recognised.`;
    case "rate_limited":
      return rateLimited(e, wordingOf(wording), "songs are recognised", " (the video's site, and Shazam)");
    default:
      return describe(e, wording);
  }
}

/** The 429 sentence for another kind of request (a host's own: "song previews are fetched", " (…)"). */
export function describeRateLimited(e: PorchkitError, wording: Partial<PorchkitWording> | undefined, what: string, after = ""): string {
  return rateLimited(e, wordingOf(wording), what, after);
}

export interface DescribeReadOptions {
  wording?: Partial<PorchkitWording>;
  /**
   * A host's other way in (a signed-in browser, say), as a sentence. With it, `unavailable`, `upstream_failed`,
   * `upstream_timeout`, `upstream_shell` and `upstream_blocked` end with it (and `unavailable` no longer says the
   * link can't be read: `READ_UNAVAILABLE_ANON`); every other code is unchanged. Never for `rate_limited`.
   */
  retryHint?: string;
}

/**
 * `describe` for `POST /read` (read_link): the same sentences, said of a link rather than a video where they differ
 * (a login wall, the budget, a type it does not read, a bot check: `READ_BLOCKED`, a JavaScript shell:
 * `READ_SHELL`, also for `empty_read`, the guard's own code for an answer with nothing in it).
 */
export function describeRead(e: unknown, opts: DescribeReadOptions = {}): string {
  if (!(e instanceof PorchkitError)) return describe(e, opts.wording);
  const detail = sentence(e.detail);
  if (opts.retryHint && READ_RETRY_CODES.includes(e.code)) {
    const said: Record<string, string> = { unavailable: `${READ_UNAVAILABLE_ANON} (The site said: ${detail})`, upstream_shell: READ_SHELL, upstream_blocked: READ_BLOCKED };
    return `${said[e.code] ?? describe(e, opts.wording)} ${opts.retryHint}`;
  }
  switch (e.code) {
    case "unavailable":
      return `${READ_UNAVAILABLE} (The site said: ${detail})`;
    case "unsupported_type": {
      // The contract names the type in `content_type`.
      const type = typeof e.body.content_type === "string" && e.body.content_type ? e.body.content_type : undefined;
      // A type it does read, in a file that does not open.
      if (e.body.opens === false) return `That link leads to a ${type === "application/pdf" ? "PDF" : "picture"} that could not be opened: ${detail} Say so rather than guessing at what is in it.`;
      return `That link leads to ${type ? `a file of type ${type}` : "a kind of file"}, which read_link does not read: it reads posts, web pages, pictures, PDFs and text files. (${detail}) Say what it is rather than guessing at what is in it.`;
    }
    case "not_found":
      return `Nothing to read there: ${detail}`;
    case "too_large":
      return `That link leads to a file too large to read: ${detail}`;
    case "upstream_shell":
      return `${READ_SHELL} Say it couldn't be read.`;
    case "upstream_blocked":
      return `${READ_BLOCKED} Say it couldn't be read, and why.`;
    case "empty_read":
      return `read_link couldn't read this link: the media service answered, but ${e.detail}. That is a failed read, not what the page says: don't judge the page, or whose it is, from it. Say it couldn't be read.`;
    case "rate_limited":
      return rateLimited(e, wordingOf(opts.wording), "links are read");
    default:
      return describe(e, opts.wording);
  }
}

// ---- probe, song, subtitles ---------------------------------------------------------------------------------

export const MAX_CHAPTERS = 40;
/** A description longer than this is cut (YouTube's run to 5000 characters, mostly links). */
export const DESCRIPTION_MAX_CHARS = 3_000;
export const SUBS_MAX_CHARS = 12_000;

const date = (d: string | null | undefined) => (d && /^\d{8}$/.test(d) ? `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6)}` : d || undefined);

const LIVE: Record<string, string> = { is_live: "live now", is_upcoming: "upcoming (not started yet)", was_live: "a recorded live stream", post_live: "a live stream that just ended (still processing)" };

/** A probe as the model reads it. */
export function probeText(p: Probe): string {
  const lines: string[] = [];
  lines.push(`Title: ${p.title?.trim() || "(untitled)"}`);
  const by = [p.uploader ? `${p.uploader}${p.uploader_id && p.uploader_id !== p.uploader ? ` (${p.uploader_id})` : ""}` : p.uploader_id, date(p.upload_date) && `uploaded ${date(p.upload_date)}`, p.extractor].filter(Boolean);
  if (by.length) lines.push(`By: ${by.join(" · ")}`);
  const len = [
    typeof p.duration === "number" ? `${timeLabel(p.duration)} (${Math.round(p.duration)}s)` : "length unknown",
    p.width && p.height ? `${p.width}x${p.height}` : undefined,
    p.language ? `language ${p.language}` : undefined,
    p.live_status && LIVE[p.live_status],
  ].filter(Boolean);
  lines.push(`Length: ${len.join(" · ")}`);
  const ch = p.chapters ?? [];
  if (ch.length) {
    const shown = ch.slice(0, MAX_CHAPTERS).map((c) => `  ${timeLabel(c.start)} ${c.title}`);
    lines.push(`Chapters (${ch.length}):`, ...shown, ...(ch.length > MAX_CHAPTERS ? [`  …and ${ch.length - MAX_CHAPTERS} more`] : []));
  }
  const subs = p.subtitles ?? [];
  const auto = p.auto_captions ?? [];
  const t = p.auto_caption_translations ?? 0;
  lines.push(
    `Subtitles: ${subs.length ? subs.join(", ") : "none"}; automatic captions: ${auto.length ? auto.join(", ") : "none"}${t ? ` (and ${t} machine translations, by name)` : ""}${subs.length || auto.length ? " — video_subs reads them" : ""}`,
  );
  const heights = p.formats?.video_heights ?? [];
  const extra = [p.storyboard?.available ? "storyboard previews (quick sheets)" : undefined, heights.length ? `video up to ${Math.max(...heights)}p` : undefined, p.formats?.audio === false ? "no audio" : undefined].filter(Boolean);
  if (extra.length) lines.push(`Has: ${extra.join(" · ")}`);
  // The post's own text: on X, TikTok or Instagram it is what the post says, beside the video.
  const desc = p.description?.trim();
  if (desc) lines.push(`Text:\n${desc.length > DESCRIPTION_MAX_CHARS ? `${desc.slice(0, DESCRIPTION_MAX_CHARS)}…(cut, ${desc.length} characters in all)` : desc}`);
  return lines.join("\n");
}

/** "title — artist", either alone when the other is missing. */
const names = (title?: string | null, artist?: string | null) => [title?.trim(), artist?.trim()].filter(Boolean).join(" — ");

/**
 * A song as the model reads it, one line: `Song (Shazam): <title> — <artist> (English: …) · <album>, <year> · heard at
 * 01:23 of the song · track 900000001<trackNote>`; `Song: Shazam does not recognise it` when it does not know it.
 */
export function songText(s: SongAnswer, opts: { trackNote?: string } = {}): string {
  if (!s.found) return "Song: Shazam does not recognise it";
  const own = names(s.title, s.artist) || "(no name given)";
  const beside = [
    ["English", names(s.title_en, s.artist_en)],
    ["Japanese", names(s.title_ja, s.artist_ja)],
  ]
    .filter(([, n]) => n && n !== own)
    .map(([k, n]) => `${k}: ${n}`);
  const parts = [`${own}${beside.length ? ` (${beside.join("; ")})` : ""}`];
  const album = [s.album?.trim(), s.released?.trim()].filter(Boolean).join(", ");
  if (album) parts.push(album);
  if (typeof s.song_offset === "number") parts.push(`heard at ${timeLabel(s.song_offset)} of the song`);
  const track = s.track_key?.trim();
  // Digits only: porchkit writes "None" for a track Shazam gave no key.
  if (track && /^\d+$/.test(track)) parts.push(`track ${track}${opts.trackNote ?? ""}`);
  return `Song (Shazam): ${parts.join(" · ")}`;
}

/** video_song's answer: the song line, then where to hear it when porchkit says. */
export function songResult(s: SongAnswer, opts: { trackNote?: string } = {}): string {
  const links = s.found ? [s.shazam_url, s.apple_music_url].filter((u): u is string => !!u && /^https:\/\//.test(u)) : [];
  return `${songText(s, opts)}${links.length ? `\nLinks: ${links.join(" ")}` : ""}`;
}

export type SubsPage = { ok: true; text: string } | { ok: false; error: string };

/** The `[mm:ss]` / `[h:mm:ss]` time a subtitle line starts at, in seconds. */
function lineTime(line: string): number | undefined {
  const m = line.match(/^\[(\d+(?::\d{1,2}){1,2}(?:\.\d+)?)\]/);
  return m ? parseTime(m[1]!) : undefined;
}

/** A track as the model reads it: a header, the lines in the window, cut at `max` characters with how to go on. */
export function subsText(s: Subs, a: { from?: number | string; to?: number | string }, max = SUBS_MAX_CHARS): SubsPage {
  const from = a.from !== undefined ? parseTime(a.from) : undefined;
  const to = a.to !== undefined ? parseTime(a.to) : undefined;
  if (a.from !== undefined && from === undefined) return { ok: false, error: `from is not a time: ${JSON.stringify(a.from)}. Use seconds, mm:ss or hh:mm:ss.` };
  if (a.to !== undefined && to === undefined) return { ok: false, error: `to is not a time: ${JSON.stringify(a.to)}. Use seconds, mm:ss or hh:mm:ss.` };
  if (from !== undefined && to !== undefined && to <= from) return { ok: false, error: `The window is empty: to (${timeLabel(to)}) must be after from (${timeLabel(from)}).` };
  const all = s.text.split("\n").filter((l) => l.trim());
  const inWindow = all.filter((l) => {
    const t = lineTime(l);
    if (t === undefined) return true;
    return (from === undefined || t >= from) && (to === undefined || t < to);
  });
  const kind = s.kind === "manual" ? "subtitles" : s.kind === "auto" || s.kind === "automatic" ? "automatic captions" : s.kind;
  const window = from !== undefined || to !== undefined ? `, ${from !== undefined ? timeLabel(from) : "start"}–${to !== undefined ? timeLabel(to) : "end"}` : "";
  const head = `${kind} (${s.lang}), ${s.lines} line(s)${window}:`;
  // Nothing at all is not the same as nothing in the window asked for: only a window can exclude lines.
  if (!all.length) return { ok: true, text: `${kind} (${s.lang}): this video's subtitles are empty.` };
  if (!inWindow.length) return { ok: true, text: `${head}\n(no lines in this window)` };
  const out: string[] = [];
  let used = head.length;
  let cut: string | undefined;
  for (const l of inWindow) {
    if (used + l.length + 1 > max && out.length) {
      cut = l;
      break;
    }
    out.push(l);
    used += l.length + 1;
  }
  if (!cut) return { ok: true, text: `${head}\n${out.join("\n")}` };
  const next = lineTime(cut);
  const more = next !== undefined ? `call video_subs again with from: "${timeLabel(next)}"${to !== undefined ? ` (and the same to)` : ""} to read on` : "the rest did not fit";
  return { ok: true, text: `${head}\n${out.join("\n")}\n…(cut here at ${max} characters, ${inWindow.length - out.length} more line(s); ${more})` };
}

// ---- contact sheets: the arguments --------------------------------------------------------------------------

/** The most frames one video_sheet call takes: 4 sheets of the default 4×4 grid. */
export const SHEET_MAX_FRAMES = 64;
/** A sheet's long edge, in pixels, at most. */
export const SHEET_EDGE = 1536;
/** Columns or rows of a sheet, at most. */
export const GRID_MAX = 8;
export const DEFAULT_GRID = { cols: 4, rows: 4 };

export interface SheetArgs {
  every?: number;
  count?: number;
  scene?: boolean;
  from?: number | string;
  to?: number | string;
  grid?: string;
}

/** video_sheet's arguments, checked: the spacing, the window in seconds, the grid (`gridGiven`: named by the call). */
export type SheetPlan =
  | { ok: true; every?: number; count?: number; scene: boolean; from?: number; to?: number; grid: { cols: number; rows: number }; gridGiven: boolean }
  | { ok: false; error: string };

/**
 * Check video_sheet's arguments, whatever the video: two spacings at once, a bad time or window, a grid out of range,
 * a count over the cap, and an `every` over a window that would take more than the cap.
 */
export function sheetPlan(a: SheetArgs): SheetPlan {
  const fail = (error: string): SheetPlan => ({ ok: false, error });
  const given = [a.every !== undefined && "every", a.count !== undefined && "count", a.scene === true && "scene: true"].filter(Boolean) as string[];
  if (given.length > 1) return fail(`Give one spacing, not ${given.join(" and ")}: every (seconds between frames), count (frames spread evenly) or scene: true (a frame at each scene change).`);
  if (a.every !== undefined && (!(a.every > 0) || !Number.isFinite(a.every))) return fail("every must be a positive number of seconds.");
  if (a.count !== undefined) {
    if (!Number.isInteger(a.count) || a.count < 1) return fail("count must be a whole number of frames, at least 1.");
    if (a.count > SHEET_MAX_FRAMES) return fail(`count is at most ${SHEET_MAX_FRAMES} frames. For more detail, sheet a window (from/to) at a time.`);
  }
  let from: number | undefined;
  let to: number | undefined;
  if (a.from !== undefined) {
    from = parseTime(a.from);
    if (from === undefined) return fail(`from is not a time: ${JSON.stringify(a.from)}. Use seconds, mm:ss or hh:mm:ss.`);
  }
  if (a.to !== undefined) {
    to = parseTime(a.to);
    if (to === undefined) return fail(`to is not a time: ${JSON.stringify(a.to)}. Use seconds, mm:ss or hh:mm:ss.`);
  }
  if (from !== undefined && to !== undefined && to <= from) return fail(`The window is empty: to (${timeLabel(to)}) must be after from (${timeLabel(from)}).`);
  if (a.every !== undefined && from !== undefined && to !== undefined) {
    const n = Math.floor((to - from - 0.0005) / a.every) + 1;
    if (n > SHEET_MAX_FRAMES) {
      const least = Math.ceil(((to - from) / SHEET_MAX_FRAMES) * 10) / 10;
      return fail(`every ${a.every}s from ${timeLabel(from)} to ${timeLabel(to)} is ${n} frames, more than ${SHEET_MAX_FRAMES}. Use a larger every (at least ${least}s here), or a narrower window.`);
    }
  }
  let grid = DEFAULT_GRID;
  if (a.grid !== undefined) {
    const m = a.grid.trim().match(/^(\d+)\s*[x×*]\s*(\d+)$/i);
    if (!m) return fail(`grid is columns × rows, e.g. "4x4", not ${JSON.stringify(a.grid)}.`);
    grid = { cols: Number(m[1]), rows: Number(m[2]) };
    if (grid.cols < 1 || grid.rows < 1 || grid.cols > GRID_MAX || grid.rows > GRID_MAX) return fail(`grid columns and rows are each 1 to ${GRID_MAX}.`);
  }
  return {
    ok: true,
    ...(a.every !== undefined ? { every: a.every } : {}),
    ...(a.count !== undefined ? { count: a.count } : {}),
    scene: a.scene === true,
    ...(from !== undefined ? { from } : {}),
    ...(to !== undefined ? { to } : {}),
    grid,
    gridGiven: a.grid !== undefined,
  };
}

/** What video_sheet does, in its description. */
export const SHEET_DESCRIPTION =
  "frames tiled in order, each with its time (mm:ss) under it, plus an index (duration, resolution, each sheet's frames' times). " +
  "Spacing, at most one of: `every` (seconds between frames), `count` (frames spread evenly), `scene: true` (the start and a frame at each scene change); none: a count chosen from the length (16 for a short clip, more for a long one). " +
  `\`from\` / \`to\` sheet only that window: to look closer at a part, give its window and a smaller \`every\` rather than sheeting the whole video again. At most ${SHEET_MAX_FRAMES} frames per call; more is refused with how to narrow it. ` +
  `Each sheet is \`grid\` (columns x rows, default ${DEFAULT_GRID.cols}x${DEFAULT_GRID.rows}) frames, at most ${SHEET_EDGE} px on its long edge.`;

const time = z.union([z.number().nonnegative(), z.string()]);
/** video_sheet's spacing, window and grid. */
export const sheetSchema = {
  every: z.number().positive().optional().describe("Seconds between frames, e.g. 10, or 0.5 inside a short window"),
  count: z.number().int().positive().optional().describe(`How many frames, spread evenly (at most ${SHEET_MAX_FRAMES})`),
  scene: z.boolean().optional().describe("true: a frame at each scene change (cut) instead"),
  from: time.optional().describe('Start of the window: seconds, or "mm:ss" / "hh:mm:ss" (default: the start)'),
  to: time.optional().describe("End of the window, as from (default: the end)"),
  grid: z.string().optional().describe(`Columns x rows per sheet, e.g. "4x4" (default), "3x2"; each 1 to ${GRID_MAX}`),
};
