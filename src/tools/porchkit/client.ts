/**
 * The client for porchkit, a media relay: it reads links (posts, pages, raw text, pictures, PDFs, accounts) and looks
 * at videos (probe, subtitles, contact sheets, song recognition) on its caller's behalf. A caller reaches it with a
 * bearer token.
 *
 * The calls the looking tools make, and what they send:
 *
 *   POST /read {url, comments?, video?, offset?, wait?}   a link read (`ReadAnswer`, by `kind`); images and
 *                                                          whole texts are file keys, fetched with GET /files/<key>
 *                                                          (`speculative?` too, for a host's own look-ahead: a
 *                                                          speculative read says less, so the tools never send it)
 *   POST /media/probe {url, speculative?, wait?}           what the video is
 *   POST /media/subs  {url, lang?, wait?}                  `[mm:ss] line` text
 *   POST /media/sheet {url, every|count|scene, from?, to?, grid?, source?, wait?}
 *                                                          contact sheets (paths fetched with GET) and a text index;
 *                                                          409 needs_file: a download it needs has started
 *   GET  /media/fetch/<key>                                that download's progress
 *   POST /media/song {url, at?, wait?}                     the song a video plays; `{found: false}` when unknown
 *   GET  /files/<key>                                      a file; `?fit=model`: a picture as a model can be shown it
 *                                                          (a JPEG copy of one its API would refuse)
 *
 * `wait` is how long a request may queue for its site's request budget; `speculative` marks a request as lower
 * priority than people's (`CallOptions`). Which calls carry them is the tools' choice (index.ts, PRIORITY).
 *
 * Errors are `{error, detail, ...}`; `PorchkitError` carries them, and `describe` (text.ts) turns one into a plain
 * sentence for the model. A URL porchkit answered with (a sheet's) is fetched here with the token and never shown to
 * the model; the token and porchkit's address never appear in an error.
 *
 * A host that needs more of porchkit's API extends `Porchkit` (`call` and `json` are protected for that).
 */

export interface PorchkitClientConfig {
  /** The base URL, without a trailing slash. */
  url: string;
  token: string;
  /** How long one API call may take (default 120 s; a probe of a long video can take most of that). */
  timeoutMs?: number;
}

/** Per-call options: priority (`speculative`, `wait`) and cancellation. */
export interface CallOptions {
  /** Lower priority than people's requests; sent only where porchkit takes it (/read, /media/probe). */
  speculative?: boolean;
  /** Seconds the request may wait in its site's queue for budget (0 to 300). Lengthens the call's timeout by as much. */
  wait?: number;
  signal?: AbortSignal;
}

export const DEFAULT_TIMEOUT_MS = 120_000;

export interface Chapter {
  start: number;
  end?: number;
  title: string;
}

/** What `POST /media/probe` answers (the fields read here; porchkit may add more). */
export interface Probe {
  id: string;
  canonical_url?: string;
  extractor?: string;
  title?: string | null;
  /** The site's own text: a tweet's full text (its title is cut short), a caption, a video description. */
  description?: string | null;
  uploader?: string | null;
  uploader_id?: string | null;
  upload_date?: string | null;
  duration?: number | null;
  live_status?: string | null;
  language?: string | null;
  width?: number | null;
  height?: number | null;
  chapters?: Chapter[];
  subtitles?: string[];
  auto_captions?: string[];
  auto_caption_translations?: number;
  storyboard?: { available: boolean };
  formats?: { count?: number; video_heights?: number[]; audio?: boolean };
  cached?: boolean;
}

export interface Subs {
  id: string;
  lang: string;
  kind: string;
  lines: number;
  text: string;
  cached?: boolean;
}

export interface SheetRequest {
  url?: string;
  key?: string;
  every?: number;
  count?: number;
  scene?: boolean;
  from?: number | string;
  to?: number | string;
  grid?: string;
  source?: "auto" | "file" | "storyboard";
}

export interface SheetAnswer {
  id: string;
  source: string;
  index: string;
  sheets: { url: string; labels: string[] }[];
  /** A longer video's storyboard sheet now, and its download started for sharper sheets later. */
  fetch?: FetchStatus;
  cached?: boolean;
}

export interface FetchStatus {
  key: string;
  state: "queued" | "downloading" | "done" | "failed";
  quality?: string;
  bytes?: number;
  total?: number | null;
  url?: string;
  error?: { error: string; detail?: string; retry_after?: number; reason?: string };
}

/**
 * A recognition. `title` / `artist` are in the song's own language (`lang`), `title_en` / `artist_en` in English,
 * `title_ja` / `artist_ja` only when Japanese differs from the song's own. Every field but `found` is null when
 * Shazam does not say; `{found: false}` alone when it does not know the song.
 */
export interface SongAnswer {
  found: boolean;
  title?: string | null;
  artist?: string | null;
  lang?: string | null;
  title_en?: string | null;
  artist_en?: string | null;
  title_ja?: string | null;
  artist_ja?: string | null;
  album?: string | null;
  label?: string | null;
  released?: string | null;
  genre?: string | null;
  isrc?: string | null;
  shazam_url?: string | null;
  apple_music_url?: string | null;
  cover_url?: string | null;
  /** Where in the song the clip was heard, in seconds. */
  song_offset?: number | null;
  track_key?: string | null;
  cached?: boolean;
  /** An upload's key in the file cache. */
  key?: string;
}

// ---- POST /read (the fields read here; porchkit may add more) -------------------------------------------

export interface ReadRequest {
  url: string;
  speculative?: boolean;
  /** Posts: how many replies to include (0 to 50). */
  comments?: number;
  /** Posts: how much to say about each video. */
  video?: "auto" | "summary";
  /** Pages, raw text and PDFs: the character to start from. */
  offset?: number;
  /** Posts: fetch every picture, not only the first ten (a read of its own in porchkit's cache). */
  whole?: boolean;
  /** Seconds the read may wait for its site's budget. */
  wait?: number;
}

/** A file in porchkit's file cache (`GET /files/<key>`). */
export interface FileRef {
  key: string;
  bytes?: number;
  type?: string;
}

export interface PostAuthor {
  name?: string | null;
  handle?: string | null;
  url?: string | null;
}

export interface PostImage {
  type: "image";
  /** Null: listed, not fetched. */
  key: string | null;
  width?: number | null;
  height?: number | null;
  alt?: string | null;
}

export interface PostVideo {
  type: "video";
  duration?: number | null;
  width?: number | null;
  height?: number | null;
  /** Where `/media/*` (video_subs, video_sheet, video_song) can go on from. */
  media_url?: string | null;
  poster?: { key: string | null; width?: number | null; height?: number | null } | null;
  probe?: Probe | null;
  transcript?: { lang: string; kind: string; text: string; truncated?: boolean } | null;
  sheet?: { id: string; index?: string; sheets: { url: string; labels?: string[] }[] } | null;
  /** The song it plays, as `/media/song` answers it (a short video only); null when not asked for, too long, or failed. */
  song?: SongAnswer | null;
}

export type PostMedia = PostImage | PostVideo;

export interface Post {
  kind: "post";
  source?: string;
  via?: string;
  canonical_url?: string;
  id?: string | null;
  author?: PostAuthor | null;
  created_at?: string | null;
  text?: string | null;
  lang?: string | null;
  metrics?: Record<string, number | null> | null;
  media?: PostMedia[];
  quoted?: Post | null;
  reply_to?: { id?: string | null; url?: string | null } | null;
  comments?: Post[];
  links?: string[];
  notes?: string[];
  cached?: boolean;
}

export interface Page {
  kind: "page";
  source?: string;
  via?: string;
  canonical_url?: string;
  title?: string | null;
  byline?: string | null;
  published?: string | null;
  site_name?: string | null;
  lang?: string | null;
  markdown: string;
  /** The page's own text certainly stops at a paywall. Not `truncated`, porchkit's window. Absent or false: nothing certain was found. */
  cut_by_paywall?: boolean;
  truncated?: boolean;
  offset?: number;
  next_offset?: number | null;
  total_chars?: number | null;
  full?: FileRef | null;
  original?: FileRef | null;
  links?: string[];
  images?: { url: string; alt?: string | null }[];
  videos?: { media_url: string }[];
  notes?: string[];
  cached?: boolean;
}

export interface Raw {
  kind: "raw";
  source?: string;
  via?: string;
  canonical_url?: string;
  content_type?: string | null;
  text: string;
  truncated?: boolean;
  offset?: number;
  next_offset?: number | null;
  total_chars?: number | null;
  original?: FileRef | null;
  notes?: string[];
  cached?: boolean;
}

/**
 * A social account's profile (`kind: "account"`). Every field may be missing or null: the site says what it says,
 * and nothing fills a gap in (a count it did not give is not zero). `id` is `<site>:<the platform's stable id>`, `ids`
 * the platform's other ids by name (TikTok's `uid`, `sec_uid`). `avatar` is a picture in porchkit's file cache, never a
 * URL. `links` are the profile's own.
 */
export interface Account {
  kind: "account";
  source?: string;
  via?: string;
  canonical_url?: string;
  id?: string | null;
  ids?: Record<string, string>;
  url?: string | null;
  handle?: string | null;
  name?: string | null;
  bio?: string | null;
  avatar?: PostImage | null;
  metrics?: { followers?: number | null; following?: number | null; likes?: number | null; posts?: number | null } | null;
  verified?: boolean | null;
  private?: boolean | null;
  created_at?: string | null;
  links?: string[];
  notes?: string[];
  cached?: boolean;
}

/** A picture's own URL. `file` is the picture as received; `Porchkit.picture` fetches it as a model can be shown it. */
export interface Picture {
  kind: "image";
  source?: string;
  via?: string;
  canonical_url?: string;
  content_type?: string;
  width?: number | null;
  height?: number | null;
  file: FileRef;
  notes?: string[];
  cached?: boolean;
}

/**
 * A PDF's own URL: its text, each page under a `[page N]` line, a window at a time as a page's markdown is. The pages
 * of this window that hold no text to read (a scan, a poster) are in `pictures`.
 */
export interface Pdf {
  kind: "pdf";
  source?: string;
  via?: string;
  canonical_url?: string;
  title?: string | null;
  byline?: string | null;
  pages?: number;
  text: string;
  pictures?: { page: number; key: string }[];
  truncated?: boolean;
  offset?: number;
  next_offset?: number | null;
  total_chars?: number | null;
  full?: FileRef | null;
  original?: FileRef | null;
  notes?: string[];
  cached?: boolean;
}

/** An audio or video file's own URL, which porchkit does not download to say so: `/media/*` takes `media_url`. */
export interface MediaFile {
  kind: "media";
  source?: string;
  via?: string;
  canonical_url?: string;
  type: "audio" | "video";
  content_type?: string;
  bytes?: number | null;
  media_url: string;
  notes?: string[];
  cached?: boolean;
}

/** A torrent's page on a tracker: each field is null when the page does not give it. */
export interface Torrent {
  kind: "torrent";
  source?: string;
  via?: string;
  canonical_url?: string;
  id?: string | null;
  title?: string;
  submitter?: string | null;
  submitter_url?: string | null;
  created_at?: string | null;
  category?: string | null;
  info_hash?: string | null;
  size?: string | null;
  description?: string;
  information?: string | null;
  torrent_url?: string | null;
  notes?: string[];
  cached?: boolean;
}

export type ReadAnswer = Post | Page | Raw | Picture | Pdf | MediaFile | Torrent | Account;

/** The kinds of `ReadAnswer`: an answer of any other kind is one this client does not know. */
export const READ_KINDS: readonly ReadAnswer["kind"][] = ["post", "page", "raw", "image", "pdf", "media", "torrent", "account"];

/**
 * A file key porchkit answered with, checked before it goes into a URL path. The contract's keys are 32 lowercase
 * hex characters; this accepts a little more (a short run of URL-safe characters) and refuses anything else.
 */
export const FILE_KEY = /^[A-Za-z0-9_-]{8,128}$/;

/** A sheet's path as porchkit answers it. */
export const SHEET_PATH = /^\/media\/sheets\/[0-9a-f]{32}\/\d+\.jpg$/;

/** An error porchkit answered with (or the network's, as status 0). */
export class PorchkitError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    readonly detail: string,
    /** The whole body (409 `needs_file` carries `fetch`, 429 `reason` and `retry_after`). */
    readonly body: Record<string, unknown> = {},
    /** Seconds, from Retry-After (or the body's `retry_after`). */
    readonly retryAfter?: number,
  ) {
    super(`porchkit ${status} ${code}: ${detail}`);
  }
}

/** The priority fields of a JSON body: `speculative` only where the endpoint takes it, `wait` when given. */
function priorityFields(o: CallOptions, speculativeToo: boolean): Record<string, unknown> {
  return { ...(speculativeToo && o.speculative ? { speculative: true } : {}), ...(o.wait !== undefined ? { wait: o.wait } : {}) };
}

/** One porchkit, over `fetch` (a fake in tests). Every call carries the bearer token and a timeout. */
export class Porchkit {
  readonly timeoutMs: number;

  constructor(
    readonly cfg: PorchkitClientConfig,
    protected readonly fetchImpl: typeof fetch = fetch,
  ) {
    this.timeoutMs = cfg.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  }

  /** One request; a non-2xx answer throws `PorchkitError`. `waitSec` lengthens the timeout by the budget wait asked for. */
  protected async call(method: "GET" | "POST" | "DELETE", path: string, body?: unknown, headers: Record<string, string> = {}, signal?: AbortSignal, waitSec = 0): Promise<Response> {
    const ms = this.timeoutMs + Math.max(0, waitSec) * 1000;
    const timeout = AbortSignal.timeout(ms);
    let res: Response;
    try {
      res = await this.fetchImpl(`${this.cfg.url}${path}`, {
        method,
        headers: {
          authorization: `Bearer ${this.cfg.token}`,
          ...(body !== undefined ? { "content-type": body instanceof Uint8Array ? "application/octet-stream" : "application/json" } : {}),
          ...headers,
        },
        ...(body !== undefined ? { body: body instanceof Uint8Array ? body : JSON.stringify(body) } : {}),
        signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      });
    } catch (e) {
      if (timeout.aborted) throw new PorchkitError(0, "timeout", `no answer within ${Math.round(ms / 1000)}s`);
      // The error's text may carry the address; say only what kind of failure it was.
      const name = e instanceof Error ? e.name : "error";
      throw new PorchkitError(0, "unreachable", name === "AbortError" ? "the request was cancelled" : `a ${name} on the way there`);
    }
    if (res.ok) return res;
    let b: Record<string, unknown> = {};
    try {
      b = (await res.json()) as Record<string, unknown>;
    } catch {
      // not JSON: a proxy's error page
    }
    const ra = Number(res.headers.get("retry-after") ?? b.retry_after);
    const code = typeof b.error === "string" ? b.error : res.status === 401 ? "unauthorized" : res.status === 429 ? "rate_limited" : `http_${res.status}`;
    throw new PorchkitError(res.status, code, typeof b.detail === "string" ? b.detail : res.statusText || `HTTP ${res.status}`, b, Number.isFinite(ra) && ra > 0 ? ra : undefined);
  }

  protected async json<T>(method: "GET" | "POST" | "DELETE", path: string, body?: unknown, signal?: AbortSignal, waitSec = 0): Promise<T> {
    return (await (await this.call(method, path, body, {}, signal, waitSec)).json()) as T;
  }

  /** What a video is. */
  probe(url: string, opts: CallOptions = {}): Promise<Probe> {
    return this.json("POST", "/media/probe", { url, ...priorityFields(opts, true) }, opts.signal, opts.wait);
  }

  /** A link read; `req` carries `speculative` and `wait` itself. */
  read(req: ReadRequest, signal?: AbortSignal): Promise<ReadAnswer> {
    return this.json("POST", "/read", req, signal, req.wait);
  }

  /** A whole file from the file cache: its bytes and media type. */
  file(key: string, signal?: AbortSignal): Promise<{ bytes: Uint8Array; type: string | null }> {
    return this.kept(key, "", signal);
  }

  /** A picture from the file cache as a model can be shown it: a type its API takes, and a size it takes. */
  picture(key: string, signal?: AbortSignal): Promise<{ bytes: Uint8Array; type: string | null }> {
    return this.kept(key, "?fit=model", signal);
  }

  private async kept(key: string, query: string, signal?: AbortSignal): Promise<{ bytes: Uint8Array; type: string | null }> {
    if (!FILE_KEY.test(key)) throw new PorchkitError(0, "bad_answer", "a file key that is not porchkit's");
    const res = await this.call("GET", `/files/${encodeURIComponent(key)}${query}`, undefined, {}, signal);
    return { bytes: new Uint8Array(await res.arrayBuffer()), type: res.headers.get("content-type") };
  }

  subs(url: string, lang?: string, opts: CallOptions = {}): Promise<Subs> {
    return this.json("POST", "/media/subs", { url, ...(lang ? { lang } : {}), ...priorityFields(opts, false) }, opts.signal, opts.wait);
  }

  sheet(req: SheetRequest, opts: CallOptions = {}): Promise<SheetAnswer> {
    return this.json("POST", "/media/sheet", { ...req, ...priorityFields(opts, false) }, opts.signal, opts.wait);
  }

  /** A sheet's JPEG, by the path porchkit answered with (`/media/sheets/<id>/<n>.jpg`). */
  async sheetImage(path: string, signal?: AbortSignal): Promise<Uint8Array> {
    if (!SHEET_PATH.test(path)) throw new PorchkitError(0, "bad_answer", "a sheet path that is not porchkit's");
    return new Uint8Array(await (await this.call("GET", path, undefined, {}, signal)).arrayBuffer());
  }

  fetchStatus(key: string, signal?: AbortSignal): Promise<FetchStatus> {
    return this.json("GET", `/media/fetch/${encodeURIComponent(key)}`, undefined, signal);
  }

  /**
   * The song a video link (`url`) or a cached file (`key`) plays; `at`: where to listen, in seconds (default the
   * middle).
   */
  song(source: { url: string } | { key: string }, at?: number, opts: CallOptions = {}): Promise<SongAnswer> {
    return this.json("POST", "/media/song", { ...source, ...(at !== undefined ? { at } : {}), ...priorityFields(opts, false) }, opts.signal, opts.wait);
  }
}
