import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { z } from "zod";
import { textOf, type ToolDef, type ToolResult } from "../src/tool.ts";
import {
  describe as describeError,
  describeRead,
  emptyRead,
  Porchkit,
  PorchkitError,
  porchkitTools,
  CUT_BY_PAYWALL,
  READ_BLOCKED,
  READ_SHELL,
  renderRead,
  sheetPlan,
  shellText,
  songText,
  subsText,
  type PorchkitToolsConfig,
  type ReadAnswer,
} from "../src/tools/porchkit/index.ts";

// A one-pixel JPEG's bytes stand in for every image the fake serves.
const JPEG = Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0, 0x10, 0x4a, 0x46, 0x49, 0x46, 0, 1, 0xff, 0xd9]);
const KEY = "0123456789abcdef0123456789abcdef";
const SHEET_ID = "fedcba9876543210fedcba9876543210";
const TOKEN = "test-token";

const VIDEO = "https://video.example.com/watch/abc";
const POST = "https://social.example.com/post/1";
const PAGE = "https://news.example.com/article";
const SHELL = "https://app.example.com/shell";
const EMPTY = "https://app.example.com/empty";
const BUSY = "https://busy.example.com/v";
const WALL = "https://wall.example.com/v";
const BLOCKED = "https://wall.example.com/robot";
const VIDEO_PAGE = "https://video.example.com/page-with-only-a-video";
const GALLERY = "https://photos.example.com/gallery";
const READ_ON = "https://news.example.com/long";
const CJK_PAGE = "https://news.example.jp/short";
const SIGNED = "https://signed.example.com/s/";

interface Call {
  method: string;
  path: string;
  body: Record<string, unknown>;
  authed: boolean;
}

/** A fake porchkit: the read and media calls the tools make, with their bodies recorded. */
class FakePorchkit {
  calls: Call[] = [];
  server = Bun.serve({ port: 0, fetch: (req) => this.handle(req) });
  /** Sheets answer 409 needs_file until the download it started is asked about this many times. */
  needsFile = 0;
  get url() {
    return `http://127.0.0.1:${this.server.port}`;
  }
  of(path: string) {
    return this.calls.filter((c) => c.path === path);
  }
  async handle(req: Request): Promise<Response> {
    const u = new URL(req.url);
    const text = req.method === "POST" ? await req.text() : "";
    const body = (text ? JSON.parse(text) : {}) as Record<string, unknown>;
    const authed = req.headers.get("authorization") === `Bearer ${TOKEN}`;
    this.calls.push({ method: req.method, path: u.pathname, body, authed });
    if (!authed) return Response.json({ error: "unauthorized", detail: "no valid bearer token" }, { status: 401 });
    const url = body.url as string | undefined;
    if (url === BUSY) return Response.json({ error: "rate_limited", detail: "budget used", reason: "budget" }, { status: 429, headers: { "retry-after": "180" } });
    if (url === WALL) return Response.json({ error: "unavailable", detail: "members only" }, { status: 422 });
    if (url === BLOCKED) return Response.json({ error: "upstream_blocked", detail: "the site answered a bot check" }, { status: 502 });
    switch (u.pathname) {
      case "/read":
        return Response.json(this.read(url!));
      case "/media/probe":
        return Response.json({ id: "x:abc", extractor: "example", title: "An example clip", uploader: "Example Channel", upload_date: "20260101", duration: 75, width: 1280, height: 720, subtitles: ["en"], auto_captions: [] });
      case "/media/subs":
        return Response.json({ id: "x:abc", lang: "en", kind: "manual", lines: 3, text: "[00:01] One.\n[00:05] Two.\n[01:10] Three.\n" });
      case "/media/sheet":
        if (this.needsFile > 0) return Response.json({ error: "needs_file", detail: "downloading", fetch: { key: KEY, state: "queued" } }, { status: 409 });
        return Response.json({ id: SHEET_ID, source: "file", index: "video: An example clip · 01:15\nsheet-01.jpg: 00:00 00:05 …", sheets: [{ url: `/media/sheets/${SHEET_ID}/1.jpg`, labels: ["00:00"] }] });
      case "/media/song":
        return Response.json({ found: true, title: "Example Song", artist: "Example Band", album: "Examples", released: "2024", song_offset: 83, track_key: "900000001", shazam_url: "https://shazam.example.com/t/1" });
    }
    if (u.pathname.startsWith("/media/fetch/")) {
      this.needsFile--;
      return Response.json({ key: KEY, state: this.needsFile > 0 ? "downloading" : "done", bytes: 1_000_000, total: 2_000_000 });
    }
    if (u.pathname.startsWith("/media/sheets/") || u.pathname.startsWith("/files/")) return new Response(JPEG, { headers: { "content-type": "image/jpeg" } });
    return Response.json({ error: "not_found", detail: "no such path" }, { status: 404 });
  }
  read(url: string): ReadAnswer {
    if (url === POST)
      return {
        kind: "post",
        source: "x",
        canonical_url: POST,
        author: { name: "Example Person", handle: "@example" },
        created_at: "2026-11-14T09:30:00Z",
        text: "Look at this clip.",
        media: [
          { type: "image", key: KEY, width: 800, height: 600, alt: "a cat" },
          { type: "video", duration: 75, media_url: VIDEO, poster: { key: KEY }, song: { found: true, title: "Example Song", artist: "Example Band", track_key: "900000001" } },
        ],
      };
    if (url === SHELL) return { kind: "page", canonical_url: SHELL, title: "", markdown: "Please wait...\nLoading..." };
    if (url === VIDEO_PAGE) return { kind: "page", canonical_url: VIDEO_PAGE, title: "A clip", markdown: "", videos: [{ media_url: VIDEO }] };
    if (url === GALLERY) return { kind: "page", canonical_url: GALLERY, title: null, markdown: "Gallery", images: [{ url: "https://photos.example.com/1.jpg" }], links: ["https://photos.example.com/next"] };
    if (url === READ_ON) return { kind: "page", canonical_url: READ_ON, title: null, markdown: "The end.", offset: 9000, total_chars: 9008 };
    if (url === CJK_PAGE) return { kind: "page", canonical_url: CJK_PAGE, title: null, markdown: "本日休業します。" };
    if (url === EMPTY) return { kind: "page", canonical_url: EMPTY, title: null, markdown: "  " };
    return { kind: "page", canonical_url: PAGE, title: "An example article", markdown: "The first part of the article.", truncated: true, next_offset: 30, total_chars: 90 };
  }
}

let fake: FakePorchkit;
beforeEach(() => {
  fake = new FakePorchkit();
});
afterEach(() => {
  fake.server.stop(true);
});

const tools = (cfg: Partial<PorchkitToolsConfig> = {}) => porchkitTools({ url: fake.url, token: TOKEN, ...cfg });
const tool = (name: string, cfg: Partial<PorchkitToolsConfig> = {}) => tools(cfg).tools.find((t) => t.name === name) as ToolDef<Record<string, unknown>>;
const call = (name: string, args: Record<string, unknown>, cfg: Partial<PorchkitToolsConfig> = {}): Promise<ToolResult> => tool(name, cfg).handler(args);
const images = (r: ToolResult) => r.content.filter((c) => c.type === "image");

describe("the bundle", () => {
  test("every tool by default, only those named otherwise; named `porchkit` unless the host names it", () => {
    expect(tools().tools.map((t) => t.name)).toEqual(["read_link", "video_probe", "video_subs", "video_sheet", "video_song"]);
    expect(tools({ tools: ["read_link", "video_sheet"] }).tools.map((t) => t.name)).toEqual(["read_link", "video_sheet"]);
    expect(tools().serverName).toBe("porchkit");
    expect(tools({ serverName: "media" }).serverName).toBe("media");
  });

  test("a client or a URL and token is needed", () => {
    expect(() => porchkitTools({})).toThrow(/client/);
    expect(porchkitTools({ client: new Porchkit({ url: fake.url, token: TOKEN }) }).tools).toHaveLength(5);
  });
});

describe("read_link", () => {
  test("a post: text, then each image as an image block after a line naming it; nothing of porchkit's paths", async () => {
    const r = await call("read_link", { url: POST });
    expect(r.isError).toBeFalsy();
    const t = textOf(r);
    expect(t).toStartWith("Post on X by Example Person (@example), 2026-11-14 09:30 UTC");
    expect(t).toContain("Image 1: image 1 (800x600, alt: \"a cat\")");
    expect(t).toContain("Song (Shazam): Example Song — Example Band · track 900000001");
    expect(t).toContain(`video_song (the song it plays, heard at another point with at) with url: ${VIDEO}`);
    expect(images(r)).toHaveLength(2);
    expect(images(r)[0]).toEqual({ type: "image", data: Buffer.from(JPEG).toString("base64"), mimeType: "image/jpeg" });
    expect(JSON.stringify(r)).not.toContain("/files/");
    expect(fake.of("/read")[0]!.body).toEqual({ url: POST });
    expect(fake.calls.every((c) => c.authed)).toBe(true);
  });

  test("a cut page says how to read on, and the host's note after it", async () => {
    const t = textOf(await call("read_link", { url: PAGE }, { readOnNote: "Or keep the whole text elsewhere." }));
    expect(t).toContain("…(cut at character 30 of 90. To read on, call read_link again with offset: 30 (free: it comes from the cache). Or keep the whole text elsewhere.)");
  });

  test("an article a paywall cut says so above its text, in every window; one that is not says nothing", () => {
    const page = { kind: "page" as const, title: "An example article", canonical_url: PAGE, markdown: "The first paragraph." };
    const cut = renderRead({ ...page, cut_by_paywall: true }).text;
    expect(cut.indexOf(CUT_BY_PAYWALL)).toBeGreaterThan(cut.indexOf("An example article"));
    expect(cut.indexOf(CUT_BY_PAYWALL)).toBeLessThan(cut.indexOf("The first paragraph."));
    expect(renderRead({ ...page, cut_by_paywall: true, offset: 9000 }).text).toContain(CUT_BY_PAYWALL);
    expect(renderRead({ ...page, cut_by_paywall: false }).text).toBe(renderRead(page).text);
    expect(renderRead(page).text).not.toContain("INCOMPLETE");
    // Cut to nothing: still a page that says it is cut, not an empty read.
    const bare = { kind: "page" as const, title: null, markdown: "", cut_by_paywall: true };
    expect(emptyRead(bare)).toBeNull();
    expect(renderRead(bare).text).toContain(CUT_BY_PAYWALL);
  });

  test("a site's bot check is said to be one, not a login; the host's hint follows", async () => {
    const r = await call("read_link", { url: BLOCKED });
    expect(r.isError).toBe(true);
    expect(textOf(r)).toBe(`${READ_BLOCKED} Say it couldn't be read, and why.`);
    expect(textOf(await call("read_link", { url: BLOCKED }, { retryHint: "Try another way in." }))).toBe(`${READ_BLOCKED} Try another way in.`);
  });

  test("an answer that is only a JavaScript shell, or empty, is an error, never a page; the host's hint follows", async () => {
    const shell = await call("read_link", { url: SHELL });
    expect(shell.isError).toBe(true);
    expect(textOf(shell)).toBe(`${READ_SHELL} Say it couldn't be read.`);
    expect(textOf(await call("read_link", { url: SHELL }, { retryHint: "Try another way in." }))).toBe(`${READ_SHELL} Try another way in.`);
    const empty = await call("read_link", { url: EMPTY });
    expect(empty.isError).toBe(true);
    expect(textOf(empty)).toStartWith("read_link couldn't read this link: the media service answered, but it holds no text.");
  });

  test("the host's join answers in porchkit's place, and is given the request; onAnswer hears what was used", async () => {
    const asked: unknown[] = [];
    const used: string[] = [];
    const r = await call("read_link", { url: PAGE, offset: 30 }, { join: { read: async (req) => (asked.push(req), fake.read(PAGE)) }, onAnswer: (a) => used.push(`${a.via} ${a.url}`) });
    expect(r.isError).toBeFalsy();
    expect(asked).toEqual([{ url: PAGE, offset: 30 }]);
    expect(fake.of("/read")).toHaveLength(0);
    expect(used).toEqual([`read ${PAGE}`]);
  });

  test("an aborted call is not reported as used", async () => {
    const ctl = new AbortController();
    const used: string[] = [];
    await call("read_link", { url: PAGE }, { join: { read: async () => (ctl.abort(), fake.read(PAGE)) }, signal: () => ctl.signal, onAnswer: (a) => used.push(a.url) });
    expect(used).toEqual([]);
  });

  test("what the guard lets through renders as before: a titled video page with no text, a gallery, a read-on's end, a short CJK page", async () => {
    for (const [url, offset] of [[VIDEO_PAGE, 0], [GALLERY, 0], [READ_ON, 9000], [CJK_PAGE, 0]] as const) {
      const r = await call("read_link", { url, ...(offset ? { offset } : {}) });
      expect(r.isError).toBeFalsy();
      expect(textOf(r)).toBe(renderRead(fake.read(url)).text);
    }
    expect(textOf(await call("read_link", { url: VIDEO_PAGE }))).toContain(`Videos on the page: ${VIDEO}`);
  });

  test("errors are sentences, in the host's wording", async () => {
    const busy = textOf(await call("read_link", { url: BUSY }, { wording: { connection: "the relay's connection" } }));
    expect(busy).toStartWith("Not now: links are read through the relay's connection, which keeps a request budget for each site, and that budget is used up for now. It should free up in about 3 minutes.");
    const bad = await porchkitTools({ url: fake.url, token: "wrong", wording: { unauthorized: "Refused: check the token." } })
      .tools.find((t) => t.name === "read_link")!
      .handler({ url: PAGE });
    expect(textOf(bad)).toBe("Refused: check the token.");
    expect(textOf(await call("read_link", { url: WALL }, { retryHint: "Try another way in." }))).toMatch(/^read_link couldn't read this link: it reads anonymously.* It may be behind a login.*\(The site said: members only\.?\) Try another way in\.$/);
  });

  test("nothing leaks porchkit's address or the token when it cannot be reached", async () => {
    const r = await porchkitTools({ url: "http://127.0.0.1:1", token: TOKEN }).tools[0]!.handler({ url: PAGE });
    expect(r.isError).toBe(true);
    expect(textOf(r)).toStartWith("The media service could not be reached");
    expect(textOf(r)).not.toContain("127.0.0.1");
    expect(textOf(r)).not.toContain(TOKEN);
  });
});

describe("the video tools", () => {
  test("video_probe: a few lines; the join hook and onAnswer", async () => {
    const used: string[] = [];
    const t = textOf(await call("video_probe", { url: VIDEO }, { onAnswer: (a) => used.push(a.via) }));
    expect(t).toStartWith("Title: An example clip\nBy: Example Channel · uploaded 2026-01-01 · example\nLength: 01:15 (75s) · 1280x720");
    expect(used).toEqual(["probe"]);
    expect(fake.of("/media/probe")[0]!.body).toEqual({ url: VIDEO });
    await call("video_probe", { url: VIDEO }, { join: { probe: async () => ({ id: "x:abc", title: "Joined" }) } });
    expect(fake.of("/media/probe")).toHaveLength(1);
  });

  test("video_subs: a window of lines", async () => {
    expect(textOf(await call("video_subs", { url: VIDEO, from: "00:02", to: "1:00" }))).toBe("subtitles (en), 3 line(s), 00:02–01:00:\n[00:05] Two.");
  });

  test("video_sheet: the sheets as images with the index, never their paths; arguments checked first", async () => {
    const r = await call("video_sheet", { url: VIDEO, count: 4, grid: "2x2" });
    expect(textOf(r)).toEndWith("1 sheet(s), in order:");
    expect(images(r)).toHaveLength(1);
    expect(JSON.stringify(r)).not.toContain("/media/sheets/");
    expect(fake.of("/media/sheet")[0]!.body).toEqual({ url: VIDEO, count: 4, grid: "2x2" });
    expect(textOf(await call("video_sheet", { url: VIDEO, every: 5, count: 4 }))).toStartWith("Give one spacing, not every and count");
    expect(textOf(await call("video_sheet", {}))).toBe("Give the video's url.");
    expect(fake.of("/media/sheet")).toHaveLength(1);
  });

  test("video_sheet: a 409 needs_file is waited for, then asked again", async () => {
    fake.needsFile = 2;
    const r = await call("video_sheet", { url: VIDEO, scene: true }, { sheetWaitMs: 10_000 });
    expect(images(r)).toHaveLength(1);
    expect(fake.of("/media/sheet")).toHaveLength(2);
  });

  test("video_song: the song line and its links; `at` checked", async () => {
    const t = textOf(await call("video_song", { url: VIDEO, at: "1:00" }, { wording: { trackNote: " (another tool plays it)" } }));
    expect(t).toBe("Song (Shazam): Example Song — Example Band · Examples, 2024 · heard at 01:23 of the song · track 900000001 (another tool plays it)\nLinks: https://shazam.example.com/t/1");
    expect(fake.of("/media/song")[0]!.body).toEqual({ url: VIDEO, at: 60 });
    expect(textOf(await call("video_song", { url: VIDEO, at: "soon" }))).toBe('at is not a time: "soon". Use seconds or mm:ss.');
  });
});

describe("priority", () => {
  test("interactive sends requests as they are; background sends wait on every call, and speculative only on the probe", async () => {
    const bg: Partial<PorchkitToolsConfig> = { priority: "background", backgroundWaitSec: 90 };
    for (const name of ["read_link", "video_probe", "video_subs", "video_sheet", "video_song"]) await call(name, { url: name === "read_link" ? PAGE : VIDEO }, bg);
    expect(fake.of("/read")[0]!.body).toEqual({ url: PAGE, wait: 90 });
    expect(fake.of("/media/probe")[0]!.body).toEqual({ url: VIDEO, speculative: true, wait: 90 });
    expect(fake.of("/media/subs")[0]!.body).toEqual({ url: VIDEO, wait: 90 });
    expect(fake.of("/media/sheet")[0]!.body).toEqual({ url: VIDEO, wait: 90 });
    expect(fake.of("/media/song")[0]!.body).toEqual({ url: VIDEO, wait: 90 });
    fake.calls = [];
    for (const name of ["read_link", "video_probe", "video_subs", "video_sheet", "video_song"]) await call(name, { url: name === "read_link" ? PAGE : VIDEO });
    expect(fake.calls.filter((c) => c.method === "POST").map((c) => c.body)).toEqual([{ url: PAGE }, { url: VIDEO }, { url: VIDEO }, { url: VIDEO }, { url: VIDEO }]);
  });

  test("a host's join is given the request with the background fields: read without speculative, the probe with it", async () => {
    const reads: unknown[] = [];
    const probes: unknown[] = [];
    const join = { read: async (req: unknown) => (reads.push(req), fake.read(PAGE)), probe: async (url: string, o: unknown) => (probes.push([url, o]), { id: "x", title: "Joined" }) };
    await call("read_link", { url: PAGE }, { priority: "background", join });
    await call("video_probe", { url: VIDEO }, { priority: "background", join });
    expect(reads).toEqual([{ url: PAGE, wait: 120 }]);
    expect(probes).toEqual([[VIDEO, { speculative: true, wait: 120 }]]);
  });

  test("a busy answer is worded for a scheduled run in background, for whoever asked otherwise", async () => {
    const bg = textOf(await call("video_probe", { url: BUSY }, { priority: "background" }));
    expect(bg).toEndWith("It should free up in about 3 minutes. This run is scheduled and nobody is waiting on it: the media service is busy for this site, so try it again later in this run or leave it, rather than trying again and again.");
    expect(textOf(await call("video_probe", { url: BUSY }))).toEndWith("Tell whoever asked that it is busy right now and roughly how long, rather than trying again and again.");
    expect(textOf(await call("video_probe", { url: BUSY }, { priority: "background", wording: { busy: "Leave it." } }))).toEndWith("Leave it.");
  });

  test("the client's timeout grows by the wait asked for", async () => {
    const slow = Bun.serve({ port: 0, fetch: async () => (await Bun.sleep(600), Response.json({ id: "x", title: "Slow" })) });
    try {
      const c = new Porchkit({ url: `http://127.0.0.1:${slow.port}`, token: TOKEN, timeoutMs: 200 });
      const e = await c.probe(VIDEO).catch((x: unknown) => x);
      expect(e).toBeInstanceOf(PorchkitError);
      expect((e as PorchkitError).code).toBe("timeout");
      expect((await c.probe(VIDEO, { wait: 1 })).title).toBe("Slow");
    } finally {
      slow.stop(true);
    }
  });
});

describe("another source for a video tool", () => {
  const sources: PorchkitToolsConfig["video"] = {
    video_sheet: {
      sources: [{ arg: "file", schema: { file: z.string().optional() }, extra: { later: z.boolean().optional() }, handle: async (a, plan) => ({ content: [{ type: "text", text: `sheet of ${String(a.file)}: ${JSON.stringify(plan)}` }] }) }],
    },
    video_song: { sources: [{ arg: "file", schema: { file: z.string().optional() }, handle: async (a, c) => ({ content: [{ type: "text", text: `song of ${String(a.file)} at ${String(c.at)}` }] }) }], oneOf: "One of url or file, please." },
  };

  test("a whole-call source: its schema is offered; a call names exactly one source; shared checks run before its handler", async () => {
    expect(Object.keys(tool("video_sheet", { video: sources }).inputSchema)).toEqual(["url", "file", "every", "count", "scene", "from", "to", "grid", "source", "later"]);
    expect(textOf(await call("video_sheet", { file: "a.mp4", count: 4 }, { video: sources }))).toBe(`sheet of a.mp4: {"ok":true,"count":4,"scene":false,"grid":{"cols":4,"rows":4},"gridGiven":false}`);
    expect(textOf(await call("video_sheet", { file: "a.mp4", url: VIDEO }, { video: sources }))).toBe("Give exactly one of url or file.");
    expect(textOf(await call("video_sheet", { file: "a.mp4", from: "x" }, { video: sources }))).toStartWith("from is not a time");
    expect(textOf(await call("video_song", { file: "a.mp3", at: 30 }, { video: sources }))).toBe("song of a.mp3 at 30");
    expect(textOf(await call("video_song", {}, { video: sources }))).toBe("One of url or file, please.");
    expect(fake.calls).toHaveLength(0);
  });

  /** A source resolving `clip` to VIDEO (or refusing "gone"), recording the tools that asked. */
  const resolving = (asked: string[]) => {
    const s = {
      arg: "clip",
      schema: { clip: z.string().optional() },
      resolve: async (a: Record<string, unknown>, ctx: { tool: string }) => (asked.push(ctx.tool), a.clip === "gone" ? { content: [{ type: "text" as const, text: "No such clip." }], isError: true } : VIDEO),
    };
    return { video_probe: { sources: [s] }, video_subs: { sources: [s] }, video_sheet: { sources: [s] }, video_song: { sources: [s] } };
  };

  test("a resolving source: probe, subs, sheet and song go on with its URL on their own path (join, onAnswer, priority)", async () => {
    const asked: string[] = [];
    const used: unknown[] = [];
    const cfg: Partial<PorchkitToolsConfig> = { video: resolving(asked), priority: "background", onAnswer: (a) => used.push({ url: a.url, source: a.source }) };
    expect(textOf(await call("video_probe", { clip: "c1" }, cfg))).toStartWith("Title: An example clip");
    expect(textOf(await call("video_subs", { clip: "c1", to: "1:00" }, cfg))).toBe("subtitles (en), 3 line(s), start–01:00:\n[00:01] One.\n[00:05] Two.");
    expect(images(await call("video_sheet", { clip: "c1", count: 4 }, cfg))).toHaveLength(1);
    expect(textOf(await call("video_song", { clip: "c1", at: 10 }, cfg))).toStartWith("Song (Shazam): Example Song");
    expect(asked).toEqual(["video_probe", "video_subs", "video_sheet", "video_song"]);
    expect(fake.of("/media/probe")[0]!.body).toEqual({ url: VIDEO, speculative: true, wait: 120 });
    expect(fake.of("/media/subs")[0]!.body).toEqual({ url: VIDEO, wait: 120 });
    expect(fake.of("/media/sheet")[0]!.body).toEqual({ url: VIDEO, count: 4, wait: 120 });
    expect(fake.of("/media/song")[0]!.body).toEqual({ url: VIDEO, at: 10, wait: 120 });
    expect(used).toEqual([{ url: VIDEO, source: { argument: "clip", value: "c1" } }]);
  });

  test("a resolving source's error is the answer; its own checks first; nothing reaches porchkit", async () => {
    const asked: string[] = [];
    const cfg = { video: resolving(asked) };
    for (const name of ["video_probe", "video_subs", "video_sheet", "video_song"]) expect(textOf(await call(name, { clip: "gone" }, cfg))).toBe("No such clip.");
    expect(textOf(await call("video_sheet", { clip: "c1", every: 1, count: 2 }, cfg))).toStartWith("Give one spacing");
    expect(textOf(await call("video_probe", { clip: "c1", url: VIDEO }, cfg))).toBe("Give exactly one of url or clip.");
    expect(asked).toHaveLength(4);
    expect(fake.calls).toHaveLength(0);
  });
});

describe("signedLink", () => {
  const signed: string[] = [];
  const cfg = (): Partial<PorchkitToolsConfig> => ({
    signedLink: {
      argument: "asset",
      describe: "Or: an asset id the host can turn into a short-lived link",
      sign: async (id, ctx) => {
        signed.push(`${ctx.tool} ${id}`);
        if (id === "private") throw new Error("not visible here");
        return id === "odd" ? "ftp://nope" : `${SIGNED}${id}`;
      },
    },
  });
  beforeEach(() => {
    signed.length = 0;
  });

  test("every video tool takes the argument, read_link does not", () => {
    for (const name of ["video_probe", "video_subs", "video_sheet", "video_song"]) expect(Object.keys(tool(name, cfg()).inputSchema)).toContain("asset");
    expect(Object.keys(tool("read_link", cfg()).inputSchema)).not.toContain("asset");
  });

  test("probe, subs, sheet and song sign the id and send the link as the url", async () => {
    await call("video_probe", { asset: "a1" }, cfg());
    await call("video_subs", { asset: "a1", lang: "en" }, cfg());
    expect(images(await call("video_sheet", { asset: "a1", scene: true }, cfg()))).toHaveLength(1);
    await call("video_song", { asset: "a1" }, cfg());
    expect(signed).toEqual(["video_probe a1", "video_subs a1", "video_sheet a1", "video_song a1"]);
    expect(fake.of("/media/probe")[0]!.body).toEqual({ url: `${SIGNED}a1` });
    expect(fake.of("/media/subs")[0]!.body).toEqual({ url: `${SIGNED}a1`, lang: "en" });
    expect(fake.of("/media/sheet")[0]!.body).toEqual({ url: `${SIGNED}a1`, scene: true });
    expect(fake.of("/media/song")[0]!.body).toEqual({ url: `${SIGNED}a1` });
  });

  test("a refused or odd signing is an error, and nothing is looked at", async () => {
    expect(textOf(await call("video_probe", { asset: "private" }, cfg()))).toBe("No link could be had for that asset (not visible here), so nothing was looked at.");
    expect(textOf(await call("video_song", { asset: "odd" }, cfg()))).toBe("No link could be had for that asset, so nothing was looked at.");
    expect(textOf(await call("video_subs", {}, cfg()))).toBe("Give exactly one of url or asset.");
    expect(fake.calls).toHaveLength(0);
  });
});

describe("text", () => {
  test("shellText: a shell's own words and little else; a sentence of its own is a page", () => {
    expect(shellText("Please wait...")).toBe(true);
    expect(shellText("Enable JavaScript to run this app.")).toBe(true);
    expect(shellText("Coming soon... please wait for our launch party next week")).toBe(false);
    expect(shellText("A real article about waiting, long enough to be a page of its own.")).toBe(false);
  });

  test("emptyRead: posts and accounts never; raw text never by its length; a titled short page is a page", () => {
    expect(emptyRead({ kind: "raw", text: "{}" })).toBeNull();
    expect(emptyRead({ kind: "page", title: "Short", markdown: "Hi." })).toBeNull();
    expect(emptyRead({ kind: "page", title: null, markdown: "Hi." })?.code).toBe("empty_read");
    expect(emptyRead({ kind: "page", title: "Just a moment...", markdown: "" })?.code).toBe("upstream_shell");
    expect(emptyRead({ kind: "post", text: "" })).toBeNull();
  });

  test("describe: neutral wording by default", () => {
    expect(describeError(new PorchkitError(401, "unauthorized", "x"))).toBe("The media service refused this agent's credentials; whoever runs it needs to check its token. Nothing was fetched.");
    expect(describeRead(new PorchkitError(415, "unsupported_type", "binary", { content_type: "application/pdf" }))).toStartWith("That link leads to a file of type application/pdf, which read_link does not read");
  });

  test("songText without a track note; subsText cuts with where to read on", () => {
    expect(songText({ found: false })).toBe("Song: Shazam does not recognise it");
    expect(songText({ found: true, title: "T", artist: "A", track_key: "1" })).toBe("Song (Shazam): T — A · track 1");
    const long = { id: "x", lang: "en", kind: "auto", lines: 100, text: Array.from({ length: 100 }, (_, i) => `[00:${String(i % 60).padStart(2, "0")}] line ${i}`).join("\n") };
    const page = subsText(long, {}, 200);
    expect(page.ok && page.text).toMatch(/…\(cut here at 200 characters, \d+ more line\(s\); call video_subs again with from: "\d\d:\d\d" to read on\)$/);
  });

  test("sheetPlan: one spacing, a real window, a grid in range", () => {
    expect(sheetPlan({ every: 1, from: 0, to: 100 })).toEqual({ ok: false, error: "every 1s from 00:00 to 01:40 is 100 frames, more than 64. Use a larger every (at least 1.6s here), or a narrower window." });
    expect(sheetPlan({ grid: "9x1" })).toEqual({ ok: false, error: "grid columns and rows are each 1 to 8." });
    expect(sheetPlan({ to: "1:00", grid: "3x2" })).toEqual({ ok: true, scene: false, to: 60, grid: { cols: 3, rows: 2 }, gridGiven: true });
  });
});
