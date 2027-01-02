# agent-runtime

The agent runtime shared by [workstream](https://github.com/YukinaMochizuki/workstream) and other hosts:
the drivers that run an agent's turn, the tool layer they all consume, and the tool boundary every tool
call passes through. A host brings its own tools, its own store and its own policy; this package owns the
parts that are the same for every host and that took real use to get right.

No store, no UI, no product concepts live here. Where a driver needs one (a conversation's history, a
transcript row, a message to deliver mid-turn), it asks the host through a small interface.

## What is in it

```
agent-runtime            the contract and the tool layer
  adapter.ts             BackendAdapter: one TURN per call (run / continueRun), streamed through callbacks
  tool.ts                ToolDef / ToolBundle / ToolResult: what a tool IS, independent of any SDK
  message.ts             TurnMessage: a message with its author (the user, or the host)
  boundary.ts            the tool boundary: what runs around every call, in a fixed order
  effort.ts              the neutral reasoning-effort vocabulary
agent-runtime/claude     the Claude Agent SDK driver
agent-runtime/openai-compat
                         any OpenAI-compatible endpoint, on an agent loop written here
agent-runtime/convert    carry a conversation between the two drivers (a Claude Code session ⇄ ModelMessage[])
agent-runtime/tools/web  web_search / web_scrape / web_fetch, configured by the host
agent-runtime/tools/porchkit
                         read_link / video_probe / video_subs / video_sheet / video_song through a porchkit
                         media relay, configured by the host
```

### Shared tools (`agent-runtime/tools/*`)

Most tools belong to a host, because they act on its own concepts (workstream's boxes, a chat's
messages). A tool lives here instead when it needs no host store or state and more than one host wants
it: today that is outbound web access, and looking at links and videos through porchkit. Such a module
reads no environment; the host passes in its configuration (API keys, endpoints) and decides which runs get
the tools.

`porchkitTools(cfg)` is the client and the tools in one: a link read as text with a post's images as
images (a picture's own URL and a PDF's scanned pages too), a video's probe, subtitles, contact sheets (as
images) and song. The host gives porchkit's URL and its token (or a client of its own), which tools, and a
`priority`: `interactive` sends requests as they are; `background`, for a run nobody waits on, sends
`wait` (how long a request may queue for its site's budget) on every call and marks only the video probe
`speculative` (lower priority; a probe answers the same). A link read is never speculative, so read_link
says the same in both modes; in background a "busy" answer is worded for a scheduled run. The host can
answer a request itself (`join`: work it already started), hear what was used (`onAnswer`), give its own
sentences (`wording`, `readOnNote`, `retryHint`), and add other sources to a video tool besides `url`: one
that resolves to a URL the tool then uses on its normal path (`video.<tool>.sources` with `resolve`, or
`signedLink`: an id the host turns into a short-lived link), or, for something that is not a URL at all,
one that makes the whole call (`handle`). A JavaScript shell porchkit lets through is an error the model
is told about, never a page. An article a paywall cut (`cut_by_paywall`) is rendered with that said above
its text, and a site's bot check (`upstream_blocked`) is an error that says it is not a login.

### The tool boundary

Every driver passes every tool call through one `ToolBoundary`, so a host's policy behaves the same
whichever model runs. The order is fixed:

```
refuse? ──yes──▶ the refusal IS the result (recorded; the handler never runs)
   │no
record start ─▶ run the handler (inside the host's per-call context) ─▶ record end ─▶ append
                                       │throws
                                       └──▶ record the throw, re-throw
```

`append` adds something about the call to its result: text, or content blocks (text and images, in order),
after the tool's own content. Recording is best-effort and never breaks the call.

### Messages with an author

What a model reads inside a tool's result it treats as data, and declines instructions found there, a
person's included. So somebody's words are never appended to a result. A host hands them over as
`TurnMessage`s, each with its author, `user` or `host` (anything that is not the user: another agent's
report, a notice), and the driver tells the model which is which:

- `arrivals` on the boundary is how a running turn hears what arrived while it worked. It is asked once per
  batch of tool calls, after the last has its result, and only when another model request follows.
  What a stop kept from reaching the conversation after all comes back through `undelivered`.
- `messages` on a turn's input opens the turn with several, in one model request, in place of `prompt`.

| | Claude | OpenAI-compatible |
|---|---|---|
| `user` | a user text block of its own; mid-turn, Claude Code says the user sent it while the agent worked | under `[Message from the user]`; alone at a turn's start, a plain user message |
| `host` | marked by Claude Code as not from the user | under `[Message NOT from the user]` |

On Claude the author is a field of the message, so no text can change it. On an OpenAI-compatible endpoint
it is a header line the driver writes, and a line of a message that imitates one is escaped. Claude Haiku
4.5 takes no system message mid-conversation, so Claude Code puts what arrives mid-turn into the tool result
as a reminder there.

### Images in a turn

A turn's `prompt` is a string or a list of parts, `{ type: "text", text }` and
`{ type: "image", data, mimeType }` (base64): the same shapes a tool returns (`ToolContent`). A string
works exactly as before. Where an image can reach the model:

| From | Claude | OpenAI-compatible (`vision: true`) |
|---|---|---|
| the prompt | content blocks of the opening user message, on `run` and on a resume | content parts of the opening user message |
| `messages`, `arrivals` | content blocks of that message | content parts of the user message they are in |
| a tool's result, or `append` | image blocks inside the `tool_result`, after the tool's text | named in the tool message's text, sent in a user message right after the tool results |

On Claude a resume keeps earlier images in the session's history (Claude Code stores them). On an
OpenAI-compatible model without `vision`, each image is replaced by a short note saying it was not sent,
and compaction turns older images into notes like any other image.

### The Claude driver (`agent-runtime/claude`)

The Claude Agent SDK, with the lessons that cost something to learn baked into its options:
built-in tools hidden by default (`tools: []`; a host can name some), no settings files read, the
claude.ai account's connectors switched off, thinking summaries requested so newer models' progress
updates between tool calls reach the host, the session id surfaced from the first message (so an
interrupted turn is resumable), context usage taken from the last request rather than the turn's sum,
and Claude Code's non-streaming fallback replayed without duplicating what already streamed. Which login
a turn runs on is a `configDir` (`CLAUDE_CONFIG_DIR`); choosing among several is the host's policy.
Because no settings file is read, a login that authenticates through a setting (an `apiKeyHelper` for a
Console API key) passes its settings file as `settings`, which Claude Code loads as flag settings on a
turn, `listClaudeModels` and `probeClaudeAccount` alike. A turn that fails after its result arrived still
reports what it cost: `usageOfFailedTurn(err)`.
Claude Code records a conversation's system prompt and replays it on every resume, ignoring a new one; a
host whose prompt changes mid-conversation sets `liveSystemPrompt`, and each turn's prompt is then sent
fresh (an edit costs the prompt cache once).

### The OpenAI-compatible driver (`agent-runtime/openai-compat`)

The AI SDK (`ai`, `@ai-sdk/openai-compatible`) makes ONE model call per step (`streamText`, tools without
`execute`); the loop around it is this package's: each tool call goes through the same boundary as on
Claude, a stop is honoured between steps, and the conversation is the host's (`ConversationStore`),
appended as it is produced so a crash loses at most the step in flight. The system prompt is sent every
turn, never stored. Reasoning effort is sent as `reasoning_effort` only at the levels an endpoint has a
name for (low / medium / high).

**Context and the prompt cache.** A provider caches a request's prefix, so the loop only ever appends to
history: the messages of every request start with those of the previous one, unchanged, across turns and
reloads too. Compaction (`compaction` option, with a host store that implements `compact`) waits until the
context crosses a threshold (measured by the endpoint where it reports usage, carried across turns through
`contextTokens`), then compacts once: older tool outputs and images become short notes; if that is not
enough, the older part becomes one summary written by the model; if even that is not enough, the tool output
of every step but the latest is shortened. It cuts only before a step, so a tool call is never separated
from its result. The request being worked on is kept word for word, and so are the earlier messages the agent
was given, up to a budget (20k tokens, less for a small window; the user's own before the host's, the newest
first). The summary is asked for over the older messages themselves, with fixed headings, and an answer
without those headings is refused: a model deep in tool calls may answer with its next call instead, and a
summary replaces the older turns for good. One refusal or failed call is retried with a plain transcript;
after a second the history is only pruned, the turn goes on, and the report's `summaryError` says why.

What would not fit the window at all fails its turn, and every one after it, so that is prevented at any cost
to the history. A tool result over 25k tokens (a quarter of a small window; `maxToolResultTokens`) is stored as
its start and end, with a line that tells the model to ask for less. A history still over the window after the
above is compacted at once, the default compactor giving up more in this order: the inputs of older calls, the
agent's own older prose, its oldest steps (a note tells the agent, `droppedSteps` in the report the host), and
last the results it is about to read (first, when they do not fit beside what always stays). What the user and
the host wrote is cut only by the budget above. Sizes are estimates between two measured requests; when the
endpoint still refuses one as too long, the history is compacted and the request sent once more. A summary that
failed is asked for again only after `keepRecentSteps` more steps, and none is asked for when it would save
little that pruning does not.

For providers that cache only up to a marker (Anthropic and Gemini
models through OpenRouter, ...), `cacheBreakpoints` marks `cache_control` on the system prompt, the summary
and the latest message (a rolling marker: it moves to the newest message on every request, as Claude Code's
does, so each request reads the one before it from cache).

**What a model can do** (`probe.ts`). `listOpenAICompatModels` returns, per model, what `GET /models`
reported (context window, input modalities, tools, reasoning), leaving whatever an endpoint does not say
undefined rather than false. `probeModel` sends one small streamed request offering a single `ping` tool
and reports whether a structured tool call came back (`ok`), the model answered in text instead
(`text-instead`: a served model whose tool-call parser is off), or the request failed (an error kind a
human acts on: auth, not-found, tools-unsupported, timeout, unreachable, ...), with its latency. Optionally
it also sends a small picture and reports only whether the endpoint accepted it. It never retries and
waits minutes by default, for endpoints that scale to zero.

### Carrying a conversation between drivers (`agent-runtime/convert`)

Conversation ids are not portable between drivers, but a conversation is: `claudeSessionMessages` reads a
Claude Code session (or its part after a position) as the `ModelMessage[]` the OpenAI-compatible driver
keeps, and `appendToClaudeSession` writes `ModelMessage[]` onto a session (a new one, or after the latest
entry of an existing one), which the CLI then resumes. Text, images and every tool call with its result
carry, tool names and ids mapped to each side's form, and so do a message's author and what arrived
mid-turn; reasoning does not (it is signed by the model that wrote it), nor do Claude Code's own lines
(image paths on the host, a local command's echo). Appending only what a session lacks keeps the rest
of it native: the CLI still sends its own signed thinking and the same prompt prefix. Which conversation
belongs to whom, and when to carry what, is the host's; the session file format this relies on is the
CLI's, and `scripts/verify-convert-fake.ts` checks it against the real CLI.

With `vision: false`, images already in a carried history are sent as notes too (`withoutImages`), as a new
prompt's are; the store keeps them.

## Using it

It is consumed as TypeScript source (both hosts run Bun); there is no build step. Pin a commit:

```jsonc
// package.json
"dependencies": { "agent-runtime": "github:YukinaMochizuki/agent-runtime#<sha>" }
```

`zod` and `@anthropic-ai/claude-agent-sdk` are peer dependencies: the host's copies are used, so a tool's
schema and the SDK's are the same instances.

## Developing it

```bash
bun install
bun run typecheck
bun test
bun scripts/verify-claude-fake.ts   # the Claude driver through the real CLI, against a fake API
bun scripts/verify-convert-fake.ts  # a conversation Claude → OpenAI-compatible → Claude, real CLI, fake APIs
```

The unit tests drive the OpenAI-compatible driver against both a mock model and a fake HTTP endpoint;
the script is the Claude driver's equivalent, a real Claude Code subprocess with no login or quota (it
also checks that images reach the API from a prompt, an append, and a resume).

A change here is a change to every host. Before pinning a new commit in a host, run that host's own
typecheck and tests against it (in workstream: point `agent-runtime` at a local checkout with
`file:<path>`, `bun install`, then `bun run typecheck && bun test`).
