import type { Prompt } from "./tool.ts";

/**
 * A message a host gives a turn, with WHO IT IS FROM stated as data: at the turn's start
 * (`AdapterRunInput.messages`) or while it runs (`ToolBoundary.arrivals`).
 *
 * `user`: the words of whoever the agent answers to. `host`: everything else the host delivers (another
 * agent's report, a notice of its own). Which is which is the host's decision; a driver's job is that the
 * model can tell them apart, and that nothing WRITTEN in a message changes which one it is. So a host never
 * joins messages of different authors into one text: a label inside a text is something any author can type.
 *
 * Neither is ever put inside a tool's result. Models treat what a tool returned as data, not as somebody
 * talking to them, and rightly decline instructions found there.
 */
export interface TurnMessage {
  author: "user" | "host";
  content: Prompt;
}
