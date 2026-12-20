// Typed seam to the Rust side. Shapes mirror crates/core (state.rs, protocol.rs).
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type KnownModelId = "claude_haiku" | "claude_opus" | "gemini_neon" | "codex_terra" | "codex_astra" | "t3_active";
export type ModelId = KnownModelId | (string & {});
export type KnownEffortLevel = "low" | "medium" | "high" | "xhigh" | "max";
export type EffortLevel = KnownEffortLevel | (string & {});
export type Mode = "hidden" | "command" | "listening" | "choice" | "text" | "handover";

export interface DiscoveredModel {
  id: string;
  provider: string;
  label: string;
  short: string;
  efforts: string[];
  default_effort: string;
  available: boolean;
}

export interface ProviderCatalog {
  id: string;
  label: string;
  installed: boolean;
  models: DiscoveredModel[];
}

export interface ModelCatalog {
  providers: ProviderCatalog[];
  refreshed_at_ms: number;
}

export type QuestionPrompt =
  | { kind: "choice"; question: string; options: string[] }
  | { kind: "text"; question: string }
  | { kind: "handover"; reason: string };

export type UiModePayload =
  | Mode
  | { mode?: Mode; prompt?: QuestionPrompt; model?: ModelId; effort?: EffortLevel; open_picker?: boolean };

export interface VoiceStatus {
  listening: boolean;
  hands_free: boolean;
  muted: boolean;
  speaking: boolean;
  rms: number;
  bars: [number, number, number, number, number];
  model_ready: boolean;
  transcribing?: boolean;
}

export type AgentState = { state: "idle" | "active" | "paused" | "waiting_user" | "blocked"; reason?: string };
export type StatePayload = AgentState | { state: AgentState; model?: ModelId; effort?: EffortLevel; task?: string };

export interface ActivityPayload {
  phase: "listening" | "thinking" | "acting" | "reply" | "idle";
  text: string;
  reply?: string;
}

export const inTauri = "__TAURI_INTERNALS__" in window;

function call(cmd: string, args?: Record<string, unknown>): Promise<unknown> {
  if (!inTauri) {
    console.debug("[opal demo]", cmd);
    return Promise.resolve();
  }
  return invoke(cmd, args).catch((e) => console.error(`[opal] ${cmd} failed`, e));
}

export const cmd = {
  uiReady: () => call("ui_ready"),
  submitCommand: (task: string, model: ModelId, effort: EffortLevel) => call("submit_command", { task, model, effort }),
  answerQuestion: (answer: string) => call("answer_question", { answer }),
  setModel: (model: ModelId, effort: EffortLevel) => call("set_model", { model, effort }),
  listAvailableModels: (): Promise<ModelCatalog | null> => {
    if (!inTauri) {
      console.debug("[opal demo] list_available_models");
      return Promise.resolve(null);
    }
    return invoke<ModelCatalog>("list_available_models").catch((e) => {
      console.error("[opal] list_available_models failed", e);
      return null;
    });
  },
  toggleMute: () => call("toggle_mute"),
  toggleHandsFree: () => call("toggle_hands_free"),
  resumeTask: () => call("resume_task"),
  dismissOverlay: () => call("dismiss_overlay"),
  exitOpal: () => call("exit_opal"),
  setDecision2Enabled: (enabled: boolean) => call("set_decision2_enabled", { enabled }),
};

export async function on<T>(
  event: "opal:ui_mode" | "opal:voice_status" | "opal:state" | "opal:dictation_text" | "opal:activity",
  fn: (p: T) => void,
): Promise<void> {
  if (inTauri) await listen<T>(event, (e) => fn(e.payload));
}
