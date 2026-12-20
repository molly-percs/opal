import type { DiscoveredModel } from "./tauri_bridge";

export function cleanText(s: string): string {
  return s.split(/\r?\n/)[0].replace(/[()]/g, "").replace(/\s*—\s*/g, " ").replace(/\s{2,}/g, " ").trim();
}

export function clampEffortForModel(found: DiscoveredModel | undefined, current: string) {
  const efforts = found?.efforts.length ? found.efforts : ["low", "medium", "high", "xhigh"];
  const currentIndex = efforts.indexOf(current);
  const idx = currentIndex >= 0 ? currentIndex : Math.max(0, efforts.indexOf(found?.default_effort ?? ""));
  return { efforts, idx, value: efforts[idx] };
}

export function frameLoop(draw: FrameRequestCallback) {
  let pending: number | undefined;
  return (visible: boolean) => {
    if (!visible) {
      if (pending !== undefined) cancelAnimationFrame(pending);
      pending = undefined;
    } else if (pending === undefined) {
      pending = requestAnimationFrame((time) => {
        pending = undefined;
        draw(time);
      });
    }
  };
}
