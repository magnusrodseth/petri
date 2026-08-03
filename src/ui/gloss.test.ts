import { describe, it, expect } from "vitest";
import { placeTooltip, MARGIN } from "./gloss";

const viewport = { width: 1000, height: 800 };
const tip = { width: 240, height: 90 };

describe("placeTooltip", () => {
  it("centres the tooltip on its anchor", () => {
    const anchor = { left: 400, right: 460, top: 300, bottom: 316 };
    const p = placeTooltip(anchor, tip, viewport);

    // Anchor centre is 430, so a 240-wide tip starts at 430 - 120.
    expect(p.x).toBe(310);
  });

  it("sits above the anchor when there is room", () => {
    const anchor = { left: 400, right: 460, top: 300, bottom: 316 };
    const p = placeTooltip(anchor, tip, viewport);

    expect(p.placement).toBe("above");
    expect(p.y).toBeLessThan(300);
  });

  it("flips below when the anchor is near the top of the viewport", () => {
    // A term in the masthead has nowhere to put a tooltip above it.
    const anchor = { left: 400, right: 460, top: 20, bottom: 36 };
    const p = placeTooltip(anchor, tip, viewport);

    expect(p.placement).toBe("below");
    expect(p.y).toBeGreaterThan(36);
  });

  it("clamps against the left edge instead of overflowing", () => {
    const anchor = { left: 10, right: 60, top: 300, bottom: 316 };
    const p = placeTooltip(anchor, tip, viewport);

    expect(p.x).toBe(MARGIN);
  });

  it("clamps against the right edge instead of overflowing", () => {
    const anchor = { left: 960, right: 995, top: 300, bottom: 316 };
    const p = placeTooltip(anchor, tip, viewport);

    expect(p.x).toBe(viewport.width - tip.width - MARGIN);
  });

  it("prefers the left edge when the tooltip is wider than the viewport", () => {
    // Degenerate but reachable on a narrow phone: clamping must not produce a
    // negative x that pushes the text off the left of the screen.
    const narrow = { width: 200, height: 800 };
    const anchor = { left: 20, right: 60, top: 300, bottom: 316 };
    const p = placeTooltip(anchor, tip, narrow);

    expect(p.x).toBe(MARGIN);
  });
});
