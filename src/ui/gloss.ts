/**
 * Footnote-style glosses.
 *
 * The page is styled as a paper, so an explanation belongs in a margin note
 * rather than behind a help icon. Any element carrying `data-gloss` gets a
 * dotted underline and reveals its note on hover or focus.
 */

export interface Rect {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export interface Size {
  width: number;
  height: number;
}

export type Placement = "above" | "below";

/** Keep-clear distance from the viewport edge, in pixels. */
export const MARGIN = 12;

/** Gap between the anchor and the tooltip, in pixels. */
const GAP = 10;

/**
 * Where to put a tooltip for a given anchor.
 *
 * Pure so it can be tested without a DOM. Prefers sitting above the anchor and
 * flips below when there is not enough room, which matters for terms in the
 * masthead.
 */
export function placeTooltip(
  anchor: Rect,
  tip: Size,
  viewport: Size,
): { x: number; y: number; placement: Placement } {
  const placement: Placement =
    anchor.top - tip.height - GAP < MARGIN ? "below" : "above";

  const centred = (anchor.left + anchor.right) / 2 - tip.width / 2;
  // Math.max last, so a tooltip wider than the viewport pins to the left edge
  // rather than being pushed off-screen by a negative upper bound.
  const x = Math.max(
    MARGIN,
    Math.min(centred, viewport.width - tip.width - MARGIN),
  );

  const y =
    placement === "above"
      ? anchor.top - tip.height - GAP
      : anchor.bottom + GAP;

  return { x, y, placement };
}

/**
 * Wire up every `[data-gloss]` on the page against a single shared tooltip
 * element. One element rather than one per term keeps the DOM small and means
 * only one thing can ever be visible.
 */
export function initGlosses(root: ParentNode = document): () => void {
  const tip = document.createElement("div");
  tip.className = "gloss-tip";
  tip.id = "gloss-tip";
  tip.setAttribute("role", "tooltip");
  tip.hidden = true;
  document.body.appendChild(tip);

  let active: HTMLElement | null = null;

  const show = (el: HTMLElement) => {
    const text = el.dataset.gloss;
    if (!text) return;

    active = el;
    tip.textContent = text;
    tip.hidden = false;
    // Measure after the text is in, before deciding where it goes.
    tip.style.visibility = "hidden";
    tip.classList.remove("is-visible");

    const a = el.getBoundingClientRect();
    const t = tip.getBoundingClientRect();
    const p = placeTooltip(a, t, {
      width: window.innerWidth,
      height: window.innerHeight,
    });

    tip.style.left = `${p.x}px`;
    tip.style.top = `${p.y}px`;
    tip.dataset.placement = p.placement;
    tip.style.visibility = "";
    el.setAttribute("aria-describedby", tip.id);

    // Next frame, so the transition has a start state to animate from.
    requestAnimationFrame(() => tip.classList.add("is-visible"));
  };

  const hide = () => {
    if (active) active.removeAttribute("aria-describedby");
    active = null;
    tip.classList.remove("is-visible");
    tip.hidden = true;
  };

  const targets = Array.from(
    root.querySelectorAll<HTMLElement>("[data-gloss]"),
  );

  for (const el of targets) {
    // Focusable so the note is reachable without a pointer.
    if (!el.hasAttribute("tabindex")) el.tabIndex = 0;
    el.addEventListener("mouseenter", () => show(el));
    el.addEventListener("focus", () => show(el));
    el.addEventListener("mouseleave", hide);
    el.addEventListener("blur", hide);
  }

  const onKey = (e: KeyboardEvent) => {
    if (e.key === "Escape") hide();
  };
  document.addEventListener("keydown", onKey);
  window.addEventListener("scroll", hide, { passive: true });

  return () => {
    document.removeEventListener("keydown", onKey);
    window.removeEventListener("scroll", hide);
    tip.remove();
  };
}
