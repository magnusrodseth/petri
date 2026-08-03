/**
 * The "what the hell am I watching" panel.
 *
 * The plate is genuinely opaque on first sight, and a page that only explains
 * itself in footnotes asks the reader to work for it. This is the one loud
 * element on an otherwise quiet page, and it earns that by answering the
 * question everybody actually has.
 */

const ESCAPE = "Escape";

export interface ExplainerHooks {
  /** Called when the reader asks for a fresh plate from inside the panel. */
  onReseed?: () => void;
}

export function initExplainer(hooks: ExplainerHooks = {}): () => void {
  const button = document.getElementById("btn-explain");
  const sheet = document.getElementById("explainer");
  const close = document.getElementById("explain-close");
  const watch = document.getElementById("explain-watch");
  const reseed = document.getElementById("explain-reseed");
  if (!button || !sheet || !close) return () => {};

  let lastFocus: HTMLElement | null = null;

  const open = () => {
    lastFocus = document.activeElement as HTMLElement | null;
    sheet.hidden = false;
    document.body.classList.add("is-locked");
    // Next frame so the transition has a start state to animate from.
    requestAnimationFrame(() => sheet.classList.add("is-open"));
    button.setAttribute("aria-expanded", "true");
    close.focus();
  };

  const shut = () => {
    sheet.classList.remove("is-open");
    document.body.classList.remove("is-locked");
    button.setAttribute("aria-expanded", "false");
    lastFocus?.focus();
    // Wait out the transition before removing it from the accessibility tree.
    window.setTimeout(() => {
      if (!sheet.classList.contains("is-open")) sheet.hidden = true;
    }, 260);
  };

  const onKey = (e: KeyboardEvent) => {
    if (e.key === ESCAPE && !sheet.hidden) shut();
  };

  const onBackdrop = (e: MouseEvent) => {
    // Clicking the dimmed area behind the sheet closes it; clicking the sheet
    // itself must not.
    if (e.target === sheet) shut();
  };

  const onReseed = () => {
    hooks.onReseed?.();
    shut();
  };

  button.addEventListener("click", open);
  close.addEventListener("click", shut);
  watch?.addEventListener("click", shut);
  reseed?.addEventListener("click", onReseed);
  sheet.addEventListener("click", onBackdrop);
  document.addEventListener("keydown", onKey);

  return () => {
    button.removeEventListener("click", open);
    close.removeEventListener("click", shut);
    watch?.removeEventListener("click", shut);
    reseed?.removeEventListener("click", onReseed);
    sheet.removeEventListener("click", onBackdrop);
    document.removeEventListener("keydown", onKey);
  };
}
