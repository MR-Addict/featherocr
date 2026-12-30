export function createDebouncedObserver(
  onTrigger: () => void,
  debounceMs = 300
): () => void {
  let timer: number | null = null;
  const schedule = () => {
    if (timer !== null) window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      timer = null;
      onTrigger();
    }, debounceMs);
  };

  const observer = new MutationObserver(() => {
    schedule();
  });
  observer.observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['src', 'srcset', 'style', 'class'],
  });

  return () => {
    observer.disconnect();
    if (timer !== null) window.clearTimeout(timer);
  };
}
