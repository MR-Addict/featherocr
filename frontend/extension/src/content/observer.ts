const RELEVANT_TAG_RE = /^(IMG|CANVAS|SVG|INPUT)$/;

function isRelevantNode(node: Node): boolean {
  if (!(node instanceof Element)) return false;
  if (RELEVANT_TAG_RE.test(node.tagName)) return true;
  return Boolean(node.querySelector?.('img, canvas, svg, input'));
}

export function createDebouncedObserver(
  onTrigger: (hasAddedNodes: boolean) => void,
  debounceMs = 300
): () => void {
  if (!document.body) return () => {};

  let timer: number | null = null;
  let pendingAdded = false;

  const schedule = (hasAdded: boolean) => {
    if (hasAdded) pendingAdded = true;
    if (timer !== null) window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      const added = pendingAdded;
      pendingAdded = false;
      timer = null;
      onTrigger(added);
    }, debounceMs);
  };

  const observer = new MutationObserver((records) => {
    let relevant = false;
    let added = false;
    for (let i = 0; i < records.length; i++) {
      const rec = records[i];
      if (rec.type === 'attributes') {
        const target = rec.target;
        if (target instanceof HTMLImageElement && (rec.attributeName === 'src' || rec.attributeName === 'srcset')) {
          relevant = true;
        }
        continue;
      }
      if (rec.type === 'childList' && rec.addedNodes.length > 0) {
        for (let j = 0; j < rec.addedNodes.length; j++) {
          if (isRelevantNode(rec.addedNodes[j])) {
            relevant = true;
            added = true;
            break;
          }
        }
      }
    }
    if (relevant) schedule(added);
  });

  observer.observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['src', 'srcset'],
  });

  return () => {
    observer.disconnect();
    if (timer !== null) window.clearTimeout(timer);
  };
}
