export interface FillOptions {
  /** 是否覆盖已有内容（默认 false） */
  forceOverwrite?: boolean;
  /** 是否允许抢占焦点（自动模式 false，手动模式可设为 true） */
  manageFocus?: boolean;
  /** 是否派发 blur / focusout 以清除组件库失焦校验红字 */
  dispatchBlur?: boolean;
  /** 默认禁止静默截断，保护前导零与完整性 */
  allowTruncate?: boolean;
  /** 是否补发无害 keyup（默认关闭，避免误触发回车快捷键） */
  dispatchKeyup?: boolean;
}

export type FillResult =
  | { ok: true; filledValue: string }
  | { ok: false; reason: 'dirty' | 'non_empty' | 'composing' | 'max_length' | 'readonly' };

const programmaticWriteSet = new WeakSet<HTMLInputElement>();
const userDirtySet = new WeakSet<HTMLInputElement>();
const lastFilledValueMap = new WeakMap<HTMLInputElement, string>();
const trackedInputs = new WeakSet<HTMLInputElement>();
let compositionListenerInstalled = false;

export function installCompositionGuard(): void {
  if (compositionListenerInstalled) return;
  compositionListenerInstalled = true;
  window.addEventListener(
    'compositionstart',
    (e) => {
      if (e.target instanceof HTMLInputElement) {
        e.target.dataset.featherOcrComposing = 'true';
      }
    },
    { capture: true }
  );
  window.addEventListener(
    'compositionend',
    (e) => {
      if (e.target instanceof HTMLInputElement) {
        delete e.target.dataset.featherOcrComposing;
      }
    },
    { capture: true }
  );
}

export function trackUserEdits(el: HTMLInputElement): void {
  if (trackedInputs.has(el)) return;
  trackedInputs.add(el);
  el.addEventListener(
    'input',
    (e: Event) => {
      if (programmaticWriteSet.has(el)) return;
      if (e.isTrusted) {
        if (el.value === '') {
          userDirtySet.delete(el);
          lastFilledValueMap.delete(el);
        } else {
          userDirtySet.add(el);
        }
      }
    },
    { capture: true }
  );
}

export function fillControlledInput(
  el: HTMLInputElement,
  rawValue: string,
  options: FillOptions = {}
): FillResult {
  installCompositionGuard();
  trackUserEdits(el);

  if (el.disabled || el.readOnly) return { ok: false, reason: 'readonly' };
  if (el.dataset.featherOcrComposing === 'true') {
    return { ok: false, reason: 'composing' };
  }
  if (!options.forceOverwrite) {
    if (userDirtySet.has(el)) return { ok: false, reason: 'dirty' };
    const prevAuto = lastFilledValueMap.get(el);
    const isStaleAutoValue = prevAuto !== undefined && el.value === prevAuto;
    if (el.value.trim().length > 0 && !isStaleAutoValue) {
      return { ok: false, reason: 'non_empty' };
    }
  }

  let value = rawValue;
  if (el.maxLength > 0 && value.length > el.maxLength) {
    if (!options.allowTruncate) return { ok: false, reason: 'max_length' };
    value = value.slice(0, el.maxLength);
  }

  const prevValue = el.value;
  const activeBefore = document.activeElement;
  const proto =
    el instanceof HTMLTextAreaElement
      ? HTMLTextAreaElement.prototype
      : HTMLInputElement.prototype;
  const nativeSetter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;

  programmaticWriteSet.add(el);
  try {
    if (options.manageFocus) el.focus({ preventScroll: true });

    // 1. 原生 setter 绕过 React 实例级 value 劫持
    if (nativeSetter) nativeSetter.call(el, value);
    else el.value = value;

    // 2. 拨回 React 16–19 的 _valueTracker
    const tracker = (
      el as HTMLInputElement & { _valueTracker?: { setValue: (v: string) => void } }
    )._valueTracker;
    if (tracker && typeof tracker.setValue === 'function') {
      tracker.setValue(prevValue);
    }

    // 3. 派发标准 InputEvent('input')，composed: true 穿透 Shadow DOM
    const baseInit: EventInit = { bubbles: true, cancelable: true, composed: true };
    const inputEvent =
      typeof InputEvent === 'function'
        ? new InputEvent('input', { ...baseInit, data: value, inputType: 'insertText' })
        : new Event('input', baseInit);
    el.dispatchEvent(inputEvent);

    // 4. 派发 change（兼容 Vue v-model.lazy 及老旧表单校验）
    el.dispatchEvent(new Event('change', baseInit));

    // 5. 按需补发无害 keyup（默认关闭）
    if (options.dispatchKeyup) {
      el.dispatchEvent(new KeyboardEvent('keyup', { ...baseInit, key: 'Unidentified' }));
    }

    // 6. 按需补发 blur / focusout，不抢占用户当前焦点
    if (options.dispatchBlur && (options.manageFocus || activeBefore === el)) {
      el.dispatchEvent(new FocusEvent('blur', { bubbles: false, composed: true }));
      el.dispatchEvent(new FocusEvent('focusout', { bubbles: true, composed: true }));
    }

    if (value === '') lastFilledValueMap.delete(el);
    else lastFilledValueMap.set(el, value);
    if (options.forceOverwrite) {
      userDirtySet.delete(el);
    }
    return { ok: true, filledValue: value };
  } finally {
    queueMicrotask(() => programmaticWriteSet.delete(el));
  }
}
