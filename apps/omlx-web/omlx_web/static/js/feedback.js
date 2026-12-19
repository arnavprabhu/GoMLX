/**
 * Shared toast notification stack and accessible confirmation dialog.
 * Mounted globally by base.html and exposed as window.omlxToast / window.omlxConfirm.
 */
(function () {
    'use strict';

    const MAX_VISIBLE_TOASTS = 4;
    const DEFAULT_DURATION_MS = {
        success: 4000,
        info: 4000,
        warning: 6000,
        error: 6000,
    };

    const TOAST_STYLES = {
        success: {
            tone: 'bg-green-50 border-green-200 text-green-700',
            icon: 'check-circle-2',
            role: 'status',
            live: 'polite',
        },
        info: {
            tone: 'bg-blue-50 border-blue-200 text-blue-700',
            icon: 'info',
            role: 'status',
            live: 'polite',
        },
        warning: {
            tone: 'bg-amber-50 border-amber-200 text-amber-800',
            icon: 'triangle-alert',
            role: 'alert',
            live: 'assertive',
        },
        error: {
            tone: 'bg-red-50 border-red-200 text-red-700',
            icon: 'circle-alert',
            role: 'alert',
            live: 'assertive',
        },
    };

    const activeToasts = [];
    let toastSeq = 0;
    let escapeDismissBound = false;

    const pendingAnnounceFrames = new WeakMap();
    const scheduleFrame = typeof window.requestAnimationFrame === 'function'
        ? (cb) => window.requestAnimationFrame(cb)
        : (cb) => window.setTimeout(cb, 0);
    const cancelFrame = typeof window.cancelAnimationFrame === 'function'
        ? (id) => window.cancelAnimationFrame(id)
        : (id) => window.clearTimeout(id);

    function translate(key, fallback) {
        if (typeof window.t === 'function') {
            const val = window.t(key);
            if (val && val !== key) return val;
        }
        return fallback;
    }

    function processIcons(root) {
        if (typeof window._omlxProcessLucideIcons === 'function') {
            window._omlxProcessLucideIcons(root);
        }
    }

    function resolveActiveDialog() {
        if (typeof document === 'undefined' || typeof document.querySelectorAll !== 'function') {
            return null;
        }
        const openDialogs = document.querySelectorAll('dialog[open]');
        if (!openDialogs || !openDialogs.length) return null;
        return openDialogs[openDialogs.length - 1];
    }

    function getLiveRegion(mode, container = null) {
        const targetContainer = container || resolveActiveDialog();
        if (targetContainer && targetContainer !== document.body && typeof targetContainer.querySelector === 'function') {
            let el = targetContainer.querySelector(`[data-omlx-sr-live="${mode}"]`);
            if (!el && typeof document.createElement === 'function' && typeof targetContainer.appendChild === 'function') {
                el = document.createElement('div');
                el.className = 'sr-only';
                el.setAttribute('data-omlx-sr-live', mode);
                el.setAttribute('role', mode === 'assertive' ? 'alert' : 'status');
                el.setAttribute('aria-live', mode);
                el.setAttribute('aria-atomic', 'true');
                targetContainer.appendChild(el);
            }
            if (el) return el;
        }
        const id = mode === 'assertive' ? 'omlx-sr-assertive' : 'omlx-sr-polite';
        let el = document.getElementById(id);
        if (!el && document.body) {
            el = document.createElement('div');
            el.id = id;
            el.className = 'sr-only';
            el.setAttribute('role', mode === 'assertive' ? 'alert' : 'status');
            el.setAttribute('aria-live', mode);
            el.setAttribute('aria-atomic', 'true');
            document.body.appendChild(el);
        }
        return el;
    }

    function resolvePoliteness(options) {
        if (typeof options === 'string') {
            return options === 'assertive' ? 'assertive' : 'polite';
        }
        if (options && typeof options === 'object') {
            if (options.assertive === true) return 'assertive';
            const value = options.politeness || options.priority || options.live;
            if (value === 'assertive') return 'assertive';
        }
        return 'polite';
    }

    function omlxAnnounce(message, options) {
        const text = message == null ? '' : String(message).trim();
        if (!text) return;
        const mode = resolvePoliteness(options);
        const container = options && typeof options === 'object' && options.container ? options.container : null;
        const region = getLiveRegion(mode, container);
        if (!region) return;
        const pendingFrame = pendingAnnounceFrames.get(region);
        if (pendingFrame != null) {
            cancelFrame(pendingFrame);
            pendingAnnounceFrames.delete(region);
        }
        region.textContent = '';
        const frameId = scheduleFrame(() => {
            pendingAnnounceFrames.delete(region);
            region.textContent = text;
        });
        pendingAnnounceFrames.set(region, frameId);
    }

    function getToastContainer() {
        let el = document.getElementById('omlx-toast-stack');
        if (!el && document.body) {
            el = document.createElement('div');
            el.id = 'omlx-toast-stack';
            el.setAttribute('data-omlx-toasts', '');
            el.className = 'fixed bottom-6 right-6 z-[70] w-80 max-w-[calc(100vw-2rem)] flex flex-col gap-2.5 pointer-events-none';
            document.body.appendChild(el);
        }
        return el;
    }

    function bindEscapeDismiss() {
        if (escapeDismissBound || typeof document === 'undefined') return;
        escapeDismissBound = true;
        document.addEventListener('keydown', (event) => {
            if (event.key !== 'Escape' || event.defaultPrevented) return;
            if (activeToasts.length === 0) return;
            if (document.querySelector('dialog[open]')) return;
            dismissToastEntry(activeToasts[activeToasts.length - 1]);
        });
    }

    function dismissToastEntry(entry) {
        if (!entry || entry.dismissed) return;
        entry.dismissed = true;
        if (entry.timer) {
            clearTimeout(entry.timer);
            entry.timer = null;
        }
        entry.startedAt = null;
        const idx = activeToasts.indexOf(entry);
        if (idx >= 0) activeToasts.splice(idx, 1);
        if (entry.el && entry.el.parentNode) {
            entry.el.parentNode.removeChild(entry.el);
        }
    }

    function startToastTimer(entry) {
        if (!entry || entry.dismissed || entry.hovered || entry.focused) return;
        if (entry.timer) {
            clearTimeout(entry.timer);
            entry.timer = null;
        }
        if (entry.remaining > 0) {
            entry.startedAt = Date.now();
            entry.timer = setTimeout(() => dismissToastEntry(entry), entry.remaining);
        }
    }

    function pauseToastTimer(entry) {
        if (!entry || entry.dismissed) return;
        if (entry.timer) {
            clearTimeout(entry.timer);
            entry.timer = null;
        }
        if (entry.startedAt != null) {
            const elapsed = Date.now() - entry.startedAt;
            entry.remaining = Math.max(0, entry.remaining - elapsed);
            entry.startedAt = null;
        }
    }

    function scheduleDismiss(entry, duration) {
        if (entry.timer) {
            clearTimeout(entry.timer);
            entry.timer = null;
        }
        entry.duration = duration;
        entry.remaining = duration;
        entry.startedAt = null;
        if (duration > 0 && !entry.hovered && !entry.focused) {
            startToastTimer(entry);
        }
    }

    function omlxToast(type, message, options = {}) {
        const text = String(message ?? '').trim();
        if (!text) return null;

        const normalizedType = Object.prototype.hasOwnProperty.call(TOAST_STYLES, type) ? type : 'info';
        const style = TOAST_STYLES[normalizedType];
        const rawDuration = options.duration ?? options.timeoutMs ?? DEFAULT_DURATION_MS[normalizedType];
        const duration = typeof rawDuration === 'number' && Number.isFinite(rawDuration)
            ? rawDuration
            : DEFAULT_DURATION_MS[normalizedType];
        const dedupeKey = options.dedupeKey != null ? String(options.dedupeKey) : `${normalizedType}:${text}`;

        const existing = activeToasts.find((item) => item.dedupeKey === dedupeKey);
        if (existing) {
            if (existing.textEl) existing.textEl.textContent = text;
            scheduleDismiss(existing, duration);
            if (options.announce !== false) {
                omlxAnnounce(text, { politeness: style.live });
            }
            return existing.id;
        }

        const container = getToastContainer();
        if (!container) return null;

        while (activeToasts.length >= MAX_VISIBLE_TOASTS) {
            dismissToastEntry(activeToasts[0]);
        }

        const id = ++toastSeq;
        const wrapper = document.createElement('div');
        wrapper.className = 'pointer-events-auto rounded-xl bg-surface shadow-lg transition-all duration-150';
        wrapper.setAttribute('data-omlx-toast', normalizedType);
        wrapper.setAttribute('data-toast-id', String(id));

        const inner = document.createElement('div');
        inner.className = `flex items-start gap-2.5 rounded-xl border px-3.5 py-2.5 text-sm leading-snug ${style.tone}`;

        const iconEl = document.createElement('i');
        iconEl.setAttribute('data-lucide', style.icon);
        iconEl.setAttribute('aria-hidden', 'true');
        iconEl.className = 'w-4 h-4 mt-0.5 flex-shrink-0';

        const textEl = document.createElement('span');
        textEl.className = 'flex-1 min-w-0 break-words';
        textEl.textContent = text;

        const dismissBtn = document.createElement('button');
        dismissBtn.type = 'button';
        dismissBtn.className = 'min-w-6 min-h-6 inline-flex items-center justify-center p-1 -mr-1 rounded opacity-70 hover:opacity-100 flex-shrink-0 transition-opacity focus-visible:ring-2';
        dismissBtn.setAttribute('aria-label', translate('feedback.dismiss', 'Dismiss notification'));

        const closeIcon = document.createElement('i');
        closeIcon.setAttribute('data-lucide', 'x');
        closeIcon.setAttribute('aria-hidden', 'true');
        closeIcon.className = 'w-3.5 h-3.5';
        dismissBtn.appendChild(closeIcon);

        inner.appendChild(iconEl);
        inner.appendChild(textEl);
        inner.appendChild(dismissBtn);
        wrapper.appendChild(inner);

        const entry = {
            id,
            dedupeKey,
            el: wrapper,
            textEl,
            timer: null,
            duration: 0,
            remaining: 0,
            startedAt: null,
            hovered: false,
            focused: false,
            dismissed: false,
        };

        dismissBtn.addEventListener('click', () => dismissToastEntry(entry));
        wrapper.addEventListener('mouseenter', () => {
            entry.hovered = true;
            pauseToastTimer(entry);
        });
        wrapper.addEventListener('mouseleave', () => {
            entry.hovered = false;
            if (!entry.focused) startToastTimer(entry);
        });
        wrapper.addEventListener('focusin', () => {
            entry.focused = true;
            pauseToastTimer(entry);
        });
        wrapper.addEventListener('focusout', (event) => {
            if (event.relatedTarget && wrapper.contains(event.relatedTarget)) return;
            entry.focused = false;
            if (!entry.hovered) startToastTimer(entry);
        });
        wrapper.addEventListener('keydown', (event) => {
            if (event.key !== 'Escape') return;
            event.preventDefault();
            event.stopPropagation();
            dismissToastEntry(entry);
        });

        bindEscapeDismiss();
        container.appendChild(wrapper);
        processIcons(wrapper);
        activeToasts.push(entry);
        scheduleDismiss(entry, duration);
        if (options.announce !== false) {
            omlxAnnounce(text, { politeness: style.live });
        }

        return id;
    }

    // Global accessible confirmation dialog
    let activeConfirm = null;

    function getFocusableControls(dialog) {
        return Array.from(
            dialog.querySelectorAll('a[href], button, input, select, textarea, [tabindex]')
        ).filter((el) => (
            el.tabIndex >= 0
            && !el.matches(':disabled')
            && el.getClientRects().length > 0
            && getComputedStyle(el).visibility !== 'hidden'
        ));
    }

    function trapConfirmFocus(event, dialog) {
        if (event.key !== 'Tab') return;
        const controls = getFocusableControls(dialog);
        const index = controls.indexOf(document.activeElement);
        if (!controls.length || (event.shiftKey ? index <= 0 : index === controls.length - 1)) {
            event.preventDefault();
            const target = event.shiftKey ? controls[controls.length - 1] : controls[0];
            (target || dialog.querySelector('[autofocus]'))?.focus();
        }
    }

    function bindConfirmDialog(dialog) {
        if (dialog._omlxBound) return;
        dialog._omlxBound = true;

        const backdrop = dialog.querySelector('[data-confirm-backdrop]');
        const cancelBtn = dialog.querySelector('[data-confirm-cancel]');
        const confirmBtn = dialog.querySelector('[data-confirm-accept]');

        function settle(result) {
            const pending = activeConfirm;
            activeConfirm = null;
            if (dialog.open) {
                dialog.close();
            }
            if (pending?.previousFocus && typeof pending.previousFocus.focus === 'function') {
                pending.previousFocus.focus();
            }
            if (pending) pending.resolve(result);
        }

        dialog._omlxSettle = settle;

        dialog.addEventListener('keydown', (event) => trapConfirmFocus(event, dialog));
        dialog.addEventListener('cancel', (event) => {
            event.preventDefault();
            settle(false);
        });
        backdrop?.addEventListener('click', () => settle(false));
        cancelBtn?.addEventListener('click', () => settle(false));
        confirmBtn?.addEventListener('click', () => settle(true));
    }

    function omlxConfirm(options) {
        const opts = typeof options === 'string' ? { message: options } : (options || {});
        const dialog = document.getElementById('omlx-confirm-dialog');
        if (!dialog) {
            return Promise.resolve(false);
        }
        bindConfirmDialog(dialog);

        if (activeConfirm) {
            dialog._omlxSettle(false);
        }

        const titleEl = dialog.querySelector('#omlx-confirm-title');
        const messageEl = dialog.querySelector('#omlx-confirm-message');
        const cancelBtn = dialog.querySelector('[data-confirm-cancel]');
        const confirmBtn = dialog.querySelector('[data-confirm-accept]');

        const isDanger = opts.variant === 'danger';
        const defaultTitle = isDanger
            ? translate('feedback.confirm.danger_title', 'Confirm action')
            : translate('feedback.confirm.title', 'Confirm');
        const defaultConfirm = isDanger
            ? translate('feedback.confirm.danger_button', 'Continue')
            : translate('feedback.confirm.ok', 'Confirm');
        const defaultCancel = translate('feedback.confirm.cancel', 'Cancel');

        if (titleEl) titleEl.textContent = opts.title || defaultTitle;
        if (messageEl) messageEl.textContent = opts.message || '';
        if (cancelBtn) cancelBtn.textContent = opts.cancelLabel || defaultCancel;
        if (confirmBtn) {
            confirmBtn.textContent = opts.confirmLabel || defaultConfirm;
            confirmBtn.className = isDanger
                ? 'px-5 py-2.5 text-sm font-medium text-white bg-red-600 rounded-full hover:bg-red-700 transition-colors'
                : 'px-5 py-2.5 text-sm font-medium bg-accent text-accent-fg rounded-full hover:bg-accent-hover transition-colors';
        }

        return new Promise((resolve) => {
            activeConfirm = {
                resolve,
                previousFocus: document.activeElement,
            };
            if (!dialog.open) {
                dialog.showModal();
            }
            const focusTarget = isDanger ? cancelBtn : confirmBtn;
            (focusTarget || cancelBtn || confirmBtn)?.focus();
        });
    }

    window.omlxAnnounce = omlxAnnounce;
    window.omlxToast = omlxToast;
    window.omlxConfirm = omlxConfirm;
})();
