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

    function applyLang(el, lang) {
        if (!el) return;
        const resolved = typeof lang === 'string' ? lang.trim() : '';
        if (resolved) {
            el.setAttribute('lang', resolved);
        } else {
            el.removeAttribute('lang');
        }
    }

    function translateLang(key) {
        if (typeof window.tLang === 'function') {
            return window.tLang(key) || '';
        }
        return '';
    }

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

    function dismissToastEntry(entry) {
        if (!entry || entry.dismissed) return;
        entry.dismissed = true;
        if (entry.timer) {
            clearTimeout(entry.timer);
            entry.timer = null;
        }
        const idx = activeToasts.indexOf(entry);
        if (idx >= 0) activeToasts.splice(idx, 1);
        if (entry.el && entry.el.parentNode) {
            entry.el.parentNode.removeChild(entry.el);
        }
    }

    function scheduleDismiss(entry, duration) {
        if (entry.timer) {
            clearTimeout(entry.timer);
            entry.timer = null;
        }
        if (duration > 0) {
            entry.timer = setTimeout(() => dismissToastEntry(entry), duration);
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

        const toastLang = typeof options.lang === 'string' ? options.lang.trim() : '';
        const existing = activeToasts.find((item) => item.dedupeKey === dedupeKey);
        if (existing) {
            if (existing.textEl) {
                applyLang(existing.textEl, toastLang);
                existing.textEl.textContent = text;
            }
            scheduleDismiss(existing, duration);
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
        wrapper.setAttribute('role', style.role);
        wrapper.setAttribute('aria-live', style.live);
        wrapper.setAttribute('aria-atomic', 'true');

        const inner = document.createElement('div');
        inner.className = `flex items-start gap-2.5 rounded-xl border px-3.5 py-2.5 text-sm leading-snug ${style.tone}`;

        const iconEl = document.createElement('i');
        iconEl.setAttribute('data-lucide', style.icon);
        iconEl.setAttribute('aria-hidden', 'true');
        iconEl.className = 'w-4 h-4 mt-0.5 flex-shrink-0';

        const textEl = document.createElement('span');
        textEl.className = 'flex-1 min-w-0 break-words';
        applyLang(textEl, toastLang);
        textEl.textContent = text;

        const dismissBtn = document.createElement('button');
        dismissBtn.type = 'button';
        dismissBtn.className = 'p-0.5 -mr-1 rounded opacity-70 hover:opacity-100 flex-shrink-0 transition-opacity focus-visible:ring-2';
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
            dismissed: false,
        };

        dismissBtn.addEventListener('click', () => dismissToastEntry(entry));

        container.appendChild(wrapper);
        processIcons(wrapper);
        activeToasts.push(entry);
        scheduleDismiss(entry, duration);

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
        const titleKey = isDanger ? 'feedback.confirm.danger_title' : 'feedback.confirm.title';
        const confirmKey = isDanger ? 'feedback.confirm.danger_button' : 'feedback.confirm.ok';
        const cancelKey = 'feedback.confirm.cancel';
        const defaultTitle = isDanger
            ? translate(titleKey, 'Confirm action')
            : translate(titleKey, 'Confirm');
        const defaultConfirm = isDanger
            ? translate(confirmKey, 'Continue')
            : translate(confirmKey, 'Confirm');
        const defaultCancel = translate(cancelKey, 'Cancel');

        if (titleEl) {
            applyLang(titleEl, opts.title ? (opts.titleLang || '') : translateLang(titleKey));
            titleEl.textContent = opts.title || defaultTitle;
        }
        if (messageEl) {
            applyLang(messageEl, opts.messageLang || '');
            messageEl.textContent = opts.message || '';
        }
        if (cancelBtn) {
            applyLang(cancelBtn, opts.cancelLabel ? (opts.cancelLang || '') : translateLang(cancelKey));
            cancelBtn.textContent = opts.cancelLabel || defaultCancel;
        }
        if (confirmBtn) {
            applyLang(confirmBtn, opts.confirmLabel ? (opts.confirmLang || '') : translateLang(confirmKey));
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

    window.omlxToast = omlxToast;
    window.omlxConfirm = omlxConfirm;
})();
