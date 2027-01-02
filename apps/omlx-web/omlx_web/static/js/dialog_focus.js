(function (global) {
    'use strict';

    const dialogReturnFocus = new WeakMap();

    const TABBABLE_SELECTOR = [
        'a[href]',
        'area[href]',
        'button',
        'input:not([type="hidden"])',
        'select',
        'textarea',
        'audio[controls]',
        'video[controls]',
        'details > summary:first-of-type',
        '[contenteditable]:not([contenteditable="false"])',
        '[tabindex]',
    ].join(', ');

    const DOC_POS_PRECEDING = 2;
    const DOC_POS_FOLLOWING = 4;
    const DOC_POS_CONTAINS = 8;

    function isDirectFirstSummary(el, details) {
        if (!el || !details) return false;
        const tag = typeof el.tagName === 'string' ? el.tagName.toUpperCase() : '';
        if (tag !== 'SUMMARY') return false;
        if (el.parentElement !== undefined && el.parentElement !== details) return false;
        if (details.children && typeof details.children.length === 'number') {
            for (let i = 0; i < details.children.length; i += 1) {
                const child = details.children[i];
                const childTag =
                    child && typeof child.tagName === 'string' ? child.tagName.toUpperCase() : '';
                if (childTag === 'SUMMARY') {
                    return child === el;
                }
            }
        }
        return true;
    }

    function isInsideClosedDetails(el) {
        if (!el || typeof el.closest !== 'function') return false;
        const closedDetails = el.closest('details:not([open])');
        if (!closedDetails) return false;
        if (closedDetails === el || isDirectFirstSummary(el, closedDetails)) {
            const parent = closedDetails.parentElement;
            return Boolean(
                parent &&
                    typeof parent.closest === 'function' &&
                    parent.closest('details:not([open])'),
            );
        }
        return true;
    }

    function isElementFocusable(el) {
        if (!el || el.isConnected === false || typeof el.focus !== 'function') return false;
        if (el.disabled) return false;
        if (typeof el.matches === 'function' && el.matches(':disabled')) return false;
        if (typeof el.closest === 'function' && el.closest('[inert]')) return false;
        if (isInsideClosedDetails(el)) return false;
        if (typeof el.getClientRects === 'function' && !el.getClientRects().length) return false;
        if (typeof getComputedStyle === 'function') {
            try {
                const style = getComputedStyle(el);
                if (style && (style.visibility === 'hidden' || style.display === 'none'))
                    return false;
            } catch (_err) {
                // Ignore non-Element mocks in unit tests.
            }
        }
        return true;
    }

    function getTabbableControls(container) {
        if (!container || typeof container.querySelectorAll !== 'function') return [];
        return Array.from(container.querySelectorAll(TABBABLE_SELECTOR)).filter(
            (el) => (el.tabIndex === undefined || el.tabIndex >= 0) && isElementFocusable(el),
        );
    }

    function syncModalDialog(el, isOpen) {
        if (!el || typeof el.showModal !== 'function') return;
        if (isOpen) {
            if (!el.open) {
                const opener = document.activeElement;
                if (opener && opener !== document.body && !el.contains(opener)) {
                    dialogReturnFocus.set(el, opener);
                } else {
                    dialogReturnFocus.delete(el);
                }
                if (el.hasAttribute && el.hasAttribute('x-cloak')) {
                    el.removeAttribute('x-cloak');
                }
                el.showModal();
            }
            return;
        }
        if (el.open) {
            const opener = dialogReturnFocus.get(el);
            dialogReturnFocus.delete(el);
            el.close();
            if (opener && opener.isConnected && typeof opener.focus === 'function') {
                opener.focus();
            }
        }
    }

    function trapDialogFocus(event) {
        const container = event.currentTarget;
        if (!container) return;
        const controls = getTabbableControls(container);
        if (!controls.length) {
            event.preventDefault();
            const fallback =
                typeof container.querySelector === 'function'
                    ? container.querySelector('[autofocus]') || container
                    : container;
            if (fallback && typeof fallback.focus === 'function') {
                fallback.focus();
            }
            return;
        }
        const active = typeof document !== 'undefined' ? document.activeElement : null;
        const first = controls[0];
        const last = controls[controls.length - 1];
        const index = controls.indexOf(active);

        if (index >= 0) {
            if (event.shiftKey ? index === 0 : index === controls.length - 1) {
                event.preventDefault();
                const target = event.shiftKey ? last : first;
                if (target && typeof target.focus === 'function') {
                    target.focus();
                }
            }
            return;
        }

        const activeInsideContainer = Boolean(
            active && typeof container.contains === 'function' && container.contains(active),
        );
        if (!activeInsideContainer) {
            event.preventDefault();
            const target = event.shiftKey ? last : first;
            if (target && typeof target.focus === 'function') {
                target.focus();
            }
            return;
        }

        if (event.shiftKey) {
            const beforeFirst =
                active === container ||
                (typeof active.compareDocumentPosition === 'function' &&
                    (active.compareDocumentPosition(first) & DOC_POS_FOLLOWING) !== 0);
            if (beforeFirst) {
                event.preventDefault();
                if (last && typeof last.focus === 'function') {
                    last.focus();
                }
            }
            return;
        }

        if (active !== container && typeof active.compareDocumentPosition === 'function') {
            const pos = active.compareDocumentPosition(last);
            const afterLast = (pos & DOC_POS_PRECEDING) !== 0 && (pos & DOC_POS_CONTAINS) === 0;
            if (afterLast) {
                event.preventDefault();
                if (first && typeof first.focus === 'function') {
                    first.focus();
                }
            }
        }
    }

    function resolveCandidate(candidate) {
        if (!candidate) return null;
        if (typeof candidate === 'function') return candidate();
        if (typeof candidate === 'string' && typeof document !== 'undefined') {
            if (typeof document.querySelector === 'function') {
                return document.querySelector(candidate);
            }
            return null;
        }
        return candidate;
    }

    function focusCandidate(candidate, { allowProgrammaticTabIndex = false } = {}) {
        const list = Array.isArray(candidate) ? candidate : [candidate];
        for (const item of list) {
            const el = resolveCandidate(item);
            if (!el) continue;
            if (allowProgrammaticTabIndex && typeof el.setAttribute === 'function'
                && (el.tabIndex === undefined || el.tabIndex < 0)) {
                el.setAttribute('tabindex', '-1');
            }
            if (isElementFocusable(el)) {
                el.focus();
                return el;
            }
        }
        return null;
    }

    function restoreFocusToTarget(target, fallback = null) {
        return focusCandidate(target) || focusCandidate(fallback, { allowProgrammaticTabIndex: true });
    }

    function createDisclosureFocusManager({ resolveTrigger = null, resolveFallback = null } = {}) {
        let savedOpener = null;
        let savedKey = null;

        function recordOpener(triggerEl = null, key = null) {
            const active = typeof document !== 'undefined' ? document.activeElement : null;
            const body = typeof document !== 'undefined' ? document.body : null;
            const candidate = triggerEl || (active && active !== body ? active : null);
            savedOpener = candidate && candidate !== body ? candidate : null;
            savedKey = key != null && key !== '' ? String(key) : null;
        }

        function focusPanel(panelEl, preferredTarget = null) {
            if (preferredTarget && focusCandidate(preferredTarget)) {
                return document.activeElement;
            }
            if (!panelEl) return null;
            const controls = getTabbableControls(panelEl);
            if (controls.length) {
                controls[0].focus();
                return controls[0];
            }
            return focusCandidate(panelEl, { allowProgrammaticTabIndex: true });
        }

        function restoreFocus({ key = null, resolveTrigger: overrideTrigger = null, fallback = null } = {}) {
            const opener = savedOpener;
            const lookupKey = key != null && key !== '' ? String(key) : savedKey;
            savedOpener = null;
            savedKey = null;

            if (opener && isElementFocusable(opener)) {
                opener.focus();
                return opener;
            }
            const triggerResolver = overrideTrigger || resolveTrigger;
            if (lookupKey && typeof triggerResolver === 'function') {
                const resolved = triggerResolver(lookupKey);
                if (resolved && isElementFocusable(resolved)) {
                    resolved.focus();
                    return resolved;
                }
            }
            const fallbackCandidates = fallback != null
                ? fallback
                : (typeof resolveFallback === 'function' ? resolveFallback() : resolveFallback);
            return focusCandidate(fallbackCandidates, { allowProgrammaticTabIndex: true });
        }

        function handleEscape(event, onClose) {
            if (!event || event.key !== 'Escape' || event.defaultPrevented) return false;
            if (typeof event.preventDefault === 'function') event.preventDefault();
            if (typeof event.stopPropagation === 'function') event.stopPropagation();
            if (typeof onClose === 'function') onClose();
            return true;
        }

        function clear() {
            savedOpener = null;
            savedKey = null;
        }

        return {
            recordOpener,
            focusPanel,
            restoreFocus,
            handleEscape,
            clear,
        };
    }

    function isFocusCandidateEligible(el) {
        return isElementFocusable(el);
    }

    function resolveFocusCandidates(candidates, root) {
        const list = Array.isArray(candidates) ? candidates : [candidates];
        const queryRoot = root || (typeof document !== 'undefined' ? document : null);
        const resolved = [];
        for (const item of list) {
            if (!item) continue;
            if (typeof item === 'function') {
                try {
                    const result = item();
                    if (result) {
                        resolved.push(...resolveFocusCandidates(result, queryRoot));
                    }
                } catch (_) {
                    // Skip stale or throwing candidate getters.
                }
            } else if (typeof item === 'string') {
                if (!queryRoot) continue;
                if (typeof queryRoot.querySelectorAll === 'function') {
                    resolved.push(...Array.from(queryRoot.querySelectorAll(item)));
                } else if (typeof queryRoot.querySelector === 'function') {
                    const found = queryRoot.querySelector(item);
                    if (found) resolved.push(found);
                }
            } else if (Array.isArray(item)) {
                resolved.push(...resolveFocusCandidates(item, queryRoot));
            } else {
                resolved.push(item);
            }
        }
        return resolved;
    }

    function omlxRestoreFocus(candidates, options) {
        const opts = options || {};
        const run = () => {
            const elements = resolveFocusCandidates(candidates, opts.root);
            for (const el of elements) {
                if (isFocusCandidateEligible(el)) {
                    if (opts.preventScroll) {
                        el.focus({ preventScroll: true });
                    } else {
                        el.focus();
                    }
                    return el;
                }
            }
            return null;
        };

        if (opts.immediate) {
            return run();
        }
        const hasRaf = typeof global !== 'undefined' && typeof global.requestAnimationFrame === 'function';
        const schedule = () => (hasRaf ? global.requestAnimationFrame(run) : run());
        if (typeof opts.nextTick === 'function') {
            opts.nextTick(schedule);
            return null;
        }
        if (hasRaf) {
            global.requestAnimationFrame(run);
            return null;
        }
        return run();
    }

    if (global) {
        global.syncModalDialog = syncModalDialog;
        global.trapDialogFocus = trapDialogFocus;
        global.getTabbableControls = getTabbableControls;
        global.createDisclosureFocusManager = createDisclosureFocusManager;
        global.restoreFocusToTarget = restoreFocusToTarget;
        global.omlxRestoreFocus = omlxRestoreFocus;
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = {
            syncModalDialog,
            trapDialogFocus,
            getTabbableControls,
            createDisclosureFocusManager,
            restoreFocusToTarget,
            omlxRestoreFocus,
        };
    }
})(typeof window !== 'undefined' ? window : globalThis);
