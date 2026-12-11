// Insert result (the loop form): put the picked text in at the cursor of
// the expression box (in class qs-expr) last clicked or typed in; with none
// on the page, at the end of the step's last value. The box is written
// the way typing writes it, so Dash sees the change.
(function () {
    var last = null;

    // dcc.Input puts its className on a wrapper around the <input>.
    document.addEventListener("focusin", function (event) {
        var el = event.target;
        var tag = el && el.tagName;
        if ((tag === "INPUT" || tag === "TEXTAREA") && el.closest(".qs-expr")) {
            last = el;
        }
    });

    function target() {
        if (last && document.body.contains(last) && last.offsetParent !== null) {
            return last;
        }
        var step = document.querySelectorAll(
            '[id*="\\"block\\":\\"set\\""][id*="\\"field\\":\\"value\\""]'
        );
        return step.length ? step[step.length - 1] : null;
    }

    window.qsInsertAtCursor = function (picked) {
        var none = window.dash_clientside.no_update;
        if (!picked) {
            return none;
        }
        var el = target();
        if (!el) {
            return null;
        }
        var text = el.value || "";
        var start = el.selectionStart;
        var end = el.selectionEnd;
        if (start === null || start === undefined || el !== last) {
            start = end = text.length;
        }
        var setter = Object.getOwnPropertyDescriptor(
            Object.getPrototypeOf(el), "value"
        ).set;
        setter.call(el, text.slice(0, start) + picked + text.slice(end));
        el.dispatchEvent(new Event("input", { bubbles: true }));
        el.focus();
        var at = start + picked.length;
        el.setSelectionRange(at, at);
        return null;
    };
})();
