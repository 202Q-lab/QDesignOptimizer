// The report's links between its own sections ([loop L01](#l01-...)),
// in the GUI's report view: dcc.Markdown gives headings no id, so each
// heading of a report (class qs-report) gets the one the report links
// to -- GitHub's, as engine/report.py `anchor` makes it -- and a click on
// such a link scrolls to it in the pane (the page's address is left as
// it is).
(function () {
    function anchor(text) {
        return String(text)
            .trim()
            .toLowerCase()
            .replace(/[^\p{L}\p{N}_\- ]/gu, "")
            .replace(/ /g, "-");
    }

    function name(root) {
        var heads = root.querySelectorAll(
            ".qs-report h1, .qs-report h2, .qs-report h3, " +
            ".qs-report h4, .qs-report h5, .qs-report h6"
        );
        heads.forEach(function (h) {
            if (!h.id) {
                h.id = anchor(h.textContent);
            }
        });
    }

    var pending = false;
    new MutationObserver(function () {
        if (pending) {
            return;
        }
        pending = true;
        window.requestAnimationFrame(function () {
            pending = false;
            name(document);
        });
    }).observe(document.documentElement, { childList: true, subtree: true });

    document.addEventListener("click", function (event) {
        var link = event.target.closest && event.target.closest(".qs-report a");
        var href = link && link.getAttribute("href");
        if (!href || href.charAt(0) !== "#") {
            return;
        }
        var to = document.getElementById(decodeURIComponent(href.slice(1)));
        if (to) {
            event.preventDefault();
            to.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    });
})();
