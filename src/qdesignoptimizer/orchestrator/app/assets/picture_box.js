// Esc closes the large pre-render (layout.py `_picture_box`).
(function () {
    document.addEventListener("keydown", function (event) {
        if (event.key !== "Escape") return;
        var box = document.getElementById("picture-box");
        var close = document.getElementById("picture-close");
        if (box && close && getComputedStyle(box).display !== "none") {
            close.click();
        }
    });
})();
