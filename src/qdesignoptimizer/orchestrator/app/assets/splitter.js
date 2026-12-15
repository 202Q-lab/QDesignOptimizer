// The two dividers, dragged to share the room: between the left side
// (shared queue, projects) and the editor, and between the shared queue
// and the projects below it. Where each is put is kept in this browser
// (localStorage), so it stays across reloads.
(function () {
  "use strict";
  var root = document.documentElement;
  var BARS = [
    {
      bar: "qs-splitter", box: "qs-main",
      key: "qdo-orchestrator-left", name: "--qs-left",
      at: function (e, box) {
        return Math.min(Math.max(e.clientX - box.left, 280), box.width - 320) + "px";
      }
    },
    {
      bar: "qs-splitter-rows", box: "qs-left",
      key: "qdo-orchestrator-top", name: "--qs-top",
      // A part of the height: right in a window of another size too.
      at: function (e, box) {
        var px = Math.min(Math.max(e.clientY - box.top, 90), box.height - 90);
        return (100 * px / box.height).toFixed(2) + "%";
      }
    }
  ];

  BARS.forEach(function (one) {
    try {
      var kept = window.localStorage.getItem(one.key);
      if (kept) { root.style.setProperty(one.name, kept); }
    } catch (e) { /* no storage: the default */ }
  });

  document.addEventListener("mousedown", function (ev) {
    var one = BARS.find(function (x) {
      return ev.target.closest && ev.target.closest("#" + x.bar);
    });
    var main = one && document.getElementById(one.box);
    if (!main) { return; }
    var bar = document.getElementById(one.bar);
    ev.preventDefault();
    bar.classList.add("qs-active");
    var box = main.getBoundingClientRect();

    function move(e) {
      root.style.setProperty(one.name, one.at(e, box));
    }
    function up() {
      bar.classList.remove("qs-active");
      document.removeEventListener("mousemove", move);
      document.removeEventListener("mouseup", up);
      try {
        window.localStorage.setItem(one.key, root.style.getPropertyValue(one.name));
      } catch (e) { /* not kept */ }
    }
    document.addEventListener("mousemove", move);
    document.addEventListener("mouseup", up);
  });
}());
