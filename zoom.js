() => {
  // Zoom & pan for the "Start Frame" images (elem_id="template_frame") used to place SAM points.
  // - Mouse wheel over the frame: zoom in/out around the cursor
  // - Drag (while zoomed): pan
  // - Click (without dragging): add a point, exactly like before
  // Gradio converts a click into image pixels from the <img> bounding box, which includes CSS
  // transforms, so points stay accurate at any zoom level.
  if (window.__matanyoneZoom) return;
  window.__matanyoneZoom = true;

  const MAX_ZOOM = 16;
  const DRAG_THRESHOLD = 4;
  let drag = null;
  let suppressClick = false;

  const frameOf = (el) => (el && el.closest ? el.closest("#template_frame") : null);
  const imgOf = (frame) => frame.querySelector(".image-frame img") || frame.querySelector("img");

  const stateOf = (frame) => {
    if (!frame.__zoom) frame.__zoom = { s: 1, tx: 0, ty: 0, nw: 0, nh: 0 };
    return frame.__zoom;
  };

  const ensureOverlay = (frame) => {
    if (frame.__zoomOverlay && frame.contains(frame.__zoomOverlay)) return frame.__zoomOverlay;
    if (getComputedStyle(frame).position === "static") frame.style.position = "relative";
    const bar = document.createElement("div");
    bar.className = "mz-bar";
    bar.innerHTML =
      '<button type="button" data-mz="out" title="Zoom out">&minus;</button>' +
      '<span class="mz-level">100%</span>' +
      '<button type="button" data-mz="in" title="Zoom in">+</button>' +
      '<button type="button" data-mz="reset" title="Reset zoom">Fit</button>' +
      '<span class="mz-hint">wheel: zoom &middot; drag: pan</span>';
    bar.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      e.preventDefault();
      e.stopPropagation();
      const img = imgOf(frame);
      if (!img) return;
      const st = stateOf(frame);
      if (b.dataset.mz === "reset") return setZoom(frame, img, 1);
      // zoom around the centre of the visible area
      const cx = img.offsetWidth / 2, cy = img.offsetHeight / 2;
      const factor = b.dataset.mz === "in" ? 1.5 : 1 / 1.5;
      zoomAt(frame, img, st.s * factor, cx, cy);
    });
    frame.appendChild(bar);
    frame.__zoomOverlay = bar;
    return bar;
  };

  const apply = (frame, img) => {
    const st = stateOf(frame);
    const w = img.offsetWidth, h = img.offsetHeight;
    // keep the image covering its box
    st.tx = Math.min(0, Math.max(w - st.s * w, st.tx));
    st.ty = Math.min(0, Math.max(h - st.s * h, st.ty));
    img.style.transformOrigin = "0 0";
    img.style.transform = st.s === 1 ? "" : `translate(${st.tx}px, ${st.ty}px) scale(${st.s})`;
    img.style.cursor = st.s > 1 ? "crosshair" : "";
    // show real pixels once we are past native resolution
    const shown = Math.min(w / (img.naturalWidth || w), h / (img.naturalHeight || h)) * st.s;
    img.style.imageRendering = shown >= 2 ? "pixelated" : "";
    const box = img.parentElement;
    if (box) box.style.overflow = "hidden";
    const bar = ensureOverlay(frame);
    bar.querySelector(".mz-level").textContent = Math.round(st.s * 100) + "%";
  };

  // zoom to `s`, keeping the point (cx, cy) — in untransformed image-box coordinates — fixed
  const zoomAt = (frame, img, s, cx, cy) => {
    const st = stateOf(frame);
    s = Math.min(MAX_ZOOM, Math.max(1, s));
    st.tx = cx - (cx - st.tx) * (s / st.s);
    st.ty = cy - (cy - st.ty) * (s / st.s);
    st.s = s;
    if (s === 1) { st.tx = 0; st.ty = 0; }
    apply(frame, img);
  };

  const setZoom = (frame, img, s) => {
    const st = stateOf(frame);
    st.s = s; st.tx = 0; st.ty = 0;
    apply(frame, img);
  };

  document.addEventListener("wheel", (e) => {
    const frame = frameOf(e.target);
    if (!frame || e.target.tagName !== "IMG") return;
    const img = imgOf(frame);
    if (!img || e.target !== img) return;
    const st = stateOf(frame);
    if (st.s <= 1 && e.deltaY > 0) return; // not zoomed: let the page scroll down
    e.preventDefault();
    const r = img.getBoundingClientRect();
    // r.left = layoutLeft + tx (transform-origin 0 0), so cursor in layout coords is:
    const cx = e.clientX - (r.left - st.tx);
    const cy = e.clientY - (r.top - st.ty);
    zoomAt(frame, img, st.s * Math.exp(-e.deltaY * 0.0015), cx, cy);
  }, { passive: false });

  document.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    const frame = frameOf(e.target);
    if (!frame || e.target.tagName !== "IMG") return;
    const st = stateOf(frame);
    if (st.s <= 1) return;
    drag = { frame, img: e.target, x: e.clientX, y: e.clientY, tx: st.tx, ty: st.ty, moved: false };
  });

  window.addEventListener("mousemove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
    drag.moved = true;
    drag.img.style.cursor = "grabbing";
    const st = stateOf(drag.frame);
    st.tx = drag.tx + dx;
    st.ty = drag.ty + dy;
    apply(drag.frame, drag.img);
    e.preventDefault();
  });

  window.addEventListener("mouseup", () => {
    if (!drag) return;
    if (drag.moved) {
      suppressClick = true;
      setTimeout(() => { suppressClick = false; }, 0);
      apply(drag.frame, drag.img);
    }
    drag = null;
  });

  // a drag must not add a SAM point
  window.addEventListener("click", (e) => {
    if (suppressClick && frameOf(e.target)) {
      e.stopPropagation();
      e.preventDefault();
      suppressClick = false;
    }
  }, true);

  // no native image drag (it would start a file drop on the upload area)
  document.addEventListener("dragstart", (e) => {
    if (frameOf(e.target) && e.target.tagName === "IMG") e.preventDefault();
  });

  // new image in a frame (each click repaints it): keep the zoom unless the frame size changed
  document.addEventListener("load", (e) => {
    const img = e.target;
    if (!img || img.tagName !== "IMG") return;
    const frame = frameOf(img);
    if (!frame) return;
    const st = stateOf(frame);
    if (st.nw !== img.naturalWidth || st.nh !== img.naturalHeight) {
      st.nw = img.naturalWidth; st.nh = img.naturalHeight;
      st.s = 1; st.tx = 0; st.ty = 0;
    }
    apply(frame, img);
  }, true);

  const css = document.createElement("style");
  css.textContent = `
    #template_frame .mz-bar {
      position: absolute; right: 8px; bottom: 8px; z-index: 20;
      display: flex; align-items: center; gap: 4px;
      padding: 3px 6px; border-radius: 8px;
      background: rgba(0,0,0,.65); color: #fff; font-size: 12px; line-height: 1;
      user-select: none;
    }
    #template_frame .mz-bar button {
      min-width: 24px; height: 22px; padding: 0 6px; border: 0;
      border-radius: 5px !important; background: rgba(255,255,255,.18); color: #fff; cursor: pointer;
    }
    #template_frame .mz-bar button:hover { background: rgba(255,255,255,.35); }
    #template_frame .mz-level { min-width: 40px; text-align: center; font-variant-numeric: tabular-nums; }
    #template_frame .mz-hint { opacity: .7; margin-left: 4px; }
  `;
  document.head.appendChild(css);
}
