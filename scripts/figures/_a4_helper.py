"""Helper to save both standalone tight figures and exact A4 vector artboards for Illustrator."""
import os

A4_W = 8.2677165  # 210 mm = 595.276 pt
A4_H = 11.692913  # 297 mm = 841.890 pt


def save_standalone_and_a4(fig, out_dir, stem, png_dpi=300, pdf_dpi=400, top_margin=0.032):
    """Save standalone .pdf/.png/.svg, then export an exact A4 vector artboard PDF."""
    for ext in ("pdf", "png", "svg"):
        out_path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(out_path, dpi=png_dpi if ext == "png" else pdf_dpi)
        print(f"Wrote {out_path}")

    a4_dir = os.path.join(out_dir, "a4_artboards")
    os.makedirs(a4_dir, exist_ok=True)
    a4_path = os.path.join(a4_dir, f"{stem}_a4.pdf")

    w0, h0 = fig.get_size_inches()
    if abs(w0 - A4_W) < 0.05 and abs(h0 - A4_H) < 0.05:
        fig.savefig(a4_path, dpi=pdf_dpi)
        print(f"Wrote {a4_path} (native A4)")
        return

    # Capture original figure-fraction positions BEFORE resizing
    orig_axes = [(ax, ax.get_position().frozen()) for ax in fig.axes]
    orig_texts = [(t, t.get_position()) for t in fig.texts]
    orig_legs = []
    for leg in fig.legends:
        bb_raw = getattr(leg, "_bbox_to_anchor", None)
        if bb_raw is not None:
            inner = getattr(bb_raw, "_bbox", bb_raw)
            if hasattr(inner, "x0"):
                orig_legs.append((leg, (inner.x0, inner.y0, inner.width, inner.height)))

    max_w = A4_W - 0.25
    max_h = A4_H * (1.0 - 2 * top_margin)
    scale = min(1.0, max_w / w0, max_h / h0)
    w_eff = w0 * scale
    h_eff = h0 * scale

    sx = w_eff / A4_W
    sy = h_eff / A4_H
    dx = 0.5 * (1.0 - sx)
    dy = 1.0 - top_margin - sy

    fig.set_size_inches(A4_W, A4_H, forward=True)

    for ax, pos in orig_axes:
        ax.set_position([dx + pos.x0 * sx, dy + pos.y0 * sy, pos.width * sx, pos.height * sy])

    for txt, (x, y) in orig_texts:
        txt.set_position((dx + x * sx, dy + y * sy))

    for leg, (x0, y0, bw, bh) in orig_legs:
        leg.set_bbox_to_anchor((dx + x0 * sx, dy + y0 * sy, bw * sx, bh * sy),
                               transform=fig.transFigure)

    fig.savefig(a4_path, dpi=pdf_dpi)
    print(f"Wrote {a4_path} (mapped {w0:.2f}x{h0:.2f} in -> A4)")
