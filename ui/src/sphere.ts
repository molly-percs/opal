/**
 * Opal Free-Floating Aurora Wave:
 * Pure weightless iridescent light ribbon moving freely in open space
 * with zero circular clip, zero bubble rim, and zero glass shell.
 */

export type SphereTheme = "prism" | "warm";

export class OpalSphere {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly w: number;
  private readonly h: number;
  private readonly dpr: number;
  private phase = Math.random() * Math.PI * 2;
  private energy = 0;

  constructor(
    public readonly canvas: HTMLCanvasElement,
    public theme: SphereTheme,
    sizePx: number,
  ) {
    this.w = Math.round(sizePx * 1.28);
    this.h = sizePx;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(this.w * this.dpr);
    canvas.height = Math.round(this.h * this.dpr);
    canvas.style.width = `${this.w}px`;
    canvas.style.height = `${this.h}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2d canvas unavailable");
    this.ctx = ctx;
    this.draw(0, 0);
  }

  public step(dt: number, targetEnergy: number): void {
    this.energy += (targetEnergy - this.energy) * 0.22;
    const speed = this.theme === "prism" ? 1.4 + this.energy * 3.5 : 0.85;
    this.phase += dt * speed;
    this.draw(this.phase, this.energy);
  }

  private draw(t: number, lvl: number): void {
    const ctx = this.ctx;
    const sw = this.w * this.dpr;
    const sh = this.h * this.dpr;
    const cx = sw * 0.5;
    const cy = sh * 0.5;
    const rx = sw * 0.42;
    const ry = sh * 0.42;

    ctx.clearRect(0, 0, sw, sh);
    ctx.save();

    // Opal active (pastel rose, ice cyan, pearl) vs paused/waiting (warm pastel orange, soft peach)
    const c1 = this.theme === "prism" ? [244, 174, 212] : [246, 186, 126];
    const c2 = this.theme === "prism" ? [148, 224, 255] : [255, 224, 174];
    const c3 = this.theme === "prism" ? [232, 214, 255] : [244, 154, 108];

    const amp = 0.22 + lvl * 0.42;

    // 1. Soft, free-floating atmospheric color wisps (zero border, zero circle clip)
    ctx.save();
    ctx.filter = `blur(${Math.max(2.0, ry * 0.22).toFixed(1)}px)`;

    const g1x = cx - rx * (0.34 + 0.16 * Math.sin(t * 0.88));
    const g1y = cy + ry * (0.14 + 0.22 * Math.cos(t * 1.12));
    const cl1 = ctx.createRadialGradient(g1x, g1y, 0, g1x, g1y, ry * (0.72 + lvl * 0.20));
    cl1.addColorStop(0, `rgba(${c1[0]},${c1[1]},${c1[2]},${(0.62 + lvl * 0.22).toFixed(3)})`);
    cl1.addColorStop(0.55, `rgba(${c1[0]},${c1[1]},${c1[2]},0.16)`);
    cl1.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = cl1;
    ctx.fillRect(0, 0, sw, sh);

    const g2x = cx + rx * (0.34 + 0.16 * Math.cos(t * 0.82));
    const g2y = cy - ry * (0.10 - 0.22 * Math.sin(t * 1.18));
    const cl2 = ctx.createRadialGradient(g2x, g2y, 0, g2x, g2y, ry * (0.72 + lvl * 0.20));
    cl2.addColorStop(0, `rgba(${c2[0]},${c2[1]},${c2[2]},${(0.60 + lvl * 0.22).toFixed(3)})`);
    cl2.addColorStop(0.55, `rgba(${c2[0]},${c2[1]},${c2[2]},0.15)`);
    cl2.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = cl2;
    ctx.fillRect(0, 0, sw, sh);

    // 2. Multi-layered fluid S-curve plasma ribbons moving freely in open space
    const ribbonPasses = [
      { width: ry * (0.46 + lvl * 0.22), alpha: 0.34, offset: 0.0, blur: ry * 0.20 },
      { width: ry * (0.24 + lvl * 0.14), alpha: 0.56, offset: 0.55, blur: ry * 0.11 },
      { width: ry * (0.11 + lvl * 0.07), alpha: 0.78, offset: 1.05, blur: ry * 0.05 },
    ];
    for (const p of ribbonPasses) {
      ctx.filter = `blur(${Math.max(0.8, p.blur).toFixed(1)}px)`;
      const grad = ctx.createLinearGradient(cx - rx, cy - ry * 0.2, cx + rx, cy + ry * 0.25);
      grad.addColorStop(0.0, `rgba(${c1[0]},${c1[1]},${c1[2]},0)`);
      grad.addColorStop(0.18, `rgba(${c1[0]},${c1[1]},${c1[2]},${p.alpha})`);
      grad.addColorStop(0.50, `rgba(${c3[0]},${c3[1]},${c3[2]},${Math.min(0.92, p.alpha + 0.14)})`);
      grad.addColorStop(0.82, `rgba(${c2[0]},${c2[1]},${c2[2]},${p.alpha})`);
      grad.addColorStop(1.0, `rgba(${c2[0]},${c2[1]},${c2[2]},0)`);

      const y0 = cy - ry * (0.14 + 0.22 * Math.sin(t * 1.05 + p.offset));
      const y1 = cy + ry * (0.30 + amp * Math.sin(t * 1.65 + p.offset));
      const y2 = cy - ry * (0.20 + amp * Math.cos(t * 1.40 + p.offset));
      const y3 = cy + ry * (0.12 + 0.22 * Math.sin(t * 0.92 + p.offset));

      ctx.beginPath();
      ctx.moveTo(cx - rx * 0.96, y0);
      ctx.bezierCurveTo(cx - rx * 0.32, y1, cx + rx * 0.32, y2, cx + rx * 0.96, y3);
      ctx.strokeStyle = grad;
      ctx.lineWidth = p.width;
      ctx.lineCap = "round";
      ctx.stroke();
    }
    ctx.restore();

    // 3. Elliptical radial feather guaranteeing exact alpha=0 before touching any of the four canvas edges
    ctx.globalCompositeOperation = "destination-in";
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(sw * 0.46, sh * 0.46);
    const feather = ctx.createRadialGradient(0, 0, 0.28, 0, 0, 1.0);
    feather.addColorStop(0.0, "rgba(0,0,0,1)");
    feather.addColorStop(0.62, "rgba(0,0,0,0.88)");
    feather.addColorStop(1.0, "rgba(0,0,0,0)");
    ctx.fillStyle = feather;
    ctx.fillRect(-1.2, -1.2, 2.4, 2.4);
    ctx.restore();

    ctx.restore();
  }
}
