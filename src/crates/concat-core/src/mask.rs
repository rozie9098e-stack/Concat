// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! A shape that keeps part of a clip's picture: a clip's mask.
//!
//! A mask is drawn analytically, as a signed distance from the shape's
//! edge, so it costs no texture and is sharp at any size. The distance is
//! measured in units of the picture's shorter side, which is what makes a
//! circle round on any aspect and a feather the same softness on a 720p
//! export and a 4K one. Negative is inside; the coverage falls from one to
//! zero across a band the feather sets, centred on the edge, and an
//! inverted mask keeps the outside instead.
//!
//! This is the one definition of the arithmetic. The GPU compositor runs a
//! line-for-line copy of it in WGSL (`concat-render`'s `MASK_WGSL`), and its
//! tests hold the two together; the CPU reference calls [`ShapeMask::coverage`]
//! directly. A change here is a change there.

/// Which shape a mask keeps. The order is the shader's numbering, one up:
/// zero there is "no mask".
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum MaskShape {
    /// One side of a straight line through the centre: the part above it,
    /// turned with the mask.
    Linear,
    /// A band either side of a line through the centre, `height` thick.
    Mirror,
    /// An ellipse filling the mask's box; a circle when it is square.
    #[default]
    Circle,
    /// The mask's box, its corners rounded by `roundness`.
    Rectangle,
    /// A heart filling the box, point down.
    Heart,
    /// A five-pointed star, point up.
    Star,
}

impl MaskShape {
    /// Every shape, in the order a picker lists them.
    pub const ALL: [MaskShape; 6] = [
        MaskShape::Linear,
        MaskShape::Mirror,
        MaskShape::Circle,
        MaskShape::Rectangle,
        MaskShape::Heart,
        MaskShape::Star,
    ];

    /// The name a document writes. Stable for ever.
    pub fn name(self) -> &'static str {
        match self {
            MaskShape::Linear => "linear",
            MaskShape::Mirror => "mirror",
            MaskShape::Circle => "circle",
            MaskShape::Rectangle => "rectangle",
            MaskShape::Heart => "heart",
            MaskShape::Star => "star",
        }
    }

    /// The shape a document names, if this build knows it.
    pub fn parse(name: &str) -> Option<MaskShape> {
        MaskShape::ALL
            .into_iter()
            .find(|shape| shape.name() == name.trim())
    }

    /// The shader's number for this shape: one up from its place in
    /// [`MaskShape::ALL`], zero being no mask at all.
    pub fn code(self) -> f32 {
        match self {
            MaskShape::Linear => 1.0,
            MaskShape::Mirror => 2.0,
            MaskShape::Circle => 3.0,
            MaskShape::Rectangle => 4.0,
            MaskShape::Heart => 5.0,
            MaskShape::Star => 6.0,
        }
    }

    /// Whether the box's width means anything: a line has no width, and a
    /// band only a thickness.
    pub fn has_width(self) -> bool {
        !matches!(self, MaskShape::Linear | MaskShape::Mirror)
    }

    /// Whether the box's height means anything: a line has none.
    pub fn has_height(self) -> bool {
        self != MaskShape::Linear
    }
}

/// A mask, at one instant: everything the compositor needs to weigh a
/// pixel of the picture by it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ShapeMask {
    /// What it keeps.
    pub shape: MaskShape,
    /// The centre's offset from the picture's centre, in fractions of the
    /// picture's width; positive is right.
    pub x: f64,
    /// The same down the picture's height; positive is down.
    pub y: f64,
    /// The box's width, in the picture's shorter side.
    pub width: f64,
    /// The box's height, in the picture's shorter side; a band's thickness.
    pub height: f64,
    /// Clockwise degrees about the centre.
    pub rotation: f64,
    /// How round a rectangle's corners are: zero square, one as round as
    /// the box's shorter half allows.
    pub roundness: f64,
    /// How soft the edge is, `0..=1`: the band the coverage falls across,
    /// as a fraction of half the picture's shorter side.
    pub feather: f64,
    /// Keeps the outside of the shape instead of the inside.
    pub invert: bool,
}

impl Default for ShapeMask {
    /// A circle in the middle, two thirds of the picture's shorter side
    /// across, with a hard edge.
    fn default() -> Self {
        ShapeMask {
            shape: MaskShape::Circle,
            x: 0.0,
            y: 0.0,
            width: 0.66,
            height: 0.66,
            rotation: 0.0,
            roundness: 0.0,
            feather: 0.0,
            invert: false,
        }
    }
}

/// The parts of a mask the shader takes, packed as it takes them: three
/// four-vectors, so a layer's mask rides along on its vertices.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MaskUniform {
    /// Shape code, invert (0 or 1), the feather band and the corner radius,
    /// the last two in short-side units.
    pub a: [f32; 4],
    /// The centre in fractions of the picture, from its centre, and the
    /// box's half width and half height in short-side units.
    pub b: [f32; 4],
    /// The cosine and sine of the turn, and the picture's width and height
    /// over its shorter side.
    pub c: [f32; 4],
}

impl MaskUniform {
    /// No mask: every pixel kept.
    pub const NONE: MaskUniform = MaskUniform {
        a: [0.0; 4],
        b: [0.0; 4],
        c: [1.0, 0.0, 1.0, 1.0],
    };
}

impl ShapeMask {
    /// What the shader takes for this mask over a picture `width` by
    /// `height`, with `pixel` the size of one output pixel in the picture's
    /// shorter side: the narrowest band an edge may have, so a hard edge is
    /// still smoothed over a pixel rather than stair-stepped.
    pub fn uniform(&self, width: f32, height: f32, pixel: f32) -> MaskUniform {
        let short = width.min(height).max(1.0);
        let finite = |value: f64, fallback: f64| {
            if value.is_finite() {
                value as f32
            } else {
                fallback as f32
            }
        };
        let half_w = (finite(self.width, 0.66) / 2.0).max(1e-4);
        let half_h = (finite(self.height, 0.66) / 2.0).max(1e-4);
        let band = (finite(self.feather, 0.0).clamp(0.0, 1.0) * 0.5).max(pixel.max(1e-6));
        let radius = finite(self.roundness, 0.0).clamp(0.0, 1.0) * half_w.min(half_h);
        let (sin, cos) = finite(self.rotation, 0.0).to_radians().sin_cos();
        MaskUniform {
            a: [
                self.shape.code(),
                if self.invert { 1.0 } else { 0.0 },
                band,
                radius,
            ],
            b: [finite(self.x, 0.0), finite(self.y, 0.0), half_w, half_h],
            c: [cos, sin, width / short, height / short],
        }
    }

    /// How much of the picture is kept at `u`, `v` - `0..1` across it as
    /// it is seen - over a picture `width` by `height`, with `pixel` as in
    /// [`ShapeMask::uniform`].
    pub fn coverage(&self, u: f32, v: f32, width: f32, height: f32, pixel: f32) -> f32 {
        coverage(&self.uniform(width, height, pixel), u, v)
    }
}

/// One anchor of a pen mask: where it sits, and the Bézier handles that
/// shape the curve into and out of it. The anchor is a fraction of the
/// picture from its centre - across in widths, down in heights, so
/// `[-0.5, -0.5]` is the picture's top-left corner - and a handle is an
/// offset from its anchor in the same fractions. No handle is a corner:
/// the curve arrives or leaves in a straight line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PathPoint {
    /// The anchor, as a fraction of the picture from its centre.
    pub anchor: [f64; 2],
    /// The handle shaping the curve into this anchor, relative to it.
    pub handle_in: Option<[f64; 2]>,
    /// The handle shaping the curve out of this anchor, relative to it.
    pub handle_out: Option<[f64; 2]>,
}

impl PathPoint {
    /// A corner at `anchor`: no handles, straight lines both ways.
    pub fn corner(anchor: [f64; 2]) -> PathPoint {
        PathPoint {
            anchor,
            handle_in: None,
            handle_out: None,
        }
    }

    /// A smooth point at `anchor` whose handles are `handle` out and its
    /// mirror in, so the curve runs through without a kink.
    pub fn smooth(anchor: [f64; 2], handle: [f64; 2]) -> PathPoint {
        PathPoint {
            anchor,
            handle_in: Some([-handle[0], -handle[1]]),
            handle_out: Some(handle),
        }
    }

    /// Whether either handle is pulled out.
    pub fn is_smooth(&self) -> bool {
        self.handle_in.is_some() || self.handle_out.is_some()
    }

    /// Every number finite.
    fn finite(&self) -> bool {
        self.anchor.iter().all(|v| v.is_finite())
            && [self.handle_in, self.handle_out]
                .into_iter()
                .flatten()
                .all(|h| h.iter().all(|v| v.is_finite()))
    }

    /// This point `t` of the way to `other`; a handle only one of them
    /// has grows out of (or shrinks into) the anchor.
    fn lerp(&self, other: &PathPoint, t: f64) -> PathPoint {
        let mix = |a: [f64; 2], b: [f64; 2]| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let handle = |a: Option<[f64; 2]>, b: Option<[f64; 2]>| match (a, b) {
            (None, None) => None,
            (a, b) => Some(mix(a.unwrap_or([0.0, 0.0]), b.unwrap_or([0.0, 0.0]))),
        };
        PathPoint {
            anchor: mix(self.anchor, other.anchor),
            handle_in: handle(self.handle_in, other.handle_in),
            handle_out: handle(self.handle_out, other.handle_out),
        }
    }
}

/// A freeform mask drawn with the pen: a closed Bézier path that keeps
/// what it covers. The points are as [`PathPoint`] says; `x`, `y` and
/// `rotation` move and turn the whole path about its centre the way they
/// do a shape's box, so dragging the mask, its keys and its scale all
/// mean the same thing for either kind.
#[derive(Clone, PartialEq, Debug)]
pub struct PathMask {
    /// The anchors, in order around the closed path.
    pub points: Vec<PathPoint>,
    /// The centre's offset from the picture's centre, in fractions of
    /// the picture's width; positive is right.
    pub x: f64,
    /// The same down the picture's height; positive is down.
    pub y: f64,
    /// Clockwise degrees about the centre.
    pub rotation: f64,
    /// How soft the edge is, `0..=1`, as a shape's feather.
    pub feather: f64,
    /// Keeps the outside of the path instead of the inside.
    pub invert: bool,
}

impl Default for PathMask {
    /// A rounded square in the middle, two thirds of the picture across:
    /// what a pen mask starts as before anyone draws on it.
    fn default() -> Self {
        let r = 1.0 / 3.0;
        let h = r * 0.55;
        PathMask {
            points: vec![
                PathPoint::smooth([0.0, -r], [h, 0.0]),
                PathPoint::smooth([r, 0.0], [0.0, h]),
                PathPoint::smooth([0.0, r], [-h, 0.0]),
                PathPoint::smooth([-r, 0.0], [0.0, -h]),
            ],
            x: 0.0,
            y: 0.0,
            rotation: 0.0,
            feather: 0.0,
            invert: false,
        }
    }
}

impl PathMask {
    /// The most anchors one pen mask holds. The mask pass packs a
    /// flattened path per mask; this is what keeps that packing - and
    /// a keyframed path's interpolation - bounded.
    pub const MAX_POINTS: usize = 64;

    /// The most straight pieces one path is flattened into for the mask
    /// pass, however many anchors it has.
    pub const MAX_FLAT: usize = 128;

    /// A path through `points`, unmoved, with a hard edge.
    pub fn new(points: Vec<PathPoint>) -> PathMask {
        PathMask {
            points,
            ..PathMask::default()
        }
    }

    /// Whether this path can cut: at least three anchors, at most
    /// [`PathMask::MAX_POINTS`], every number finite. One that cannot
    /// is left out of the stack rather than cutting wrongly.
    pub fn is_valid(&self) -> bool {
        (3..=Self::MAX_POINTS).contains(&self.points.len())
            && self.points.iter().all(PathPoint::finite)
            && [self.x, self.y, self.rotation, self.feather]
                .iter()
                .all(|v| v.is_finite())
    }

    /// The cubic segment from anchor `from` to the next anchor, as its
    /// four control points in picture fractions, the mask's own offset
    /// and turn not applied: what the monitor draws and hit-tests.
    pub fn segment(&self, from: usize) -> Option<[[f64; 2]; 4]> {
        let n = self.points.len();
        if n < 2 || from >= n {
            return None;
        }
        let a = &self.points[from];
        let b = &self.points[(from + 1) % n];
        let out = a.handle_out.unwrap_or([0.0, 0.0]);
        let into = b.handle_in.unwrap_or([0.0, 0.0]);
        Some([
            a.anchor,
            [a.anchor[0] + out[0], a.anchor[1] + out[1]],
            [b.anchor[0] + into[0], b.anchor[1] + into[1]],
            b.anchor,
        ])
    }

    /// A point on segment `from` at `t` along it, in picture fractions.
    pub fn segment_point(&self, from: usize, t: f64) -> Option<[f64; 2]> {
        let [p0, p1, p2, p3] = self.segment(from)?;
        Some(cubic(p0, p1, p2, p3, t.clamp(0.0, 1.0)))
    }

    /// Split segment `from` at `t`, putting a new anchor there with the
    /// curve unchanged (de Casteljau). False at the point cap or for a
    /// segment that is not there.
    pub fn insert_point(&mut self, from: usize, t: f64) -> bool {
        if self.points.len() >= Self::MAX_POINTS {
            return false;
        }
        let Some([p0, p1, p2, p3]) = self.segment(from) else {
            return false;
        };
        let t = t.clamp(0.05, 0.95);
        let mix = |a: [f64; 2], b: [f64; 2]| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let (q0, q1, q2) = (mix(p0, p1), mix(p1, p2), mix(p2, p3));
        let (r0, r1) = (mix(q0, q1), mix(q1, q2));
        let at = mix(r0, r1);
        let rel = |p: [f64; 2], anchor: [f64; 2]| {
            let d = [p[0] - anchor[0], p[1] - anchor[1]];
            (d[0].abs() > 1e-9 || d[1].abs() > 1e-9).then_some(d)
        };
        self.points[from].handle_out = rel(q0, p0);
        let next = (from + 1) % self.points.len();
        self.points[next].handle_in = rel(q2, p3);
        self.points.insert(
            from + 1,
            PathPoint {
                anchor: at,
                handle_in: rel(r0, at),
                handle_out: rel(r1, at),
            },
        );
        true
    }

    /// Take anchor `at` off. False when three anchors is all there is:
    /// a path of two is not a shape.
    pub fn remove_point(&mut self, at: usize) -> bool {
        if self.points.len() <= 3 || at >= self.points.len() {
            return false;
        }
        self.points.remove(at);
        true
    }

    /// Corner to smooth or back: a corner gains handles along the line
    /// from its neighbours, a smooth point loses both.
    pub fn toggle_smooth(&mut self, at: usize) -> bool {
        let n = self.points.len();
        if at >= n {
            return false;
        }
        if self.points[at].is_smooth() {
            self.points[at].handle_in = None;
            self.points[at].handle_out = None;
            return true;
        }
        if n < 3 {
            return false;
        }
        let prev = self.points[(at + n - 1) % n].anchor;
        let next = self.points[(at + 1) % n].anchor;
        let handle = [(next[0] - prev[0]) / 6.0, (next[1] - prev[1]) / 6.0];
        self.points[at].handle_in = Some([-handle[0], -handle[1]]);
        self.points[at].handle_out = Some(handle);
        true
    }

    /// This path scaled about the picture's centre by `factor`, as a
    /// shape's box is scaled about its own: anchors move out from the
    /// middle, handles grow, and the mask's offset still moves the whole
    /// path when it is flattened.
    pub fn scaled(&self, factor: f64) -> PathMask {
        let mut out = self.clone();
        for point in &mut out.points {
            point.anchor = [point.anchor[0] * factor, point.anchor[1] * factor];
            for h in [&mut point.handle_in, &mut point.handle_out]
                .into_iter()
                .flatten()
            {
                *h = [h[0] * factor, h[1] * factor];
            }
        }
        out
    }

    /// This path `t` of the way to `other`, for a keyframed path: point
    /// by point when both have the same anchors, and holding this one's
    /// points when they do not - a path that gained an anchor between
    /// keys jumps at the later key rather than morphing wrongly.
    pub fn interpolate(&self, other: &PathMask, t: f64) -> PathMask {
        let t = t.clamp(0.0, 1.0);
        let mix = |a: f64, b: f64| a + (b - a) * t;
        PathMask {
            points: interpolate_points(&self.points, &other.points, t),
            x: mix(self.x, other.x),
            y: mix(self.y, other.y),
            rotation: mix(self.rotation, other.rotation),
            feather: mix(self.feather, other.feather),
            invert: if t >= 1.0 { other.invert } else { self.invert },
        }
    }

    /// The path flattened to a polygon in the picture's shorter-side
    /// units - the space a shape's distance is measured in - with the
    /// mask's offset and turn applied. `aspect_w` and `aspect_h` are
    /// the picture's sides over its shorter one. At most
    /// [`PathMask::MAX_FLAT`] points: a curve is sampled evenly, a
    /// straight segment is one piece.
    pub fn flattened(&self, aspect_w: f32, aspect_h: f32) -> Vec<[f32; 2]> {
        let n = self.points.len();
        if n < 3 {
            return Vec::new();
        }
        let (sin, cos) = self.rotation.to_radians().sin_cos();
        let centre = [self.x * f64::from(aspect_w), self.y * f64::from(aspect_h)];
        let place = |p: [f64; 2]| -> [f32; 2] {
            let dx = (p[0] + self.x) * f64::from(aspect_w) - centre[0];
            let dy = (p[1] + self.y) * f64::from(aspect_h) - centre[1];
            [
                (centre[0] + dx * cos - dy * sin) as f32,
                (centre[1] + dx * sin + dy * cos) as f32,
            ]
        };
        let per_segment = (Self::MAX_FLAT / n).max(1);
        let mut out = Vec::with_capacity(n * per_segment);
        for from in 0..n {
            let Some([p0, p1, p2, p3]) = self.segment(from) else {
                continue;
            };
            let curved = self.points[from].handle_out.is_some()
                || self.points[(from + 1) % n].handle_in.is_some();
            let steps = if curved { per_segment } else { 1 };
            for step in 0..steps {
                out.push(place(cubic(p0, p1, p2, p3, step as f64 / steps as f64)));
            }
        }
        out
    }

    /// How much of the picture is kept at `u`, `v`, as
    /// [`ShapeMask::coverage`]. A path that cannot cut keeps all of it.
    pub fn coverage(&self, u: f32, v: f32, width: f32, height: f32, pixel: f32) -> f32 {
        if !self.is_valid() {
            return 1.0;
        }
        let short = width.min(height).max(1.0);
        let (aspect_w, aspect_h) = (width / short, height / short);
        let points = self.flattened(aspect_w, aspect_h);
        let p = [(u - 0.5) * aspect_w, (v - 0.5) * aspect_h];
        let band = (self.feather.clamp(0.0, 1.0) as f32 * 0.5).max(pixel.max(1e-6));
        let d = polygon_distance(&points, p);
        let kept = 1.0 - smoothstep(-band * 0.5, band * 0.5, d);
        if self.invert { 1.0 - kept } else { kept }
    }
}

/// `a`'s points `t` of the way to `b`'s, or `a`'s held when the counts
/// differ; see [`PathMask::interpolate`].
pub fn interpolate_points(a: &[PathPoint], b: &[PathPoint], t: f64) -> Vec<PathPoint> {
    if a.len() != b.len() {
        return a.to_vec();
    }
    let t = t.clamp(0.0, 1.0);
    a.iter().zip(b).map(|(a, b)| a.lerp(b, t)).collect()
}

/// A cubic Bézier at `t`.
fn cubic(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], t: f64) -> [f64; 2] {
    let u = 1.0 - t;
    let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    [
        a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
        a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1],
    ]
}

/// The signed distance from `p` to a closed polygon, in the polygon's
/// own units: negative inside (nonzero winding), the shader's
/// `mask_path_distance` line for line.
pub fn polygon_distance(points: &[[f32; 2]], p: [f32; 2]) -> f32 {
    if points.len() < 3 {
        return -1.0;
    }
    let mut nearest = f32::MAX;
    let mut winding = 0i32;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        let ba = [b[0] - a[0], b[1] - a[1]];
        let pa = [p[0] - a[0], p[1] - a[1]];
        let t = if dot2(ba) > 0.0 {
            (pa[0] * ba[0] + pa[1] * ba[1]) / dot2(ba)
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let d = [pa[0] - ba[0] * t, pa[1] - ba[1] * t];
        nearest = nearest.min(dot2(d).sqrt());
        // The winding number: an upward edge crossing the horizontal
        // through p to its right winds one way, a downward one back.
        let cross = ba[0] * pa[1] - ba[1] * pa[0];
        if a[1] <= p[1] {
            if b[1] > p[1] && cross > 0.0 {
                winding += 1;
            }
        } else if b[1] <= p[1] && cross < 0.0 {
            winding -= 1;
        }
    }
    if winding != 0 { -nearest } else { nearest }
}

/// What a mask is drawn from: one of the analytic shapes, or a pen path.
#[derive(Clone, PartialEq, Debug)]
pub enum MaskKind {
    /// A shape in a box.
    Shape(ShapeMask),
    /// A closed Bézier path.
    Path(PathMask),
}

impl MaskKind {
    /// The shape, when this is one.
    pub fn as_shape(&self) -> Option<&ShapeMask> {
        match self {
            MaskKind::Shape(shape) => Some(shape),
            MaskKind::Path(_) => None,
        }
    }

    /// The path, when this is one.
    pub fn as_path(&self) -> Option<&PathMask> {
        match self {
            MaskKind::Shape(_) => None,
            MaskKind::Path(path) => Some(path),
        }
    }

    /// Whether this mask can cut at all: a shape always can, a path
    /// only when it is a shape (see [`PathMask::is_valid`]).
    fn cuts(&self) -> bool {
        match self {
            MaskKind::Shape(_) => true,
            MaskKind::Path(path) => path.is_valid(),
        }
    }
}

/// How a mask joins the masks above it in its clip's list, the way a
/// compositor's masks always have: the first one that cuts starts from
/// nothing kept when it adds and from everything kept otherwise.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum MaskMode {
    /// Cuts nothing. The mask is kept - its shape, its keys, later its
    /// tracking - for a layer or an effect to use, without cutting the
    /// clip it is on.
    None,
    /// Keeps what it covers as well as what was kept: a union.
    #[default]
    Add,
    /// Takes away what it covers.
    Subtract,
    /// Keeps only what it and everything kept so far share.
    Intersect,
}

impl MaskMode {
    /// Every mode, in the order a picker lists them.
    pub const ALL: [MaskMode; 4] = [
        MaskMode::Add,
        MaskMode::Subtract,
        MaskMode::Intersect,
        MaskMode::None,
    ];

    /// The name a document writes. Stable for ever.
    pub fn name(self) -> &'static str {
        match self {
            MaskMode::None => "none",
            MaskMode::Add => "add",
            MaskMode::Subtract => "subtract",
            MaskMode::Intersect => "intersect",
        }
    }

    /// The mode a document names, if this build knows it.
    pub fn parse(name: &str) -> Option<MaskMode> {
        MaskMode::ALL
            .into_iter()
            .find(|mode| mode.name() == name.trim())
    }

    /// The shader's number for this mode.
    fn code(self) -> f32 {
        match self {
            MaskMode::None => 0.0,
            MaskMode::Add => 1.0,
            MaskMode::Subtract => 2.0,
            MaskMode::Intersect => 3.0,
        }
    }
}

/// One mask of a clip's list at one instant: what it is drawn from and
/// how it joins the ones above it.
#[derive(Clone, PartialEq, Debug)]
pub struct StackedMask {
    /// The shape or path, its feather and its invert.
    pub kind: MaskKind,
    /// How it joins the masks above it.
    pub mode: MaskMode,
    /// How much it counts, `0..=1`: a subtracting mask at half takes away
    /// half of what it covers.
    pub opacity: f64,
    /// How far its edge is moved out, in the picture's shorter side; in
    /// when negative. The feather stays centred on the moved edge.
    pub expand: f64,
}

impl StackedMask {
    /// A shape that adds, at full strength, its edge where it is drawn.
    pub fn adding(shape: ShapeMask) -> StackedMask {
        StackedMask {
            kind: MaskKind::Shape(shape),
            mode: MaskMode::Add,
            opacity: 1.0,
            expand: 0.0,
        }
    }

    /// A pen path that adds, at full strength, its edge where drawn.
    pub fn adding_path(path: PathMask) -> StackedMask {
        StackedMask {
            kind: MaskKind::Path(path),
            mode: MaskMode::Add,
            opacity: 1.0,
            expand: 0.0,
        }
    }
}

/// A clip's masks at one instant, top first: what keeps part of its
/// picture. Empty, or with nothing that cuts, it keeps all of it.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct MaskStack {
    /// The masks, top first.
    pub masks: Vec<StackedMask>,
}

/// A stack packed as the mask pass takes it: a header, four
/// four-vectors a mask - the first three a [`MaskUniform`] for a shape,
/// or for a path its code, invert and feather band, where its flattened
/// points start in `points` and how many there are, and the picture's
/// sides over its shorter one; the fourth the mode, the opacity and
/// the expansion - then every path's flattened points, in shorter-side
/// units.
#[derive(Clone, PartialEq, Debug)]
pub struct StackUniform {
    /// How many masks follow, then three spares.
    pub header: [f32; 4],
    /// Four four-vectors a mask.
    pub masks: Vec<[[f32; 4]; 4]>,
    /// The pen paths' flattened points, mask after mask.
    pub points: Vec<[f32; 2]>,
}

impl MaskStack {
    /// The most masks one picture is cut by. The mask pass's uniform has
    /// room for this many; past it, the rest are left out.
    pub const MAX: usize = 8;

    /// The most flattened path points one stack packs: every mask a
    /// pen path at its flattest. The mask pass's uniform has room for
    /// this many, two to a four-vector.
    pub const MAX_POINTS: usize = Self::MAX * PathMask::MAX_FLAT;

    /// Whether anything in the stack cuts the picture.
    pub fn cuts(&self) -> bool {
        self.masks
            .iter()
            .any(|mask| mask.mode != MaskMode::None && mask.kind.cuts())
    }

    /// The one shape the stack amounts to when it is a single adding mask
    /// at full strength with its edge where it is drawn: the case a layer
    /// draws with no pass of its own, the shape riding on its vertices.
    /// None for an empty stack and for anything more.
    pub fn analytic(&self) -> Option<&ShapeMask> {
        let mut cutting = self
            .masks
            .iter()
            .filter(|mask| mask.mode != MaskMode::None && mask.kind.cuts());
        let only = cutting.next()?;
        if cutting.next().is_some()
            || only.mode != MaskMode::Add
            || only.opacity < 1.0
            || only.expand != 0.0
        {
            return None;
        }
        only.kind.as_shape()
    }

    /// What the mask pass takes for this stack over a picture `width` by
    /// `height`, `pixel` as in [`ShapeMask::uniform`]. Only the masks that
    /// cut, at most [`MaskStack::MAX`] of them.
    pub fn uniform(&self, width: f32, height: f32, pixel: f32) -> StackUniform {
        let finite = |value: f64, fallback: f32| {
            if value.is_finite() {
                value as f32
            } else {
                fallback
            }
        };
        let short = width.min(height).max(1.0);
        let (aspect_w, aspect_h) = (width / short, height / short);
        let mut masks: Vec<[[f32; 4]; 4]> = Vec::new();
        let mut points: Vec<[f32; 2]> = Vec::new();
        for mask in self
            .masks
            .iter()
            .filter(|mask| mask.mode != MaskMode::None && mask.kind.cuts())
            .take(Self::MAX)
        {
            let extra = [
                mask.mode.code(),
                finite(mask.opacity, 1.0).clamp(0.0, 1.0),
                finite(mask.expand, 0.0).clamp(-0.5, 0.5),
                0.0,
            ];
            let packed = match &mask.kind {
                MaskKind::Shape(shape) => {
                    let packed = shape.uniform(width, height, pixel);
                    [packed.a, packed.b, packed.c, extra]
                }
                MaskKind::Path(path) => {
                    let flat = path.flattened(aspect_w, aspect_h);
                    let offset = points.len();
                    let count = flat
                        .len()
                        .min(Self::MAX_POINTS - offset.min(Self::MAX_POINTS));
                    points.extend_from_slice(&flat[..count]);
                    let band =
                        (finite(path.feather, 0.0).clamp(0.0, 1.0) * 0.5).max(pixel.max(1e-6));
                    [
                        [
                            7.0,
                            if path.invert { 1.0 } else { 0.0 },
                            band,
                            offset as f32,
                        ],
                        [count as f32, 0.0, 0.0, 0.0],
                        [aspect_w, aspect_h, 0.0, 0.0],
                        extra,
                    ]
                }
            };
            masks.push(packed);
        }
        StackUniform {
            header: [masks.len() as f32, 0.0, 0.0, 0.0],
            masks,
            points,
        }
    }

    /// The stack's uniform as the bytes the mask pass's `Params` holds:
    /// the header, then [`MaskStack::MAX`] masks, unused ones zero, then
    /// [`MaskStack::MAX_POINTS`] flattened path points, two to a
    /// four-vector, the unused ones zero.
    pub fn params_bytes(uniform: &StackUniform) -> Vec<u8> {
        let mut floats: Vec<f32> = uniform.header.to_vec();
        for slot in 0..Self::MAX {
            match uniform.masks.get(slot) {
                Some(mask) => floats.extend(mask.iter().flatten()),
                None => floats.extend([0.0; 16]),
            }
        }
        for slot in 0..Self::MAX_POINTS {
            match uniform.points.get(slot) {
                Some(point) => floats.extend(point),
                None => floats.extend([0.0; 2]),
            }
        }
        floats
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// How much of the picture the stack keeps at `u`, `v`, `0..1` across
    /// it as it is seen.
    pub fn coverage(&self, u: f32, v: f32, width: f32, height: f32, pixel: f32) -> f32 {
        stack_coverage(&self.uniform(width, height, pixel), u, v)
    }
}

/// How much of the picture a packed stack keeps at `u`, `v`: the mask
/// pass's `stack_coverage`, line for line.
pub fn stack_coverage(stack: &StackUniform, u: f32, v: f32) -> f32 {
    let count = stack.header[0].round() as usize;
    if count == 0 || stack.masks.is_empty() {
        return 1.0;
    }
    // The first mask that cuts sets where the stack starts: from nothing
    // kept when it adds, from everything kept when it takes away or
    // keeps only what it shares.
    let mut kept = if stack.masks[0][3][0].round() as i32 == 1 {
        0.0
    } else {
        1.0
    };
    for mask in stack.masks.iter().take(count) {
        let shape = MaskUniform {
            a: mask[0],
            b: mask[1],
            c: mask[2],
        };
        let [mode, opacity, grow, _] = mask[3];
        let k = if mask[0][0].round() as i32 == 7 {
            path_coverage_grown(stack, mask, u, v, grow)
        } else {
            coverage_grown(&shape, u, v, grow)
        };
        let covered = k * opacity;
        kept = match mode.round() as i32 {
            1 => kept + covered - kept * covered,
            2 => kept * (1.0 - covered),
            3 => kept * (1.0 - opacity + k * opacity),
            _ => kept,
        };
    }
    kept
}

/// How much of the picture a packed mask keeps at `u`, `v`: the shader's
/// `mask_coverage`, line for line.
pub fn coverage(mask: &MaskUniform, u: f32, v: f32) -> f32 {
    coverage_grown(mask, u, v, 0.0)
}

/// [`coverage`] with the edge moved out by `grow` short-side units, in by
/// a negative one: the shader's `mask_coverage_grown`, line for line.
pub fn coverage_grown(mask: &MaskUniform, u: f32, v: f32, grow: f32) -> f32 {
    let [code, invert, band, radius] = mask.a;
    if code < 0.5 {
        return 1.0;
    }
    let [x, y, half_w, half_h] = mask.b;
    let [cos, sin, aspect_w, aspect_h] = mask.c;
    // The pixel's offset from the mask's centre in short-side units, then
    // turned back into the mask's own frame (clockwise in y-down).
    let dx = (u - 0.5 - x) * aspect_w;
    let dy = (v - 0.5 - y) * aspect_h;
    let p = [dx * cos + dy * sin, -dx * sin + dy * cos];
    let d = distance(code, p, [half_w, half_h], radius) - grow;
    let kept = 1.0 - smoothstep(-band * 0.5, band * 0.5, d);
    if invert > 0.5 { 1.0 - kept } else { kept }
}

/// How much of the picture a packed pen path keeps at `u`, `v`, its
/// edge moved out by `grow`: the shader's `mask_path_coverage_grown`,
/// line for line.
pub fn path_coverage_grown(
    stack: &StackUniform,
    mask: &[[f32; 4]; 4],
    u: f32,
    v: f32,
    grow: f32,
) -> f32 {
    let [_, invert, band, offset] = mask[0];
    let count = mask[1][0].round().max(0.0) as usize;
    let offset = offset.round().max(0.0) as usize;
    let Some(points) = stack
        .points
        .get(offset..offset.saturating_add(count).min(stack.points.len()))
    else {
        return 1.0;
    };
    if points.len() < 3 {
        return 1.0;
    }
    let p = [(u - 0.5) * mask[2][0], (v - 0.5) * mask[2][1]];
    let d = polygon_distance(points, p) - grow;
    let kept = 1.0 - smoothstep(-band * 0.5, band * 0.5, d);
    if invert > 0.5 { 1.0 - kept } else { kept }
}

/// The signed distance from the shape's edge at `p`, in the mask's own
/// frame and short-side units: negative inside.
pub fn distance(code: f32, p: [f32; 2], half: [f32; 2], radius: f32) -> f32 {
    let [hx, hy] = half;
    match code.round() as i32 {
        1 => p[1],
        2 => p[1].abs() - hy,
        3 => ellipse(p, half),
        4 => rounded_box(p, half, radius),
        5 => {
            // The heart's own frame: y up, its point at the origin, its
            // lobes' tops at 1.1036 and its sides at ±0.6036. Fitted to the
            // box and measured back in the box's units.
            const SIDE: f32 = 0.603_553_4;
            const MID: f32 = 0.551_776_7;
            let q = [p[0] / hx * SIDE, MID - p[1] / hy * MID];
            heart(q) * (hx / SIDE).min(hy / MID)
        }
        6 => star(p[0] / hx, -p[1] / hy) * hx.min(hy),
        _ => -1.0,
    }
}

/// WGSL's `smoothstep`, for `edge0 < edge1`.
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// WGSL's `sign`: zero at zero, which Rust's `signum` is not.
fn sign(value: f32) -> f32 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn length(p: [f32; 2]) -> f32 {
    (p[0] * p[0] + p[1] * p[1]).sqrt()
}

fn dot2(p: [f32; 2]) -> f32 {
    p[0] * p[0] + p[1] * p[1]
}

/// An ellipse with these half axes. Exact on a circle; on an ellipse a
/// close approximation (Quilez's), which is what a feather band needs -
/// the edge itself, where the distance is zero, is exact either way.
fn ellipse(p: [f32; 2], r: [f32; 2]) -> f32 {
    let k0 = length([p[0] / r[0], p[1] / r[1]]);
    let k1 = length([p[0] / (r[0] * r[0]), p[1] / (r[1] * r[1])]);
    if k1 <= 1e-9 {
        return -r[0].min(r[1]);
    }
    k0 * (k0 - 1.0) / k1
}

/// A box with these half sides and corners rounded by `radius`.
fn rounded_box(p: [f32; 2], half: [f32; 2], radius: f32) -> f32 {
    let q = [p[0].abs() - half[0] + radius, p[1].abs() - half[1] + radius];
    length([q[0].max(0.0), q[1].max(0.0)]) + q[0].max(q[1]).min(0.0) - radius
}

/// Quilez's heart: y up, the point at the origin.
fn heart(p: [f32; 2]) -> f32 {
    let x = p[0].abs();
    let y = p[1];
    if y + x > 1.0 {
        return length([x - 0.25, y - 0.75]) - std::f32::consts::SQRT_2 / 4.0;
    }
    let m = (x + y).max(0.0) * 0.5;
    dot2([x, y - 1.0]).min(dot2([x - m, y - m])).sqrt() * sign(x - y)
}

/// Quilez's five-pointed star, outer radius one, y up, a point straight up.
fn star(x: f32, y: f32) -> f32 {
    const K1: [f32; 2] = [0.809_017, -0.587_785_24];
    const K2: [f32; 2] = [-0.809_017, -0.587_785_24];
    const INNER: f32 = 0.45;
    let mut p = [x.abs(), y];
    let d1 = (K1[0] * p[0] + K1[1] * p[1]).max(0.0) * 2.0;
    p = [p[0] - d1 * K1[0], p[1] - d1 * K1[1]];
    let d2 = (K2[0] * p[0] + K2[1] * p[1]).max(0.0) * 2.0;
    p = [p[0] - d2 * K2[0], p[1] - d2 * K2[1]];
    p[0] = p[0].abs();
    p[1] -= 1.0;
    let ba = [INNER * -K1[1] - 0.0, INNER * K1[0] - 1.0];
    let h = ((p[0] * ba[0] + p[1] * ba[1]) / dot2(ba)).clamp(0.0, 1.0);
    length([p[0] - ba[0] * h, p[1] - ba[1] * h]) * sign(p[1] * ba[0] - p[0] * ba[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(shape: MaskShape) -> ShapeMask {
        ShapeMask {
            shape,
            ..ShapeMask::default()
        }
    }

    /// On a square picture of 100 pixels a side, one pixel is a hundredth.
    const PIXEL: f32 = 0.01;

    fn kept(mask: &ShapeMask, u: f32, v: f32) -> f32 {
        mask.coverage(u, v, 100.0, 100.0, PIXEL)
    }

    #[test]
    fn every_shape_keeps_its_middle_and_drops_its_far_corner() {
        for shape in MaskShape::ALL {
            let mask = ShapeMask {
                shape,
                width: 0.5,
                height: 0.5,
                ..ShapeMask::default()
            };
            // The line keeps the half above it, so its "middle" is a hair
            // above the centre.
            let (u, v) = if shape == MaskShape::Linear {
                (0.5, 0.3)
            } else {
                (0.5, 0.5)
            };
            assert!(kept(&mask, u, v) > 0.999, "{shape:?} keeps its middle");
            assert!(
                kept(&mask, 0.98, 0.98) < 0.001,
                "{shape:?} drops the corner"
            );
            let inverted = ShapeMask {
                invert: true,
                ..mask
            };
            assert!(kept(&inverted, u, v) < 0.001, "{shape:?} inverted");
            assert!(kept(&inverted, 0.98, 0.98) > 0.999, "{shape:?} inverted");
        }
    }

    #[test]
    fn a_circle_is_exact_and_round_on_a_wide_picture() {
        let circle = mask(MaskShape::Circle);
        // Radius 0.33 of the short side. On the edge, half kept.
        let d = distance(3.0, [0.33, 0.0], [0.33, 0.33], 0.0);
        assert!(d.abs() < 1e-6);
        let d = distance(3.0, [0.0, 0.5], [0.33, 0.33], 0.0);
        assert!((d - 0.17).abs() < 1e-6, "{d}");
        // On a 200 by 100 picture the short side is the height, so the
        // edge is 33 pixels from the centre both ways: u is 0.5 + 33/200.
        let wide = |u: f32, v: f32| circle.coverage(u, v, 200.0, 100.0, PIXEL);
        assert!((wide(0.5 + 0.33 / 2.0, 0.5) - 0.5).abs() < 1e-3);
        assert!((wide(0.5, 0.5 + 0.33) - 0.5).abs() < 1e-3);
    }

    #[test]
    fn the_feather_is_a_smoothstep_centred_on_the_edge() {
        // Feather 0.4 is a band 0.2 of the short side wide, 0.1 each way.
        let soft = ShapeMask {
            feather: 0.4,
            ..mask(MaskShape::Circle)
        };
        let at = |r: f32| kept(&soft, 0.5 + r, 0.5);
        assert!((at(0.33) - 0.5).abs() < 1e-4, "half on the edge");
        assert!(at(0.33 - 0.1) > 0.9999, "all of it a band inside");
        assert!(at(0.33 + 0.1) < 1e-4, "none of it a band outside");
        // Halfway into the band, smoothstep's quarter: 0.15625 kept out.
        assert!((at(0.33 - 0.05) - 0.843_75).abs() < 1e-3);
        assert!((at(0.33 + 0.05) - 0.156_25).abs() < 1e-3);
        // A hard edge is still a pixel wide, not a step.
        let hard = mask(MaskShape::Circle);
        assert!((kept(&hard, 0.5 + 0.33, 0.5) - 0.5).abs() < 1e-3);
        assert!(kept(&hard, 0.5 + 0.33 + PIXEL, 0.5) < 1e-3);
    }

    #[test]
    fn a_rectangle_rounds_its_corners() {
        let half = [0.3, 0.2];
        // Square corners: the corner point is on the edge.
        assert!(distance(4.0, [0.3, 0.2], half, 0.0).abs() < 1e-6);
        // Fully round: the corner is cut, by r(√2 - 1) along the diagonal.
        let r = 0.2;
        let d = distance(4.0, [0.3, 0.2], half, r);
        assert!(
            (d - r * (std::f32::consts::SQRT_2 - 1.0)).abs() < 1e-5,
            "{d}"
        );
        // The middle of a side is untouched by the rounding.
        assert!(distance(4.0, [0.3, 0.0], half, r).abs() < 1e-6);
        assert!((distance(4.0, [0.0, 0.0], half, r) + 0.2).abs() < 1e-6);
    }

    #[test]
    fn the_line_and_the_band_turn_with_the_mask() {
        let line = mask(MaskShape::Linear);
        assert!(kept(&line, 0.5, 0.4) > 0.999);
        assert!(kept(&line, 0.5, 0.6) < 0.001);
        // Turned a quarter clockwise, "above" is the right: the line's
        // up points along +x once the frame is turned.
        let turned = ShapeMask {
            rotation: 90.0,
            ..line
        };
        assert!(kept(&turned, 0.6, 0.5) > 0.999);
        assert!(kept(&turned, 0.4, 0.5) < 0.001);
        let band = ShapeMask {
            height: 0.2,
            ..mask(MaskShape::Mirror)
        };
        assert!(kept(&band, 0.1, 0.5) > 0.999, "a band runs edge to edge");
        assert!(kept(&band, 0.5, 0.65) < 0.001);
        assert!((kept(&band, 0.5, 0.6) - 0.5).abs() < 1e-3);
    }

    #[test]
    fn the_heart_and_the_star_fill_their_box() {
        let half = [0.3, 0.3];
        // The heart's point is on the box's bottom edge, its lobes at the
        // top, its sides at the box's sides.
        assert!(distance(5.0, [0.0, 0.3], half, 0.0).abs() < 1e-4);
        assert!(distance(5.0, [0.0, 0.0], half, 0.0) < 0.0);
        assert!(distance(5.0, [0.0, -0.31], half, 0.0) > 0.0);
        // The notch between the lobes is outside.
        assert!(distance(5.0, [0.0, -0.28], half, 0.0) > 0.0);
        // Its widest, where the lobes' circles are, is the box's side.
        assert!(distance(5.0, [0.3, -0.1077], half, 0.0).abs() < 1e-3);
        // The star's top point is on the box's top edge; between two
        // points it is outside, and its middle is in.
        assert!(distance(6.0, [0.0, -0.3], half, 0.0).abs() < 1e-4);
        assert!(distance(6.0, [0.0, -0.2], half, 0.0) < 0.0);
        assert!(distance(6.0, [0.0, 0.0], half, 0.0) < 0.0);
        let between = [
            0.3 * 36f32.to_radians().sin(),
            -0.3 * 36f32.to_radians().cos(),
        ];
        assert!(distance(6.0, between, half, 0.0) > 0.0);
    }

    #[test]
    fn a_moved_mask_is_measured_from_its_own_centre() {
        let moved = ShapeMask {
            x: 0.25,
            y: -0.25,
            width: 0.2,
            height: 0.2,
            ..mask(MaskShape::Rectangle)
        };
        assert!(kept(&moved, 0.75, 0.25) > 0.999);
        assert!(kept(&moved, 0.5, 0.5) < 0.001);
    }

    #[test]
    fn names_round_trip_and_nonsense_is_survivable() {
        for shape in MaskShape::ALL {
            assert_eq!(MaskShape::parse(shape.name()), Some(shape));
        }
        assert_eq!(MaskShape::parse("blob"), None);
        let broken = ShapeMask {
            width: f64::NAN,
            feather: f64::INFINITY,
            ..ShapeMask::default()
        };
        let value = kept(&broken, 0.5, 0.5);
        assert!(value.is_finite());
        assert_eq!(coverage(&MaskUniform::NONE, 0.1, 0.9), 1.0);
    }

    fn circle(size: f64) -> ShapeMask {
        ShapeMask {
            width: size,
            height: size,
            ..ShapeMask::default()
        }
    }

    fn stack(masks: Vec<StackedMask>) -> MaskStack {
        MaskStack { masks }
    }

    fn stacked(stack: &MaskStack, u: f32, v: f32) -> f32 {
        stack.coverage(u, v, 100.0, 100.0, PIXEL)
    }

    #[test]
    fn a_circle_less_a_smaller_one_is_a_ring() {
        let ring = stack(vec![
            StackedMask::adding(circle(0.8)),
            StackedMask {
                mode: MaskMode::Subtract,
                ..StackedMask::adding(circle(0.4))
            },
        ]);
        assert!(stacked(&ring, 0.5, 0.5) < 1e-3, "the hole");
        assert!(stacked(&ring, 0.5 + 0.3, 0.5) > 0.999, "the band");
        assert!(stacked(&ring, 0.98, 0.98) < 1e-3, "outside");
        assert!(ring.analytic().is_none(), "two masks take the pass");
    }

    #[test]
    fn intersect_keeps_only_what_both_cover() {
        let lens = stack(vec![
            StackedMask::adding(ShapeMask {
                x: -0.15,
                ..circle(0.6)
            }),
            StackedMask {
                mode: MaskMode::Intersect,
                ..StackedMask::adding(ShapeMask {
                    x: 0.15,
                    ..circle(0.6)
                })
            },
        ]);
        assert!(stacked(&lens, 0.5, 0.5) > 0.999, "the overlap");
        assert!(stacked(&lens, 0.5 - 0.4, 0.5) < 1e-3, "only the left one");
        assert!(stacked(&lens, 0.5 + 0.4, 0.5) < 1e-3, "only the right one");
    }

    #[test]
    fn a_mask_set_to_none_cuts_nothing() {
        let kept = stack(vec![StackedMask {
            mode: MaskMode::None,
            ..StackedMask::adding(circle(0.2))
        }]);
        assert!(!kept.cuts());
        assert_eq!(stacked(&kept, 0.98, 0.98), 1.0);
        assert!(kept.uniform(100.0, 100.0, PIXEL).masks.is_empty());
        // A first cutting mask that takes away starts from everything.
        let hole = stack(vec![
            StackedMask {
                mode: MaskMode::None,
                ..StackedMask::adding(circle(0.9))
            },
            StackedMask {
                mode: MaskMode::Subtract,
                ..StackedMask::adding(circle(0.4))
            },
        ]);
        assert!(stacked(&hole, 0.5, 0.5) < 1e-3);
        assert!(stacked(&hole, 0.98, 0.98) > 0.999);
    }

    #[test]
    fn opacity_and_expansion_weigh_and_move_the_edge() {
        let half = stack(vec![StackedMask {
            opacity: 0.5,
            ..StackedMask::adding(circle(0.4))
        }]);
        assert!((stacked(&half, 0.5, 0.5) - 0.5).abs() < 1e-4);
        assert!(half.analytic().is_none(), "half strength takes the pass");
        // Radius 0.2 grown by 0.1: kept at 0.25 from the centre, not 0.35.
        let grown = stack(vec![StackedMask {
            expand: 0.1,
            ..StackedMask::adding(circle(0.4))
        }]);
        assert!(stacked(&grown, 0.5 + 0.25, 0.5) > 0.999);
        assert!((stacked(&grown, 0.5 + 0.3, 0.5) - 0.5).abs() < 1e-3);
        assert!(stacked(&grown, 0.5 + 0.35, 0.5) < 1e-3);
    }

    #[test]
    fn one_plain_adding_mask_draws_without_a_pass() {
        let one = stack(vec![StackedMask::adding(circle(0.4))]);
        assert_eq!(one.analytic(), Some(&circle(0.4)));
        // And the pass, run anyway, agrees with the shape alone.
        for (u, v) in [(0.5, 0.5), (0.7, 0.5), (0.6, 0.62), (0.9, 0.9)] {
            let shape = circle(0.4).coverage(u, v, 100.0, 100.0, PIXEL);
            assert!((stacked(&one, u, v) - shape).abs() < 1e-6);
        }
        assert_eq!(MaskStack::default().analytic(), None);
        assert_eq!(stacked(&MaskStack::default(), 0.1, 0.1), 1.0);
    }

    #[test]
    fn the_params_hold_a_header_and_every_slot() {
        let one = stack(vec![StackedMask::adding(circle(0.4))]);
        let bytes = MaskStack::params_bytes(&one.uniform(100.0, 100.0, PIXEL));
        assert_eq!(
            bytes.len(),
            16 + MaskStack::MAX * 64 + MaskStack::MAX_POINTS * 8
        );
        assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 1.0);
    }
    fn square_path() -> PathMask {
        PathMask::new(vec![
            PathPoint::corner([-0.25, -0.25]),
            PathPoint::corner([0.25, -0.25]),
            PathPoint::corner([0.25, 0.25]),
            PathPoint::corner([-0.25, 0.25]),
        ])
    }

    #[test]
    fn a_pen_path_keeps_its_inside_and_drops_the_outside() {
        let path = square_path();
        assert!(path.coverage(0.5, 0.5, 100.0, 100.0, PIXEL) > 0.999);
        assert!(path.coverage(0.1, 0.5, 100.0, 100.0, PIXEL) < 0.001);
        // On the edge, half kept, as a shape's edge is.
        assert!((path.coverage(0.75, 0.5, 100.0, 100.0, PIXEL) - 0.5).abs() < 1e-3);
        let inverted = PathMask {
            invert: true,
            ..square_path()
        };
        assert!(inverted.coverage(0.5, 0.5, 100.0, 100.0, PIXEL) < 0.001);
        assert!(inverted.coverage(0.1, 0.5, 100.0, 100.0, PIXEL) > 0.999);
        // The same on a wide picture: x is a share of the width.
        assert!(path.coverage(0.7, 0.5, 200.0, 100.0, PIXEL) > 0.999);
        assert!(path.coverage(0.8, 0.5, 200.0, 100.0, PIXEL) < 0.001);
    }

    #[test]
    fn a_bezier_side_bows_out_and_a_corner_stays_sharp() {
        // A square whose right side bows out through smooth handles.
        let mut path = square_path();
        path.points[1].handle_out = Some([0.2, 0.15]);
        path.points[2].handle_in = Some([0.2, -0.15]);
        // Past the straight edge (u = 0.75) the bow still keeps picture.
        assert!(path.coverage(0.8, 0.5, 100.0, 100.0, PIXEL) > 0.999);
        assert!(square_path().coverage(0.8, 0.5, 100.0, 100.0, PIXEL) < 0.001);
        // The corner itself is still a corner: just outside it, nothing.
        assert!(path.coverage(0.76, 0.24, 100.0, 100.0, PIXEL) < 0.001);
    }

    #[test]
    fn a_pen_paths_feather_softens_like_a_shapes() {
        let soft = PathMask {
            feather: 0.4,
            ..square_path()
        };
        // Feather 0.4 is a band 0.2 wide centred on the edge at u=0.75.
        assert!((soft.coverage(0.75, 0.5, 100.0, 100.0, PIXEL) - 0.5).abs() < 1e-3);
        assert!(soft.coverage(0.65, 0.5, 100.0, 100.0, PIXEL) > 0.9999);
        assert!(soft.coverage(0.85, 0.5, 100.0, 100.0, PIXEL) < 1e-4);
    }

    #[test]
    fn a_pen_path_joins_the_stack_with_the_shape_masks() {
        // A circle with a square pen path subtracted: a ring with corners.
        let ring = stack(vec![
            StackedMask::adding(circle(0.8)),
            StackedMask {
                mode: MaskMode::Subtract,
                ..StackedMask::adding_path(square_path())
            },
        ]);
        assert!(stacked(&ring, 0.5, 0.5) < 1e-3, "the path's hole");
        assert!(stacked(&ring, 0.5, 0.15) > 0.999, "circle above the square");
        assert!(stacked(&ring, 0.98, 0.98) < 1e-3, "outside both");
        // Intersect keeps only the overlap of path and shape.
        let lens = stack(vec![
            StackedMask::adding_path(square_path()),
            StackedMask {
                mode: MaskMode::Intersect,
                ..StackedMask::adding(circle(0.6))
            },
        ]);
        assert!(stacked(&lens, 0.5, 0.5) > 0.999);
        assert!(
            stacked(&lens, 0.72, 0.72) < 1e-3,
            "in the square, out of the circle"
        );
        // One plain pen path still takes the mask pass, never the vertex.
        let one = stack(vec![StackedMask::adding_path(square_path())]);
        assert_eq!(one.analytic(), None);
        assert!(stacked(&one, 0.5, 0.5) > 0.999);
        assert!(stacked(&one, 0.1, 0.1) < 0.001);
    }

    #[test]
    fn a_pen_paths_expand_and_opacity_weigh_like_a_shapes() {
        let grown = stack(vec![StackedMask {
            expand: 0.1,
            ..StackedMask::adding_path(square_path())
        }]);
        assert!(stacked(&grown, 0.82, 0.5) > 0.999, "edge moved out");
        assert!(stacked(&grown, 0.9, 0.5) < 0.001);
        let half = stack(vec![StackedMask {
            opacity: 0.5,
            ..StackedMask::adding_path(square_path())
        }]);
        assert!((stacked(&half, 0.5, 0.5) - 0.5).abs() < 1e-4);
    }

    #[test]
    fn an_unusable_path_cuts_nothing() {
        let two = PathMask::new(vec![
            PathPoint::corner([0.0, 0.0]),
            PathPoint::corner([0.2, 0.2]),
        ]);
        assert!(!two.is_valid());
        assert_eq!(two.coverage(0.1, 0.1, 100.0, 100.0, PIXEL), 1.0);
        let subtracting = stack(vec![StackedMask {
            mode: MaskMode::Subtract,
            ..StackedMask::adding_path(two)
        }]);
        assert!(!subtracting.cuts());
        assert_eq!(stacked(&subtracting, 0.5, 0.5), 1.0);
        let many = PathMask::new(
            (0..=PathMask::MAX_POINTS)
                .map(|i| PathPoint::corner([i as f64 / 100.0, 0.0]))
                .collect(),
        );
        assert!(!many.is_valid());
    }

    #[test]
    fn inserting_a_point_keeps_the_curve_and_toggling_makes_handles() {
        let mut path = PathMask::default();
        let before = path.segment_point(0, 0.5).unwrap();
        assert!(path.insert_point(0, 0.5));
        assert_eq!(path.points.len(), 5);
        let on_curve = path.points[1].anchor;
        assert!((on_curve[0] - before[0]).abs() < 1e-9);
        assert!((on_curve[1] - before[1]).abs() < 1e-9);
        assert!(path.remove_point(1));
        assert_eq!(path.points.len(), 4);
        let mut square = square_path();
        assert!(square.toggle_smooth(0));
        assert!(square.points[0].is_smooth());
        assert!(square.toggle_smooth(0));
        assert!(!square.points[0].is_smooth());
        // Three anchors is the floor.
        let mut triangle = PathMask::new(vec![
            PathPoint::corner([0.0, -0.3]),
            PathPoint::corner([0.3, 0.3]),
            PathPoint::corner([-0.3, 0.3]),
        ]);
        assert!(!triangle.remove_point(0));
    }

    #[test]
    fn a_keyframed_path_interpolates_or_holds() {
        let a = square_path();
        let mut b = square_path();
        for point in &mut b.points {
            point.anchor[0] += 0.2;
        }
        let mid = a.interpolate(&b, 0.5);
        assert!((mid.points[0].anchor[0] - (-0.15)).abs() < 1e-9);
        // A different anchor count holds the earlier path whole.
        let mut grown = b.clone();
        grown.points.push(PathPoint::corner([0.0, 0.4]));
        assert_eq!(a.interpolate(&grown, 0.5).points, a.points);
        assert_eq!(interpolate_points(&a.points, &grown.points, 0.5), a.points);
    }
}
