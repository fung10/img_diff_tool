use pyo3::prelude::*;
use std::collections::HashMap;

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum PackingMode { Online = 0, Offline = 1 }

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum PackingBin { BNF = 0, BFF = 1, BBF = 2, Global = 3 }

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum SortAlgoType { Area = 0, Peri = 1, Diff = 2, SSide = 3, LSide = 4, Ratio = 5, None = 6 }

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum AlgoType {
    MaxRectsBl, MaxRectsBssf, MaxRectsBaf, MaxRectsBlsf,
    SkylineBl, SkylineMwf, SkylineMwfl,
    SkylineBlWm, SkylineMwfWm, SkylineMwflWm,
    GuillotineBssfSas, GuillotineBssfLas, GuillotineBssfSlas, GuillotineBssfLlas, GuillotineBssfMaxas, GuillotineBssfMinas,
    GuillotineBlsfSas, GuillotineBlsfLas, GuillotineBlsfSlas, GuillotineBlsfLlas, GuillotineBlsfMaxas, GuillotineBlsfMinas,
    GuillotineBafSas, GuillotineBafLas, GuillotineBafSlas, GuillotineBafLlas, GuillotineBafMaxas, GuillotineBafMinas,
}

#[derive(Clone, Copy)]
pub enum SplitRule { Sas, Las, Slas, Llas, Maxas, Minas }

#[derive(Clone, Copy)]
pub enum SelectRule { Baf, Blsf, Bssf }

#[derive(Clone, Copy)]
pub enum MaxRectsRule { Baf, Bl, Blsf, Bssf }

#[derive(Clone, Copy)]
pub enum SkylineRule { Bl, Mwf, Mwfl }

#[pyclass(dict)]
#[derive(Clone, Debug)]
pub struct Rectangle {
    #[pyo3(get, set)] pub x: f64,
    #[pyo3(get, set)] pub y: f64,
    #[pyo3(get, set)] pub width: f64,
    #[pyo3(get, set)] pub height: f64,
    #[pyo3(get, set)] pub rid: Option<usize>,
}

#[pymethods]
impl Rectangle {
    #[new]
    #[pyo3(signature = (x, y, width, height, rid=None))]
    fn new(x: f64, y: f64, width: f64, height: f64, rid: Option<usize>) -> Self { Rectangle { x, y, width, height, rid } }
    #[getter] fn bottom(&self) -> f64 { self.y }
    #[getter] fn top(&self) -> f64 { self.y + self.height }
    #[getter] fn left(&self) -> f64 { self.x }
    #[getter] fn right(&self) -> f64 { self.x + self.width }
    fn area(&self) -> f64 { self.width * self.height }
    fn move_(&mut self, x: f64, y: f64) { self.x = x; self.y = y; }
    fn __repr__(&self) -> String { format!("R({}, {}, {}, {})", self.x, self.y, self.width, self.height) }
}

impl Rectangle {
    fn contains(&self, other: &Rectangle) -> bool {
        other.y >= self.y && other.x >= self.x && 
        other.top() <= self.top() && other.right() <= self.right()
    }
    fn intersects(&self, other: &Rectangle, edges: bool) -> bool {
        if edges {
            !(self.bottom() > other.top() || self.top() < other.bottom() || self.left() > other.right() || self.right() < other.left())
        } else {
            !(self.bottom() >= other.top() || self.top() <= other.bottom() || self.left() >= other.right() || self.right() <= other.left())
        }
    }
    fn join(&mut self, other: &Rectangle) -> bool {
        if self.contains(other) { return true; }
        if other.contains(self) {
            self.x = other.x; self.y = other.y;
            self.width = other.width; self.height = other.height;
            return true;
        }
        if !self.intersects(other, true) { return false; }
        if (self.left() - other.left()).abs() < 1e-9 && (self.width - other.width).abs() < 1e-9 {
            let y_min = self.bottom().min(other.bottom());
            let y_max = self.top().max(other.top());
            self.y = y_min; self.height = y_max - y_min;
            return true;
        }
        if (self.bottom() - other.bottom()).abs() < 1e-9 && (self.height - other.height).abs() < 1e-9 {
            let x_min = self.left().min(other.left());
            let x_max = self.right().max(other.right());
            self.x = x_min; self.width = x_max - x_min;
            return true;
        }
        false
    }
}

#[derive(Clone)]
pub struct MaxRectsInner {
    pub width: f64, pub height: f64, pub rot: bool, pub bid: Option<usize>,
    pub max_rects: Vec<Rectangle>, pub rectangles: Vec<Rectangle>, pub rule: MaxRectsRule,
}

impl MaxRectsInner {
    fn select_position(&self, w: f64, h: f64) -> Option<(Rectangle, Rectangle)> {
        let mut best: Option<(f64, f64, f64, f64, Rectangle)> = None;
        let mut check = |mw: f64, mh: f64| {
            for m in &self.max_rects {
                if mw <= m.width && mh <= m.height {
                    let (s1, s2) = match self.rule {
                        MaxRectsRule::Bl => (m.y + mh, m.x),
                        MaxRectsRule::Bssf => ((m.width - mw).min(m.height - mh), (m.width - mw).max(m.height - mh)),
                        MaxRectsRule::Baf => ((m.width * m.height) - (mw * mh), (m.width - mw).min(m.height - mh)),
                        MaxRectsRule::Blsf => ((m.width - mw).max(m.height - mh), (m.width - mw).min(m.height - mh)),
                    };
                    let update = best.as_ref().map_or(true, |b| {
                        if s1 < b.0 - 1e-9 { true }
                        else if (s1 - b.0).abs() <= 1e-9 { s2 < b.1 - 1e-9 }
                        else { false }
                    });
                    if update { best = Some((s1, s2, mw, mh, m.clone())); }
                }
            }
        };
        check(w, h);
        if self.rot && (w - h).abs() > 1e-9 { check(h, w); }
        best.map(|(_, _, mw, mh, m)| (Rectangle::new(m.x, m.y, mw, mh, None), m))
    }
    fn generate_splits(&self, m: &Rectangle, r: &Rectangle) -> Vec<Rectangle> {
        let mut res = Vec::new();
        if r.left() > m.left() { res.push(Rectangle::new(m.left(), m.bottom(), r.left() - m.left(), m.height, None)); }
        if r.right() < m.right() { res.push(Rectangle::new(r.right(), m.bottom(), m.right() - r.right(), m.height, None)); }
        if r.top() < m.top() { res.push(Rectangle::new(m.left(), r.top(), m.width, m.top() - r.top(), None)); }
        if r.bottom() > m.bottom() { res.push(Rectangle::new(m.left(), m.bottom(), m.width, r.bottom() - m.bottom(), None)); }
        res
    }
    fn add_rect(&mut self, w: f64, h: f64, rid: Option<usize>) -> Option<Rectangle> {
        if let Some((mut rect, _)) = self.select_position(w, h) {
            let mut new_max = Vec::new();
            for m in &self.max_rects {
                if m.intersects(&rect, false) { new_max.extend(self.generate_splits(m, &rect)); } 
                else { new_max.push(m.clone()); }
            }
            self.max_rects = new_max;
            let mut contained = vec![false; self.max_rects.len()];
            for i in 0..self.max_rects.len() {
                for j in (i+1)..self.max_rects.len() {
                    if !contained[i] && !contained[j] {
                        if self.max_rects[i].contains(&self.max_rects[j]) { contained[j] = true; } 
                        else if self.max_rects[j].contains(&self.max_rects[i]) { contained[i] = true; }
                    }
                }
            }
            let max_rects = std::mem::take(&mut self.max_rects);
            self.max_rects = max_rects.into_iter().enumerate().filter(|(i, _)| !contained[*i]).map(|(_, m)| m).collect();
            rect.rid = rid;
            self.rectangles.push(rect.clone());
            Some(rect)
        } else { None }
    }
}

#[derive(Clone)]
pub struct GuillotineInner {
    pub width: f64, pub height: f64, pub rot: bool, pub bid: Option<usize>, pub merge: bool,
    pub sections: Vec<Rectangle>, pub rectangles: Vec<Rectangle>, pub split_rule: SplitRule, pub select_rule: SelectRule,
}

impl GuillotineInner {
    fn add_section(&mut self, mut section: Rectangle) {
        if self.merge {
            loop {
                let mut merged = false;
                for i in 0..self.sections.len() {
                    if section.join(&self.sections[i]) { self.sections.remove(i); merged = true; break; }
                }
                if !merged { break; }
            }
        }
        self.sections.push(section);
    }
    fn split(&mut self, s: &Rectangle, w: f64, h: f64) {
        let horiz = match self.split_rule {
            SplitRule::Sas => s.width < s.height, SplitRule::Las => s.width >= s.height,
            SplitRule::Slas => (s.width - w) < (s.height - h), SplitRule::Llas => (s.width - w) >= (s.height - h),
            SplitRule::Maxas => w * (s.height - h) <= h * (s.width - w), SplitRule::Minas => w * (s.height - h) >= h * (s.width - w),
        };
        if horiz {
            if h < s.height { self.add_section(Rectangle::new(s.x, s.y + h, s.width, s.height - h, None)); }
            if w < s.width { self.add_section(Rectangle::new(s.x + w, s.y, s.width - w, h, None)); }
        } else {
            if h < s.height { self.add_section(Rectangle::new(s.x, s.y + h, w, s.height - h, None)); }
            if w < s.width { self.add_section(Rectangle::new(s.x + w, s.y, s.width - w, s.height, None)); }
        }
    }
    fn select_fittest(&self, w: f64, h: f64) -> Option<(f64, Rectangle, bool)> {
        let mut best: Option<(f64, Rectangle, bool)> = None;
        let mut check = |mw: f64, mh: f64, rot: bool| {
            for s in &self.sections {
                if mw <= s.width && mh <= s.height {
                    let fit = match self.select_rule { SelectRule::Baf => s.area() - mw * mh, SelectRule::Blsf => (s.width - mw).max(s.height - mh), SelectRule::Bssf => (s.width - mw).min(s.height - mh) };
                    if best.as_ref().map_or(true, |b| fit < b.0) { best = Some((fit, s.clone(), rot)); }
                }
            }
        };
        check(w, h, false);
        if self.rot && (w - h).abs() > 1e-9 { check(h, w, true); }
        best
    }
    fn add_rect(&mut self, w: f64, h: f64, rid: Option<usize>) -> Option<Rectangle> {
        if let Some((_, sec, rotated)) = self.select_fittest(w, h) {
            let (mw, mh) = if rotated { (h, w) } else { (w, h) };
            self.sections.retain(|s| !((s.x - sec.x).abs() < 1e-9 && (s.y - sec.y).abs() < 1e-9 && (s.width - sec.width).abs() < 1e-9 && (s.height - sec.height).abs() < 1e-9));
            self.split(&sec, mw, mh);
            let rect = Rectangle::new(sec.x, sec.y, mw, mh, rid);
            self.rectangles.push(rect.clone());
            Some(rect)
        } else { None }
    }
}

#[derive(Clone, Debug)]
pub struct HSegment { x: f64, y: f64, length: f64 }
impl HSegment { fn left(&self) -> f64 { self.x } fn right(&self) -> f64 { self.x + self.length } fn top(&self) -> f64 { self.y } }

#[derive(Clone)]
pub struct SkylineInner {
    pub width: f64, pub height: f64, pub rot: bool, pub bid: Option<usize>, pub wm: bool,
    pub skyline: Vec<HSegment>, pub rectangles: Vec<Rectangle>, pub waste: Option<Box<GuillotineInner>>, pub rule: SkylineRule,
}

impl SkylineInner {
    fn placement_points(&self, w: f64) -> Vec<f64> {
        let sr = self.skyline.last().unwrap().right(); let sl = self.skyline.first().unwrap().left();
        let mut pts = Vec::new();
        for s in &self.skyline {
            if s.left() + w <= sr { pts.push(s.left()); }
            if s.right() - w >= sl { pts.push(s.right() - w); }
        }
        pts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        pts.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        pts
    }
    fn generate_placements(&self, w: f64, h: f64) -> Vec<(Rectangle, usize, usize)> {
        let mut pts = Vec::new();
        let (mut li, mut ri, mut sh, mut si) = (0, 0, self.skyline[0].top(), 0);
        for p in self.placement_points(w) {
            if p + w > self.skyline[ri].right() {
                for i in (ri + 1)..self.skyline.len() {
                    if self.skyline[i].top() >= sh { si = i; sh = self.skyline[i].top(); }
                    ri = i;
                    if p + w <= self.skyline[i].right() { break; }
                }
            }
            if p >= self.skyline[li].right() { li += 1; }
            if si < li {
                si = li; sh = self.skyline[li].top();
                for i in li..=ri { if self.skyline[i].top() >= sh { si = i; sh = self.skyline[i].top(); } }
            }
            if sh + h <= self.height { pts.push((Rectangle::new(p, sh, w, h, None), li, ri)); }
        }
        pts
    }
    fn rect_fitness(&self, r: &Rectangle, li: usize, ri: usize) -> f64 {
        match self.rule {
            SkylineRule::Bl => r.top(),
            SkylineRule::Mwf | SkylineRule::Mwfl => {
                let mut w = 0.0;
                for i in li..=ri { let s = &self.skyline[i]; w += (r.right().min(s.right()) - r.left().max(s.left())) * (r.bottom() - s.top()); }
                if matches!(self.rule, SkylineRule::Mwfl) { w + r.bottom() } else { w }
            }
        }
    }
    fn select_pos(&self, w: f64, h: f64) -> Option<(Rectangle, f64)> {
        let mut pos = self.generate_placements(w, h);
        if self.rot && (w - h).abs() > 1e-9 { pos.extend(self.generate_placements(h, w)); }
        pos.into_iter().map(|(r, l, rt)| { let f = self.rect_fitness(&r, l, rt); (r, f) })
           .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    }
    fn add_skyline(&mut self, r: &Rectangle) {
        let mut q = Vec::new();
        let merge = |q: &mut Vec<HSegment>, seg: HSegment| {
            if let Some(l) = q.last_mut() { if (l.top() - seg.top()).abs() < 1e-9 { l.length += seg.length; return; } }
            q.push(seg);
        };
        for s in &self.skyline {
            if s.right() <= r.left() || s.left() >= r.right() { merge(&mut q, s.clone()); continue; }
            let mut cs = s.clone();
            if cs.left() < r.left() && cs.right() > r.left() {
                merge(&mut q, HSegment { x: cs.x, y: cs.y, length: r.left() - cs.left() });
                cs = HSegment { x: r.left(), y: cs.top(), length: cs.right() - r.left() };
            }
            if cs.left() < r.right() {
                if (cs.left() - r.left()).abs() < 1e-9 { merge(&mut q, HSegment { x: r.left(), y: r.top(), length: r.width }); }
                if cs.right() > r.right() {
                    merge(&mut q, HSegment { x: r.right(), y: cs.top(), length: cs.right() - r.right() });
                    cs = HSegment { x: cs.x, y: cs.y, length: r.right() - cs.left() };
                }
            }
            if cs.left() >= r.left() && cs.right() <= r.right() {
                if self.wm && cs.top() < r.bottom() {
                    if let Some(w) = &mut self.waste { w.add_section(Rectangle::new(cs.left(), cs.top(), cs.length, r.bottom() - cs.top(), None)); }
                }
            } else { merge(&mut q, cs); }
        }
        self.skyline = q;
    }
    fn add_rect(&mut self, w: f64, h: f64, rid: Option<usize>) -> Option<Rectangle> {
        let mut r = None;
        if self.wm { if let Some(waste) = &mut self.waste { r = waste.add_rect(w, h, rid); } }
        if r.is_none() {
            if let Some((mut rect, _)) = self.select_pos(w, h) {
                self.add_skyline(&rect); rect.rid = rid;
                self.rectangles.push(rect.clone());
                r = Some(rect);
            }
        }
        r
    }
}

#[derive(Clone)]
pub enum AlgoInner { MaxRects(MaxRectsInner), Guillotine(GuillotineInner), Skyline(SkylineInner) }

impl AlgoInner {
    fn new(typ: AlgoType, w: f64, h: f64, rot: bool, bid: Option<usize>, merge: bool) -> Self {
        match typ {
            AlgoType::MaxRectsBl => AlgoInner::MaxRects(MaxRectsInner { width: w, height: h, rot, bid, max_rects: vec![Rectangle::new(0., 0., w, h, None)], rectangles: vec![], rule: MaxRectsRule::Bl }),
            AlgoType::MaxRectsBssf => AlgoInner::MaxRects(MaxRectsInner { width: w, height: h, rot, bid, max_rects: vec![Rectangle::new(0., 0., w, h, None)], rectangles: vec![], rule: MaxRectsRule::Bssf }),
            AlgoType::MaxRectsBaf => AlgoInner::MaxRects(MaxRectsInner { width: w, height: h, rot, bid, max_rects: vec![Rectangle::new(0., 0., w, h, None)], rectangles: vec![], rule: MaxRectsRule::Baf }),
            AlgoType::MaxRectsBlsf => AlgoInner::MaxRects(MaxRectsInner { width: w, height: h, rot, bid, max_rects: vec![Rectangle::new(0., 0., w, h, None)], rectangles: vec![], rule: MaxRectsRule::Blsf }),
            AlgoType::SkylineBl => AlgoInner::Skyline(SkylineInner { width: w, height: h, rot, bid, wm: false, waste: None, rule: SkylineRule::Bl, skyline: vec![HSegment { x: 0., y: 0., length: w }], rectangles: vec![] }),
            AlgoType::SkylineMwf => AlgoInner::Skyline(SkylineInner { width: w, height: h, rot, bid, wm: false, waste: None, rule: SkylineRule::Mwf, skyline: vec![HSegment { x: 0., y: 0., length: w }], rectangles: vec![] }),
            AlgoType::SkylineMwfl => AlgoInner::Skyline(SkylineInner { width: w, height: h, rot, bid, wm: false, waste: None, rule: SkylineRule::Mwfl, skyline: vec![HSegment { x: 0., y: 0., length: w }], rectangles: vec![] }),
            AlgoType::SkylineBlWm => AlgoInner::Skyline(SkylineInner { width: w, height: h, rot, bid, wm: true, waste: Some(Box::new(GuillotineInner { width: 1., height: 1., rot, bid: None, merge: true, sections: vec![], rectangles: vec![], split_rule: SplitRule::Minas, select_rule: SelectRule::Baf })), rule: SkylineRule::Bl, skyline: vec![HSegment { x: 0., y: 0., length: w }], rectangles: vec![] }),
            AlgoType::SkylineMwfWm => AlgoInner::Skyline(SkylineInner { width: w, height: h, rot, bid, wm: true, waste: Some(Box::new(GuillotineInner { width: 1., height: 1., rot, bid: None, merge: true, sections: vec![], rectangles: vec![], split_rule: SplitRule::Minas, select_rule: SelectRule::Baf })), rule: SkylineRule::Mwf, skyline: vec![HSegment { x: 0., y: 0., length: w }], rectangles: vec![] }),
            AlgoType::SkylineMwflWm => AlgoInner::Skyline(SkylineInner { width: w, height: h, rot, bid, wm: true, waste: Some(Box::new(GuillotineInner { width: 1., height: 1., rot, bid: None, merge: true, sections: vec![], rectangles: vec![], split_rule: SplitRule::Minas, select_rule: SelectRule::Baf })), rule: SkylineRule::Mwfl, skyline: vec![HSegment { x: 0., y: 0., length: w }], rectangles: vec![] }),
            t => {
                let (sp, se) = match t {
                    AlgoType::GuillotineBssfSas => (SplitRule::Sas, SelectRule::Bssf), AlgoType::GuillotineBssfLas => (SplitRule::Las, SelectRule::Bssf), AlgoType::GuillotineBssfSlas => (SplitRule::Slas, SelectRule::Bssf), AlgoType::GuillotineBssfLlas => (SplitRule::Llas, SelectRule::Bssf), AlgoType::GuillotineBssfMaxas => (SplitRule::Maxas, SelectRule::Bssf), AlgoType::GuillotineBssfMinas => (SplitRule::Minas, SelectRule::Bssf),
                    AlgoType::GuillotineBlsfSas => (SplitRule::Sas, SelectRule::Blsf), AlgoType::GuillotineBlsfLas => (SplitRule::Las, SelectRule::Blsf), AlgoType::GuillotineBlsfSlas => (SplitRule::Slas, SelectRule::Blsf), AlgoType::GuillotineBlsfLlas => (SplitRule::Llas, SelectRule::Blsf), AlgoType::GuillotineBlsfMaxas => (SplitRule::Maxas, SelectRule::Blsf), AlgoType::GuillotineBlsfMinas => (SplitRule::Minas, SelectRule::Blsf),
                    AlgoType::GuillotineBafSas => (SplitRule::Sas, SelectRule::Baf), AlgoType::GuillotineBafLas => (SplitRule::Las, SelectRule::Baf), AlgoType::GuillotineBafSlas => (SplitRule::Slas, SelectRule::Baf), AlgoType::GuillotineBafLlas => (SplitRule::Llas, SelectRule::Baf), AlgoType::GuillotineBafMaxas => (SplitRule::Maxas, SelectRule::Baf), AlgoType::GuillotineBafMinas => (SplitRule::Minas, SelectRule::Baf),
                    _ => unreachable!()
                };
                AlgoInner::Guillotine(GuillotineInner { width: w, height: h, rot, bid, merge, sections: vec![Rectangle::new(0., 0., w, h, None)], rectangles: vec![], split_rule: sp, select_rule: se })
            }
        }
    }
    fn reset(&mut self) {
        match self {
            AlgoInner::MaxRects(m) => { m.max_rects = vec![Rectangle::new(0., 0., m.width, m.height, None)]; m.rectangles.clear(); },
            AlgoInner::Guillotine(g) => { g.sections = vec![Rectangle::new(0., 0., g.width, g.height, None)]; g.rectangles.clear(); },
            AlgoInner::Skyline(s) => {
                s.skyline = vec![HSegment { x: 0., y: 0., length: s.width }]; s.rectangles.clear();
                if let Some(w) = &mut s.waste { w.sections.clear(); w.rectangles.clear(); }
            }
        }
    }
    fn add_rect(&mut self, w: f64, h: f64, rid: Option<usize>) -> Option<Rectangle> { match self { AlgoInner::MaxRects(m) => m.add_rect(w, h, rid), AlgoInner::Guillotine(g) => g.add_rect(w, h, rid), AlgoInner::Skyline(s) => s.add_rect(w, h, rid) } }
    fn fitness(&self, w: f64, h: f64) -> Option<f64> {
        let rot = match self { AlgoInner::MaxRects(m) => m.rot, AlgoInner::Guillotine(g) => g.rot, AlgoInner::Skyline(s) => s.rot };
        let fits = |sw, sh| sw <= self.width() && sh <= self.height();
        if !fits(w, h) && (!rot || !fits(h, w)) { return None; }
        match self {
            AlgoInner::MaxRects(m) => m.select_position(w, h).map(|(_, max)| match m.rule { MaxRectsRule::Bssf => (max.width - w).min(max.height - h), MaxRectsRule::Baf => (max.width * max.height) - (w * h), MaxRectsRule::Blsf => (max.width - w).max(max.height - h), MaxRectsRule::Bl => max.y + h }),
            AlgoInner::Guillotine(g) => g.select_fittest(w, h).map(|s| s.0),
            AlgoInner::Skyline(s) => s.select_pos(w, h).map(|s| s.1),
        }
    }
    fn width(&self) -> f64 { match self { AlgoInner::MaxRects(m) => m.width, AlgoInner::Guillotine(g) => g.width, AlgoInner::Skyline(s) => s.width } }
    fn height(&self) -> f64 { match self { AlgoInner::MaxRects(m) => m.height, AlgoInner::Guillotine(g) => g.height, AlgoInner::Skyline(s) => s.height } }
    fn bid(&self) -> Option<usize> { match self { AlgoInner::MaxRects(m) => m.bid, AlgoInner::Guillotine(g) => g.bid, AlgoInner::Skyline(s) => s.bid } }
    fn rectangles(&self) -> Vec<Rectangle> { match self { AlgoInner::MaxRects(m) => m.rectangles.clone(), AlgoInner::Guillotine(g) => g.rectangles.clone(), AlgoInner::Skyline(s) => { let mut res = s.rectangles.clone(); if let Some(w) = &s.waste { res.extend(w.rectangles.clone()); } res } } }
    fn used_area(&self) -> f64 { self.rectangles().iter().map(|r| r.area()).sum() }
    fn validate_packing(&self) -> Result<(), String> {
        let (rects, w, h) = match self { AlgoInner::MaxRects(m) => (&m.rectangles, m.width, m.height), AlgoInner::Guillotine(g) => (&g.rectangles, g.width, g.height), AlgoInner::Skyline(s) => (&s.rectangles, s.width, s.height) };
        let surf = Rectangle::new(0., 0., w, h, None);
        for r in rects { if !surf.contains(r) { return Err("Rectangle placed outside surface".into()); } }
        for i in 0..rects.len() { for j in (i+1)..rects.len() { if rects[i].intersects(&rects[j], false) { return Err("Rectangle collision detected".into()); } } }
        Ok(())
    }
}

#[derive(Clone)]
struct BinFactory { width: f64, height: f64, count: f64, algo: AlgoType, rot: bool, bid: Option<usize>, merge: bool }
impl BinFactory {
    fn fits(&self, w: f64, h: f64) -> bool {
        let (mut sw, mut sh) = (w, h);
        if self.rot && sw > self.width || sh > self.height { sw = h; sh = w; }
        sw <= self.width && sh <= self.height
    }
    fn new_bin(&mut self) -> Option<AlgoInner> {
        if self.count > 0.0 || self.count == -1.0 || self.count == std::f64::INFINITY {
            if self.count > 0.0 && self.count != std::f64::INFINITY { self.count -= 1.0; }
            Some(AlgoInner::new(self.algo, self.width, self.height, self.rot, self.bid, self.merge))
        } else { None }
    }
}

#[derive(Clone)]
pub struct NativePacker {
    mode: PackingMode, bin_algo: PackingBin, pack_algo_type: AlgoType, sort_algo: SortAlgoType, rot: bool,
    open_bins: Vec<AlgoInner>, closed_bins: Vec<AlgoInner>, avail_bins: Vec<BinFactory>, empty_bins: Vec<BinFactory>, avail_rect: Vec<(f64, f64, Option<usize>)>,
}

impl NativePacker {
    fn new(mode: PackingMode, bin_algo: PackingBin, pack_algo_type: AlgoType, sort_algo: SortAlgoType, rot: bool) -> Self { Self { mode, bin_algo, pack_algo_type, sort_algo, rot, open_bins: vec![], closed_bins: vec![], avail_bins: vec![], empty_bins: vec![], avail_rect: vec![] } }
    fn add_bin(&mut self, w: f64, h: f64, c: f64, kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) {
        let mut bid = None; let mut merge = true;
        if let Some(kw) = kwargs {
            if let Ok(Some(b)) = kw.get_item("bid") { bid = b.extract().ok(); }
            if let Ok(Some(m)) = kw.get_item("merge") { merge = m.extract().unwrap_or(true); }
        }
        self.avail_bins.push(BinFactory { width: w, height: h, count: c, algo: self.pack_algo_type, rot: self.rot, bid, merge });
        if self.mode == PackingMode::Online { self.empty_bins = self.avail_bins.clone(); }
    }
    fn new_open_bin(&mut self, w: f64, h: f64) -> Option<AlgoInner> {
        for fac in &mut self.empty_bins { if fac.fits(w, h) { if let Some(b) = fac.new_bin() { return Some(b); } } }
        None
    }
    fn add_rect_online(&mut self, w: f64, h: f64, rid: Option<usize>) -> Option<Rectangle> {
        match self.bin_algo {
            PackingBin::BNF => {
                loop {
                    if self.open_bins.is_empty() { if let Some(b) = self.new_open_bin(w, h) { self.open_bins.push(b); } else { return None; } }
                    if let Some(r) = self.open_bins[0].add_rect(w, h, rid) { return Some(r); }
                    let c = self.open_bins.remove(0); self.closed_bins.push(c);
                }
            },
            PackingBin::BFF => {
                for b in &mut self.open_bins { if let Some(r) = b.add_rect(w, h, rid) { return Some(r); } }
                loop { if let Some(mut b) = self.new_open_bin(w, h) { if let Some(r) = b.add_rect(w, h, rid) { self.open_bins.push(b); return Some(r); } } else { return None; } }
            },
            PackingBin::BBF => {
                let (mut best_f, mut best_i) = (None, 0);
                for (i, b) in self.open_bins.iter().enumerate() {
                    if let Some(fit) = b.fitness(w, h) { if best_f.map_or(true, |bf| fit < bf) { best_f = Some(fit); best_i = i; } }
                }
                if best_f.is_some() { return self.open_bins[best_i].add_rect(w, h, rid); }
                loop { if let Some(mut b) = self.new_open_bin(w, h) { if let Some(r) = b.add_rect(w, h, rid) { self.open_bins.push(b); return Some(r); } } else { return None; } }
            },
            _ => None
        }
    }
    fn add_rect(&mut self, w: f64, h: f64, rid: Option<usize>) -> Option<Rectangle> { if self.mode == PackingMode::Online { self.add_rect_online(w, h, rid) } else { self.avail_rect.push((w, h, rid)); None } }
    fn pack(&mut self) {
        if self.mode == PackingMode::Online { return; }
        self.open_bins.clear(); self.closed_bins.clear(); self.empty_bins = self.avail_bins.clone();
        let mut rects = self.avail_rect.clone();
        match self.sort_algo {
            SortAlgoType::Area => rects.sort_by(|a, b| (b.0 * b.1).partial_cmp(&(a.0 * a.1)).unwrap_or(std::cmp::Ordering::Equal)),
            SortAlgoType::Peri => rects.sort_by(|a, b| (b.0 + b.1).partial_cmp(&(a.0 + a.1)).unwrap_or(std::cmp::Ordering::Equal)),
            SortAlgoType::Diff => rects.sort_by(|a, b| (b.0 - b.1).abs().partial_cmp(&(a.0 - a.1).abs()).unwrap_or(std::cmp::Ordering::Equal)),
            SortAlgoType::SSide => rects.sort_by(|a, b| (b.0.min(b.1), b.0.max(b.1)).partial_cmp(&(a.0.min(a.1), a.0.max(a.1))).unwrap_or(std::cmp::Ordering::Equal)),
            SortAlgoType::LSide => rects.sort_by(|a, b| (b.0.max(b.1), b.0.min(b.1)).partial_cmp(&(a.0.max(a.1), a.0.min(a.1))).unwrap_or(std::cmp::Ordering::Equal)),
            SortAlgoType::Ratio => rects.sort_by(|a, b| (b.0 / b.1).partial_cmp(&(a.0 / a.1)).unwrap_or(std::cmp::Ordering::Equal)),
            SortAlgoType::None => {},
        }
        if self.bin_algo == PackingBin::Global {
            let mut rem: HashMap<usize, (f64, f64, Option<usize>)> = rects.into_iter().enumerate().collect();
            while !rem.is_empty() {
                let mut new_b = None;
                for fac in &mut self.empty_bins {
                    if fac.count <= 0.0 && fac.count != -1.0 && fac.count != std::f64::INFINITY { continue; }
                    if rem.values().any(|r| fac.fits(r.0, r.1)) { if let Some(b) = fac.new_bin() { new_b = Some(b); break; } }
                }
                if let Some(b) = new_b { self.open_bins.push(b); } else { break; }
                loop {
                    let (mut best_f, mut best_k) = (None, None);
                    for (&k, r) in &rem {
                        if let Some(fit) = self.open_bins[0].fitness(r.0, r.1) {
                            if best_f.map_or(true, |bf| fit < bf) { best_f = Some(fit); best_k = Some(k); }
                        }
                    }
                    if let Some(k) = best_k {
                        let r = rem.remove(&k).unwrap(); let mut b = self.open_bins.remove(0);
                        b.add_rect(r.0, r.1, r.2); self.open_bins.push(b);
                    } else { let c = self.open_bins.remove(0); self.closed_bins.push(c); break; }
                }
            }
        } else {
            let backup = self.bin_algo;
            if self.bin_algo == PackingBin::Global { self.bin_algo = PackingBin::BNF; }
            for r in rects { self.add_rect_online(r.0, r.1, r.2); }
            self.bin_algo = backup;
        }
    }
    fn reset(&mut self) {
        self.open_bins.clear(); self.closed_bins.clear(); self.empty_bins.clear();
        if self.mode == PackingMode::Online { self.avail_bins.clear(); }
    }
}

macro_rules! define_pybin {
    ($name:ident) => {
        #[pyclass(dict)]
        pub struct $name { pub inner: AlgoInner }
        #[pymethods]
        impl $name {
            #[getter] fn width(&self) -> f64 { self.inner.width() }
            #[getter] fn height(&self) -> f64 { self.inner.height() }
            #[getter] fn bid(&self) -> Option<usize> { self.inner.bid() }
            fn rect_list(&self) -> Vec<(f64, f64, f64, f64, Option<usize>)> { self.inner.rectangles().into_iter().map(|r| (r.x, r.y, r.width, r.height, r.rid)).collect() }
            fn used_area(&self) -> f64 { self.inner.used_area() }
            fn is_empty(&self) -> bool { self.inner.rectangles().is_empty() }
            fn validate_packing(&self) -> PyResult<()> { self.inner.validate_packing().map_err(|e| pyo3::exceptions::PyException::new_err(e)) }
            fn reset(&mut self) { self.inner.reset(); }
            #[pyo3(signature = (width, height, rid=None))]
            fn add_rect(&mut self, width: f64, height: f64, rid: Option<usize>) -> Option<Rectangle> { self.inner.add_rect(width, height, rid) }
            fn fitness(&self, width: f64, height: f64) -> Option<f64> { self.inner.fitness(width, height) }
        }
    }
}
define_pybin!(PyBin);

macro_rules! define_packer_class {
    ($($name:ident),*) => {
        $(
            #[pyclass(dict)]
            pub struct $name { pub inner: NativePacker }
            #[pymethods]
            impl $name {
                #[pyo3(signature = (width, height, count=None, kwargs=None))]
                fn add_bin(&mut self, width: f64, height: f64, count: Option<f64>, kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) { self.inner.add_bin(width, height, count.unwrap_or(1.0), kwargs); }
                #[pyo3(signature = (width, height, rid=None))]
                fn add_rect(&mut self, width: f64, height: f64, rid: Option<usize>) -> Option<Rectangle> { self.inner.add_rect(width, height, rid) }
                fn pack(&mut self, py: Python) { py.allow_threads(|| self.inner.pack()); }
                fn reset(&mut self) { self.inner.reset(); }
                fn rect_list(&self) -> Vec<(usize, f64, f64, f64, f64, Option<usize>)> {
                    let mut res = Vec::new(); let mut c = 0;
                    for b in self.inner.closed_bins.iter().chain(self.inner.open_bins.iter()) {
                        for r in b.rectangles() { res.push((c, r.x, r.y, r.width, r.height, r.rid)); } c += 1;
                    }
                    res
                }
                fn bin_list(&self) -> Vec<(f64, f64)> { self.inner.closed_bins.iter().chain(self.inner.open_bins.iter()).map(|b| (b.width(), b.height())).collect() }
                fn validate_packing(&self) -> PyResult<()> { for b in self.inner.closed_bins.iter().chain(self.inner.open_bins.iter()) { b.validate_packing().map_err(|e| pyo3::exceptions::PyException::new_err(e))?; } Ok(()) }
            }
        )*
    }
}
define_packer_class!(PackerBNF, PackerBFF, PackerBBF, PackerGlobal, PackerOnlineBNF, PackerOnlineBFF, PackerOnlineBBF);

fn extract_algo(obj: Option<PyObject>, py: Python) -> AlgoType {
    if let Some(obj) = obj {
        let mut name_str = String::new();
        if let Ok(name) = obj.getattr(py, "__name__") {
            if let Ok(s) = name.extract::<String>(py) { name_str = s; }
        } else if let Ok(s) = obj.extract::<String>(py) {
            name_str = s;
        }
        return match name_str.as_str() {
            "MaxRectsBl" => AlgoType::MaxRectsBl, "MaxRectsBaf" => AlgoType::MaxRectsBaf, "MaxRectsBlsf" => AlgoType::MaxRectsBlsf,
            "SkylineBl" => AlgoType::SkylineBl, "SkylineMwf" => AlgoType::SkylineMwf, "SkylineMwfl" => AlgoType::SkylineMwfl,
            "SkylineBlWm" => AlgoType::SkylineBlWm, "SkylineMwfWm" => AlgoType::SkylineMwfWm, "SkylineMwflWm" => AlgoType::SkylineMwflWm,
            "GuillotineBssfSas" => AlgoType::GuillotineBssfSas, "GuillotineBssfLas" => AlgoType::GuillotineBssfLas, "GuillotineBssfSlas" => AlgoType::GuillotineBssfSlas, "GuillotineBssfLlas" => AlgoType::GuillotineBssfLlas, "GuillotineBssfMaxas" => AlgoType::GuillotineBssfMaxas, "GuillotineBssfMinas" => AlgoType::GuillotineBssfMinas,
            "GuillotineBlsfSas" => AlgoType::GuillotineBlsfSas, "GuillotineBlsfLas" => AlgoType::GuillotineBlsfLas, "GuillotineBlsfSlas" => AlgoType::GuillotineBlsfSlas, "GuillotineBlsfLlas" => AlgoType::GuillotineBlsfLlas, "GuillotineBlsfMaxas" => AlgoType::GuillotineBlsfMaxas, "GuillotineBlsfMinas" => AlgoType::GuillotineBlsfMinas,
            "GuillotineBafSas" => AlgoType::GuillotineBafSas, "GuillotineBafLas" => AlgoType::GuillotineBafLas, "GuillotineBafSlas" => AlgoType::GuillotineBafSlas, "GuillotineBafLlas" => AlgoType::GuillotineBafLlas, "GuillotineBafMaxas" => AlgoType::GuillotineBafMaxas, "GuillotineBafMinas" => AlgoType::GuillotineBafMinas,
            _ => AlgoType::MaxRectsBssf
        };
    }
    AlgoType::MaxRectsBssf
}

fn extract_sort(obj: Option<PyObject>, py: Python) -> SortAlgoType {
    if let Some(obj) = obj {
        if let Ok(v) = obj.extract::<usize>(py) {
            return match v { 0=>SortAlgoType::Area, 1=>SortAlgoType::Peri, 2=>SortAlgoType::Diff, 3=>SortAlgoType::SSide, 4=>SortAlgoType::LSide, 5=>SortAlgoType::Ratio, _=>SortAlgoType::None };
        }
    }
    SortAlgoType::Area
}

#[pyfunction(name = "newPacker")]
#[pyo3(signature = (mode=1, bin_algo=2, pack_algo=None, sort_algo=None, rotation=true))]
pub fn new_packer(py: Python, mode: usize, bin_algo: usize, pack_algo: Option<PyObject>, sort_algo: Option<PyObject>, rotation: bool) -> PyResult<PyObject> {
    let p_mode = if mode == 0 { PackingMode::Online } else { PackingMode::Offline };
    let p_bin = match bin_algo { 0 => PackingBin::BNF, 1 => PackingBin::BFF, 3 => PackingBin::Global, _ => PackingBin::BBF };
    let a = extract_algo(pack_algo, py); let s = extract_sort(sort_algo, py);
    let p = NativePacker::new(p_mode, p_bin, a, s, rotation);
    match (p_mode, p_bin) {
        (PackingMode::Online, PackingBin::BNF) => Ok(Py::new(py, PackerOnlineBNF { inner: p })?.into_any()),
        (PackingMode::Online, PackingBin::BFF) => Ok(Py::new(py, PackerOnlineBFF { inner: p })?.into_any()),
        (PackingMode::Online, PackingBin::BBF) => Ok(Py::new(py, PackerOnlineBBF { inner: p })?.into_any()),
        (PackingMode::Offline, PackingBin::BNF) => Ok(Py::new(py, PackerBNF { inner: p })?.into_any()),
        (PackingMode::Offline, PackingBin::BFF) => Ok(Py::new(py, PackerBFF { inner: p })?.into_any()),
        (PackingMode::Offline, PackingBin::BBF) => Ok(Py::new(py, PackerBBF { inner: p })?.into_any()),
        (PackingMode::Offline, PackingBin::Global) => Ok(Py::new(py, PackerGlobal { inner: p })?.into_any()),
        _ => Err(pyo3::exceptions::PyAttributeError::new_err("Unsupported combination"))
    }
}

macro_rules! define_algos {
    ($($name:ident => $typ:expr),*) => {
        $(
            #[pyclass(dict)] pub struct $name { inner: AlgoInner }
            #[pymethods]
            impl $name {
                #[new] #[pyo3(signature = (width, height, rot=true, bid=None, kwargs=None))]
                fn new(width: f64, height: f64, rot: bool, bid: Option<usize>, kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) -> Self {
                    let mut merge = true;
                    if let Some(kw) = kwargs { if let Ok(Some(m)) = kw.get_item("merge") { merge = m.extract().unwrap_or(true); } }
                    Self { inner: AlgoInner::new($typ, width, height, rot, bid, merge) }
                }
                #[pyo3(signature = (width, height, rid=None))]
                fn add_rect(&mut self, width: f64, height: f64, rid: Option<usize>) -> Option<Rectangle> { self.inner.add_rect(width, height, rid) }
                fn fitness(&self, width: f64, height: f64) -> Option<f64> { self.inner.fitness(width, height) }
                #[getter] fn width(&self) -> f64 { self.inner.width() }
                #[getter] fn height(&self) -> f64 { self.inner.height() }
                #[getter] fn bid(&self) -> Option<usize> { self.inner.bid() }
                fn rect_list(&self) -> Vec<(f64, f64, f64, f64, Option<usize>)> { self.inner.rectangles().into_iter().map(|r| (r.x, r.y, r.width, r.height, r.rid)).collect() }
                fn used_area(&self) -> f64 { self.inner.used_area() }
                fn is_empty(&self) -> bool { self.inner.rectangles().is_empty() }
                fn validate_packing(&self) -> PyResult<()> { self.inner.validate_packing().map_err(|e| pyo3::exceptions::PyException::new_err(e)) }
                fn reset(&mut self) { self.inner.reset(); }
            }
        )*
        pub fn add_algo_classes(m: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> { $( m.add_class::<$name>()?; )* Ok(()) }
    }
}
define_algos!(
    MaxRectsBl => AlgoType::MaxRectsBl, MaxRectsBssf => AlgoType::MaxRectsBssf, MaxRectsBaf => AlgoType::MaxRectsBaf, MaxRectsBlsf => AlgoType::MaxRectsBlsf,
    SkylineBl => AlgoType::SkylineBl, SkylineMwf => AlgoType::SkylineMwf, SkylineMwfl => AlgoType::SkylineMwfl,
    SkylineBlWm => AlgoType::SkylineBlWm, SkylineMwfWm => AlgoType::SkylineMwfWm, SkylineMwflWm => AlgoType::SkylineMwflWm,
    GuillotineBssfSas => AlgoType::GuillotineBssfSas, GuillotineBssfLas => AlgoType::GuillotineBssfLas, GuillotineBssfSlas => AlgoType::GuillotineBssfSlas, GuillotineBssfLlas => AlgoType::GuillotineBssfLlas, GuillotineBssfMaxas => AlgoType::GuillotineBssfMaxas, GuillotineBssfMinas => AlgoType::GuillotineBssfMinas,
    GuillotineBlsfSas => AlgoType::GuillotineBlsfSas, GuillotineBlsfLas => AlgoType::GuillotineBlsfLas, GuillotineBlsfSlas => AlgoType::GuillotineBlsfSlas, GuillotineBlsfLlas => AlgoType::GuillotineBlsfLlas, GuillotineBlsfMaxas => AlgoType::GuillotineBlsfMaxas, GuillotineBlsfMinas => AlgoType::GuillotineBlsfMinas,
    GuillotineBafSas => AlgoType::GuillotineBafSas, GuillotineBafLas => AlgoType::GuillotineBafLas, GuillotineBafSlas => AlgoType::GuillotineBafSlas, GuillotineBafLlas => AlgoType::GuillotineBafLlas, GuillotineBafMaxas => AlgoType::GuillotineBafMaxas, GuillotineBafMinas => AlgoType::GuillotineBafMinas
);

pub fn init_rectpack_module(py: Python, m: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    m.add_class::<Rectangle>()?; m.add_class::<PyBin>()?;
    m.add("SORT_AREA", 0)?; m.add("SORT_PERI", 1)?; m.add("SORT_DIFF", 2)?;
    m.add("SORT_SSIDE", 3)?; m.add("SORT_LSIDE", 4)?; m.add("SORT_RATIO", 5)?; m.add("SORT_NONE", 6)?;
    
    add_algo_classes(m)?;
    m.add_class::<PackerBNF>()?; m.add_class::<PackerBFF>()?; m.add_class::<PackerBBF>()?; m.add_class::<PackerGlobal>()?;
    m.add_class::<PackerOnlineBNF>()?; m.add_class::<PackerOnlineBFF>()?; m.add_class::<PackerOnlineBBF>()?;
    m.add_function(wrap_pyfunction!(new_packer, m)?)?;
    
    // 使用 r#"..."# 原始字串，完美保留 Python 需要的縮排與換行！
    let code = std::ffi::CString::new(r#"
import decimal

class Enum(tuple):
    __getattr__ = tuple.index

PackingMode = Enum(['Online', 'Offline'])
PackingBin = Enum(['BNF', 'BFF', 'BBF', 'Global'])

def float2dec(ft, decimal_digits):
    with decimal.localcontext() as ctx:
        ctx.rounding = decimal.ROUND_UP
        places = decimal.Decimal(10)**(-decimal_digits)
        return decimal.Decimal.from_float(float(ft)).quantize(places)
"#).unwrap();
    
    #[allow(deprecated)]
    py.run(&code, None, Some(&m.getattr("__dict__")?.downcast_into::<pyo3::types::PyDict>()?))?;
    
    Ok(())
}
