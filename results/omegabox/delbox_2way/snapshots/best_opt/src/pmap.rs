//! Persistent (copy-on-write) radix trie keyed by u64 inode numbers.
//! Cloning is O(1); mutation copies only the O(log32 n) path to the key.

use std::sync::Arc;

const BITS: u32 = 5;
const B: usize = 1 << BITS;
const MASK: u64 = (B as u64) - 1;

#[derive(Clone)]
enum Node<V: Clone> {
    Inner(Box<[Option<Arc<Node<V>>>; B]>),
    Leaf(Box<[Option<V>; B]>),
}

impl<V: Clone> Node<V> {
    fn empty(lvl: u32) -> Self {
        if lvl == 0 {
            Node::Leaf(Box::new(std::array::from_fn(|_| None)))
        } else {
            Node::Inner(Box::new(std::array::from_fn(|_| None)))
        }
    }
}

#[derive(Clone)]
pub struct PMap<V: Clone> {
    root: Option<Arc<Node<V>>>,
    levels: u32,
}

impl<V: Clone> Default for PMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn leaf_at<V: Clone>(n: Option<&Arc<Node<V>>>, i: usize) -> Option<&V> {
    match n.map(|x| &**x) {
        Some(Node::Leaf(v)) => v[i].as_ref(),
        _ => None,
    }
}

#[inline]
fn inner_at<V: Clone>(n: Option<&Arc<Node<V>>>, i: usize) -> Option<&Arc<Node<V>>> {
    match n.map(|x| &**x) {
        Some(Node::Inner(c)) => c[i].as_ref(),
        _ => None,
    }
}

#[inline]
fn idx(k: u64, lvl: u32) -> usize {
    ((k >> (BITS * lvl)) & MASK) as usize
}

impl<V: Clone> PMap<V> {
    pub fn new() -> Self {
        PMap { root: None, levels: 1 }
    }

    fn fits(&self, k: u64) -> bool {
        let bits = BITS * self.levels;
        bits >= 64 || k < (1u64 << bits)
    }

    pub fn ptr_eq(&self, o: &Self) -> bool {
        match (&self.root, &o.root) {
            (Some(a), Some(b)) => self.levels == o.levels && Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }

    pub fn get(&self, k: u64) -> Option<&V> {
        if !self.fits(k) {
            return None;
        }
        let mut n = self.root.as_deref()?;
        let mut lvl = self.levels;
        loop {
            lvl -= 1;
            match n {
                Node::Inner(c) => n = c[idx(k, lvl)].as_deref()?,
                Node::Leaf(v) => return v[idx(k, lvl)].as_ref(),
            }
        }
    }

    pub fn insert(&mut self, k: u64, v: V) {
        while !self.fits(k) {
            let old = self.root.take();
            let mut arr: [Option<Arc<Node<V>>>; B] = std::array::from_fn(|_| None);
            arr[0] = old;
            self.root = Some(Arc::new(Node::Inner(Box::new(arr))));
            self.levels += 1;
        }
        let top = self.levels - 1;
        let root = self.root.get_or_insert_with(|| Arc::new(Node::empty(top)));
        Self::ins(root, top, k, v);
    }

    fn ins(n: &mut Arc<Node<V>>, lvl: u32, k: u64, v: V) {
        match Arc::make_mut(n) {
            Node::Inner(c) => {
                let ch = c[idx(k, lvl)].get_or_insert_with(|| Arc::new(Node::empty(lvl - 1)));
                Self::ins(ch, lvl - 1, k, v)
            }
            Node::Leaf(vals) => vals[idx(k, lvl)] = Some(v),
        }
    }

    pub fn get_mut(&mut self, k: u64) -> Option<&mut V> {
        self.get(k)?;
        let top = self.levels - 1;
        Self::gm(self.root.as_mut()?, top, k)
    }

    fn gm(n: &mut Arc<Node<V>>, lvl: u32, k: u64) -> Option<&mut V> {
        match Arc::make_mut(n) {
            Node::Inner(c) => Self::gm(c[idx(k, lvl)].as_mut()?, lvl - 1, k),
            Node::Leaf(v) => v[idx(k, lvl)].as_mut(),
        }
    }

    /// Root re-expressed at `lv` levels (wrapping in index-0 inner nodes).
    fn lifted(&self, lv: u32) -> Option<Arc<Node<V>>> {
        let mut r = self.root.clone();
        for _ in self.levels..lv {
            r = r.map(|n| {
                let mut arr: [Option<Arc<Node<V>>>; B] = std::array::from_fn(|_| None);
                arr[0] = Some(n);
                Arc::new(Node::Inner(Box::new(arr)))
            });
        }
        r
    }

    /// Visit every key whose value differs between `self` and `o` (per `same`),
    /// skipping structurally shared subtrees: O(delta) for CoW-related maps.
    pub fn diff_keys(&self, o: &Self, same: impl Fn(&V, &V) -> bool, f: &mut impl FnMut(u64, Option<&V>, Option<&V>)) {
        let lv = self.levels.max(o.levels);
        let (a, b) = (self.lifted(lv), o.lifted(lv));
        Self::dk(a.as_ref(), b.as_ref(), lv - 1, 0, &same, f);
    }

    fn dk(
        a: Option<&Arc<Node<V>>>,
        b: Option<&Arc<Node<V>>>,
        lvl: u32,
        base: u64,
        same: &impl Fn(&V, &V) -> bool,
        f: &mut impl FnMut(u64, Option<&V>, Option<&V>),
    ) {
        if let (Some(x), Some(y)) = (a, b) {
            if Arc::ptr_eq(x, y) {
                return;
            }
        }
        if a.is_none() && b.is_none() {
            return;
        }
        for i in 0..B {
            let key = base | ((i as u64) << (BITS * lvl));
            if lvl == 0 {
                let (va, vb) = (leaf_at(a, i), leaf_at(b, i));
                match (va, vb) {
                    (None, None) => {}
                    (Some(x), Some(y)) if same(x, y) => {}
                    _ => f(key, va, vb),
                }
            } else {
                Self::dk(inner_at(a, i), inner_at(b, i), lvl - 1, key, same, f);
            }
        }
    }

    pub fn remove(&mut self, k: u64) -> Option<V> {
        self.get(k)?;
        let top = self.levels - 1;
        Self::rm(self.root.as_mut()?, top, k)
    }

    fn rm(n: &mut Arc<Node<V>>, lvl: u32, k: u64) -> Option<V> {
        match Arc::make_mut(n) {
            Node::Inner(c) => Self::rm(c[idx(k, lvl)].as_mut()?, lvl - 1, k),
            Node::Leaf(v) => v[idx(k, lvl)].take(),
        }
    }
}
