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
