//! Which blocks of the KV pools are in use, by how many sequences, and which hold a named prefix.
//!
//! Host-side bookkeeping only: the arrays are in [`KvStore`](super::KvStore). A block is either
//! held (counted, by one sequence or by several that share a prefix), cached (named, held by none,
//! kept for the next request that starts the same way, in order of last use), or free.
use std::collections::{BTreeMap, HashMap};

use super::name::BlockName;

#[derive(Debug)]
pub(crate) struct Blocks {
    refs: Vec<u32>,
    names: Vec<Option<BlockName>>,
    by_name: HashMap<BlockName, u32>,
    /// Unnamed blocks nobody holds
    free: Vec<u32>,
    /// Named blocks nobody holds, by the tick of their last release: the least recently used first
    cached: BTreeMap<u64, u32>,
    /// The tick under which a cached block is in `cached`
    tick_of: Vec<u64>,
    tick: u64,
    /// How many times a block lost its name (taken by an allocation, or evicted)
    forgotten: u64,
}

impl Blocks {
    pub fn new(capacity: u32) -> Blocks {
        let mut blocks = Blocks {
            refs: Vec::new(),
            names: Vec::new(),
            by_name: HashMap::new(),
            free: Vec::new(),
            cached: BTreeMap::new(),
            tick_of: Vec::new(),
            tick: 0,
            forgotten: 0,
        };
        blocks.grow(capacity);
        blocks
    }

    /// The number of blocks, held, cached and free.
    pub fn capacity(&self) -> u32 {
        self.refs.len() as u32
    }

    /// Adds free blocks up to `capacity`.
    pub fn grow(&mut self, capacity: u32) {
        let before = self.capacity();
        if capacity <= before {
            return;
        }
        self.refs.resize(capacity as usize, 0);
        self.names.resize(capacity as usize, None);
        self.tick_of.resize(capacity as usize, 0);
        // the lowest numbers are taken first
        self.free.extend((before..capacity).rev());
    }

    /// Makes the blocks `capacity` long, moving the held and cached blocks numbered `capacity` or
    /// more to free numbers below it. Returns the moves, `(from, to)`; `None`, and nothing changes,
    /// when more than `capacity` blocks are held or cached.
    pub fn shrink(&mut self, capacity: u32) -> Option<Vec<(u32, u32)>> {
        if capacity >= self.capacity() {
            return Some(Vec::new());
        }
        let used: Vec<bool> = (0..self.refs.len()).map(|b| self.refs[b] > 0 || self.names[b].is_some()).collect();
        if used.iter().filter(|&&u| u).count() > capacity as usize {
            return None;
        }
        let mut low: Vec<u32> = (0..capacity).filter(|&b| !used[b as usize]).rev().collect();
        let mut moves = Vec::new();
        for from in capacity..self.capacity() {
            if !used[from as usize] {
                continue;
            }
            let to = low.pop()?;
            let (f, t) = (from as usize, to as usize);
            self.refs[t] = self.refs[f];
            self.names[t] = self.names[f].take();
            self.tick_of[t] = self.tick_of[f];
            if let Some(name) = self.names[t] {
                self.by_name.insert(name, to);
                if self.refs[t] == 0 {
                    self.cached.insert(self.tick_of[t], to);
                }
            }
            moves.push((from, to));
        }
        self.refs.truncate(capacity as usize);
        self.names.truncate(capacity as usize);
        self.tick_of.truncate(capacity as usize);
        self.free =
            (0..capacity).filter(|&b| self.refs[b as usize] == 0 && self.names[b as usize].is_none()).rev().collect();
        Some(moves)
    }

    /// Blocks held by a sequence or cached.
    pub fn used(&self) -> usize {
        self.refs.len() - self.free.len()
    }

    /// Blocks that an allocation can take: free ones and cached ones.
    pub fn available(&self) -> usize {
        self.free.len() + self.cached.len()
    }

    /// Blocks held by at least one sequence.
    pub fn held(&self) -> usize {
        self.refs.len() - self.available()
    }

    /// Named blocks nobody holds.
    pub fn cached(&self) -> usize {
        self.cached.len()
    }

    /// A block for one sequence: a free one if there is one, else the least recently used cached
    /// one, which loses its name. `None` when every block is held.
    pub fn allocate(&mut self) -> Option<u32> {
        let block = match self.free.pop() {
            Some(block) => block,
            None => {
                let (_, block) = self.cached.pop_first()?;
                self.unname(block);
                block
            }
        };
        self.refs[block as usize] = 1;
        Some(block)
    }

    /// One more sequence holds `block`.
    pub fn retain(&mut self, block: u32) {
        let refs = &mut self.refs[block as usize];
        if *refs == 0 {
            // a cached block taken back into use
            self.cached.remove(&self.tick_of[block as usize]);
        }
        *refs += 1;
    }

    /// One sequence less holds `block`. Held by none, it is cached if it has a name, free if not.
    pub fn release(&mut self, block: u32) {
        let refs = &mut self.refs[block as usize];
        debug_assert!(*refs > 0, "block {block} released more often than held");
        *refs = refs.saturating_sub(1);
        if *refs > 0 {
            return;
        }
        match self.names[block as usize] {
            Some(_) => {
                self.tick += 1;
                self.tick_of[block as usize] = self.tick;
                self.cached.insert(self.tick, block);
            }
            None => self.free.push(block),
        }
    }

    /// Names a full block. False, and nothing changes, if another block has the name already: the
    /// two hold the same, and the block stays unnamed, to be freed with its sequence.
    pub fn set_name(&mut self, block: u32, name: BlockName) -> bool {
        if self.by_name.contains_key(&name) || self.names[block as usize].is_some() {
            return false;
        }
        self.names[block as usize] = Some(name);
        self.by_name.insert(name, block);
        true
    }

    pub fn name(&self, block: u32) -> Option<BlockName> {
        self.names[block as usize]
    }

    /// The block of that name, now held once more. `None` if no block has the name.
    pub fn lookup(&mut self, name: &BlockName) -> Option<u32> {
        let block = *self.by_name.get(name)?;
        self.retain(block);
        Some(block)
    }

    /// Whether a block has that name, without taking it.
    pub fn contains(&self, name: &BlockName) -> bool {
        self.by_name.contains_key(name)
    }

    /// Frees up to `count` cached blocks, the least recently used first, and returns them with
    /// the names they had.
    pub fn evict(&mut self, count: usize) -> Vec<(u32, BlockName)> {
        let mut evicted = Vec::new();
        while evicted.len() < count {
            let Some((_, block)) = self.cached.pop_first() else { break };
            if let Some(name) = self.unname(block) {
                evicted.push((block, name));
            }
            self.free.push(block);
        }
        evicted
    }

    /// Takes back a block [`Blocks::evict`] freed, under its name, held once as by a sequence
    /// until [`Blocks::put_back`]: no eviction or allocation takes it meanwhile, and a sequence
    /// that looks the name up shares it. False, and nothing changes, when it was taken since or
    /// its name given to another block.
    pub fn hold_back(&mut self, block: u32, name: BlockName) -> bool {
        let at = block as usize;
        if self.refs.get(at) != Some(&0) || self.names[at].is_some() || self.by_name.contains_key(&name) {
            return false;
        }
        let Some(free) = self.free.iter().rposition(|&b| b == block) else { return false };
        self.free.remove(free);
        self.names[at] = Some(name);
        self.by_name.insert(name, block);
        self.refs[at] = 1;
        true
    }

    /// Lets go of the block of that name [`Blocks::hold_back`] held: cached in the place it had
    /// among the cached blocks when it was evicted, unless a sequence holds it too.
    pub fn put_back(&mut self, name: &BlockName) {
        let Some(&block) = self.by_name.get(name) else { return };
        let at = block as usize;
        debug_assert!(self.refs[at] > 0, "block {block} put back but not held");
        self.refs[at] = self.refs[at].saturating_sub(1);
        if self.refs[at] == 0 {
            self.cached.insert(self.tick_of[at], block);
        }
    }

    /// The cached blocks that would be evicted first, without evicting them.
    pub fn oldest_cached(&self, count: usize) -> Vec<(u32, BlockName)> {
        self.cached.values().take(count).filter_map(|&block| Some((block, self.names[block as usize]?))).collect()
    }

    /// How many times a block has lost its name so far: what changes when something keyed by
    /// the names of blocks may have to be forgotten too.
    pub fn forgotten(&self) -> u64 {
        self.forgotten
    }

    fn unname(&mut self, block: u32) -> Option<BlockName> {
        let name = self.names[block as usize].take()?;
        self.by_name.remove(&name);
        self.forgotten += 1;
        Some(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(n: u8) -> BlockName {
        BlockName([n; 16])
    }

    #[test]
    fn allocates_frees_and_caches_named_blocks() {
        let mut blocks = Blocks::new(3);
        let (a, b, c) = (blocks.allocate().unwrap(), blocks.allocate().unwrap(), blocks.allocate().unwrap());
        assert_eq!((a, b, c), (0, 1, 2));
        assert_eq!(blocks.allocate(), None);
        assert!(blocks.set_name(a, name(1)));
        assert!(!blocks.set_name(b, name(1)), "a second block of the same name");
        blocks.release(b);
        assert_eq!(blocks.available(), 1);
        // a named block held by none stays, cached, and a lookup takes it back
        blocks.release(a);
        assert_eq!(blocks.cached(), 1);
        assert_eq!(blocks.lookup(&name(1)), Some(a));
        assert_eq!(blocks.cached(), 0);
        blocks.retain(a);
        blocks.release(a);
        blocks.release(a);
        // free blocks go before cached ones
        assert_eq!(blocks.allocate(), Some(b));
        assert_eq!(blocks.allocate(), Some(a));
        assert!(!blocks.contains(&name(1)), "the cached block lost its name when taken");
        blocks.release(c);
        blocks.grow(5);
        assert_eq!(blocks.capacity(), 5);
        assert_eq!(blocks.available(), 3);
    }

    #[test]
    fn cached_blocks_go_least_recently_used_first() {
        let mut blocks = Blocks::new(3);
        for n in 0..3 {
            let block = blocks.allocate().unwrap();
            blocks.set_name(block, name(n as u8));
        }
        for block in [2, 0, 1] {
            blocks.release(block);
        }
        // 0 used again, so 2 then 1 are the oldest
        let zero = blocks.lookup(&name(0)).unwrap();
        blocks.release(zero);
        assert_eq!(blocks.oldest_cached(3), vec![(2, name(2)), (1, name(1)), (0, name(0))]);
        assert_eq!(blocks.evict(1), vec![(2, name(2))]);
        assert_eq!(blocks.allocate(), Some(2));
        assert_eq!(blocks.allocate(), Some(1));
        assert!(blocks.contains(&name(0)));
        assert!(!blocks.contains(&name(1)));
    }

    #[test]
    fn an_evicted_block_held_back_is_cached_again_in_its_place() {
        let mut blocks = Blocks::new(4);
        for n in 0..3 {
            let block = blocks.allocate().unwrap();
            blocks.set_name(block, name(n as u8));
        }
        for block in [0, 1, 2] {
            blocks.release(block);
        }
        let evicted = blocks.evict(2);
        assert_eq!(evicted, vec![(0, name(0)), (1, name(1))]);
        // held: neither evicted nor allocated, but shared by a sequence that looks it up
        assert!(blocks.hold_back(0, name(0)));
        assert_eq!(blocks.oldest_cached(3), vec![(2, name(2))]);
        assert_eq!((blocks.cached(), blocks.available(), blocks.held()), (1, 3, 1));
        assert_eq!(blocks.lookup(&name(0)), Some(0));
        blocks.put_back(&name(0));
        assert_eq!(blocks.cached(), 1);
        // the sequence that shared it lets go of it last: used the most recently
        blocks.release(0);
        assert_eq!(blocks.oldest_cached(3), vec![(2, name(2)), (0, name(0))]);
        // let go of when nobody else holds it, back in its place: the older first again
        assert!(blocks.hold_back(1, name(1)));
        blocks.put_back(&name(1));
        assert_eq!(blocks.oldest_cached(3), vec![(1, name(1)), (2, name(2)), (0, name(0))]);
        // not once taken, nor under a name another block has
        assert_eq!(blocks.evict(1), vec![(1, name(1))]);
        assert_eq!(blocks.allocate(), Some(1));
        assert!(!blocks.hold_back(1, name(1)));
        assert_eq!(blocks.allocate(), Some(3));
        blocks.release(3);
        assert!(!blocks.hold_back(3, name(0)));
        assert_eq!(blocks.cached(), 2);
    }

    #[test]
    fn shrinking_moves_used_blocks_down() {
        let mut blocks = Blocks::new(8);
        let taken: Vec<u32> = (0..8).map(|_| blocks.allocate().unwrap()).collect();
        blocks.set_name(6, name(6));
        blocks.set_name(7, name(7));
        for &block in &taken[..6] {
            blocks.release(block);
        }
        blocks.release(7);
        // 6 is held, 7 cached, the rest free
        assert_eq!(blocks.shrink(1), None);
        assert_eq!(blocks.shrink(4), Some(vec![(6, 0), (7, 1)]));
        assert_eq!(blocks.capacity(), 4);
        assert_eq!(blocks.lookup(&name(7)), Some(1));
        assert_eq!(blocks.name(0), Some(name(6)));
        assert_eq!((blocks.used(), blocks.available()), (2, 2));
        blocks.release(0);
        blocks.release(1);
        assert_eq!(blocks.oldest_cached(2), vec![(0, name(6)), (1, name(7))]);
        assert_eq!(blocks.allocate(), Some(2));
    }
}
