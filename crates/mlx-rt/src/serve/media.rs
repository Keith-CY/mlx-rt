//! What was computed of a request's media, kept for the next request that shows the same media.
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::budget::{Account, Level, MemoryBudget, Reclaim};

/// The most entries a [`MediaCache`] keeps unless told otherwise.
const ENTRIES: usize = 64;

/// What a model's tower made of images or other media, kept by a key of the caller's (a hash of
/// the file, say) under a limit in bytes and in entries; the least recently used goes first.
/// `Send`, `Sync` and `Clone`; clones are the same cache.
///
/// A value is whatever the caller keeps for one piece of media: typically an
/// [`Owned`](crate::Owned) array of embeddings ([`Media::embeddings`](super::Media::embeddings))
/// with what else a request needs of it, and its size as the caller counts it. A conversation
/// sends its images again with every turn, and reading them again costs the tower each time;
/// with a cache a turn costs it only for the images that are new.
///
/// With [`MediaCache::with_budget`] the cache is a holder of a [`MemoryBudget`]: what it keeps is
/// counted, and given back at [`Level::Cached`] when another holder needs the room, before or
/// after the other holders' cached memory as [`MediaCache::with_order`] says. An
/// [`Owned`](crate::Owned) value's memory is freed on its worker, before that worker's next step.
pub struct MediaCache<K, V> {
    shared: Arc<Shared<K, V>>,
}

impl<K, V> Clone for MediaCache<K, V> {
    fn clone(&self) -> Self {
        MediaCache { shared: self.shared.clone() }
    }
}

struct Shared<K, V> {
    kept: Mutex<Kept<K, V>>,
}

struct Kept<K, V> {
    limit: usize,
    most: usize,
    bytes: usize,
    clock: u64,
    entries: HashMap<K, Entry<V>>,
    hits: u64,
    misses: u64,
    reclaimed: u64,
    account: Option<Account>,
}

struct Entry<V> {
    value: V,
    bytes: usize,
    used: u64,
}

/// What a [`MediaCache`] holds and how often it had what was asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MediaCacheStats {
    pub entries: usize,
    pub bytes: usize,
    /// [`MediaCache::get`] calls that found their key
    pub hits: u64,
    /// And those that did not
    pub misses: u64,
    /// Bytes given back because the budget asked for them ([`MediaCache::with_budget`]): not
    /// those dropped for the cache's own limits, replaced, or cleared
    pub reclaimed_bytes: u64,
}

impl<K: Hash + Eq + Clone, V> Kept<K, V> {
    /// Takes out the least recently used entry, if there is one.
    fn take_oldest(&mut self) -> Option<Entry<V>> {
        let oldest = self.entries.iter().min_by_key(|(_, entry)| entry.used).map(|(key, _)| key.clone())?;
        let gone = self.entries.remove(&oldest)?;
        self.bytes -= gone.bytes;
        Some(gone)
    }

    fn tell(&self) {
        if let Some(account) = &self.account {
            account.set(self.bytes);
        }
    }
}

impl<K, V> Shared<K, V> {
    fn lock(&self) -> MutexGuard<'_, Kept<K, V>> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<K: Hash + Eq + Clone, V: Clone> MediaCache<K, V> {
    /// A cache of at most `limit` bytes and 64 entries. A limit of 0 keeps nothing.
    pub fn new(limit: usize) -> MediaCache<K, V> {
        let kept = Kept {
            limit,
            most: ENTRIES,
            bytes: 0,
            clock: 0,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
            reclaimed: 0,
            account: None,
        };
        MediaCache { shared: Arc::new(Shared { kept: Mutex::new(kept) }) }
    }

    /// With at most `entries` entries, in place of 64.
    pub fn with_entries(self, entries: usize) -> MediaCache<K, V> {
        self.shared.lock().most = entries;
        self
    }

    /// Whether the cache keeps anything.
    pub fn enabled(&self) -> bool {
        let kept = self.shared.lock();
        kept.limit > 0 && kept.most > 0
    }

    /// The value kept under `key`, which then counts as just used.
    pub fn get(&self, key: &K) -> Option<V> {
        let mut kept = self.shared.lock();
        kept.clock += 1;
        let clock = kept.clock;
        match kept.entries.get_mut(key) {
            Some(entry) => {
                entry.used = clock;
                let value = entry.value.clone();
                kept.hits += 1;
                Some(value)
            }
            None => {
                kept.misses += 1;
                None
            }
        }
    }

    /// Keeps `value`, of `bytes` bytes, under `key` in place of what was there, dropping the least
    /// recently used entries to make room. A value larger than the whole limit is not kept.
    pub fn insert(&self, key: K, value: V, bytes: usize) {
        // dropped after the lock is let go: a value's drop may do work of its own
        let mut gone = Vec::new();
        {
            let mut kept = self.shared.lock();
            if kept.limit == 0 || kept.most == 0 {
                return;
            }
            if let Some(old) = kept.entries.remove(&key) {
                kept.bytes -= old.bytes;
                gone.push(old);
            }
            if bytes <= kept.limit {
                while kept.bytes + bytes > kept.limit || kept.entries.len() >= kept.most {
                    match kept.take_oldest() {
                        Some(old) => gone.push(old),
                        None => break,
                    }
                }
                kept.clock += 1;
                kept.bytes += bytes;
                let used = kept.clock;
                kept.entries.insert(key, Entry { value, bytes, used });
            }
            kept.tell();
        }
        drop(gone);
    }

    /// Drops everything kept.
    pub fn clear(&self) {
        let gone = {
            let mut kept = self.shared.lock();
            kept.bytes = 0;
            kept.tell();
            std::mem::take(&mut kept.entries)
        };
        drop(gone);
    }

    pub fn stats(&self) -> MediaCacheStats {
        let kept = self.shared.lock();
        MediaCacheStats {
            entries: kept.entries.len(),
            bytes: kept.bytes,
            hits: kept.hits,
            misses: kept.misses,
            reclaimed_bytes: kept.reclaimed,
        }
    }
}

impl<K: Hash + Eq + Clone + Send + 'static, V: Clone + Send + 'static> MediaCache<K, V> {
    /// Counts what the cache keeps to `budget`, as the holder `name`, and gives it back when the
    /// budget asks for cached memory.
    pub fn with_budget(self, budget: &MemoryBudget, name: &str) -> MediaCache<K, V> {
        let account = budget.account_with(name, self.shared.clone());
        let mut kept = self.shared.lock();
        account.set(kept.bytes);
        kept.account = Some(account);
        drop(kept);
        self
    }

    /// With a budget: the cache is asked to give memory back in the order `order` among the
    /// budget's holders of cached memory, the lowest first ([`Account::with_order`]); 0 unless
    /// set. After [`MediaCache::with_budget`].
    pub fn with_order(self, order: u8) -> MediaCache<K, V> {
        let mut kept = self.shared.lock();
        kept.account = kept.account.take().map(|account| account.with_order(order));
        drop(kept);
        self
    }
}

impl<K: Hash + Eq + Clone + Send, V: Send> Reclaim for Shared<K, V> {
    fn reclaimable(&self, level: Level) -> usize {
        match level {
            Level::Cached => self.lock().bytes,
            _ => 0,
        }
    }

    fn reclaim(&self, bytes: usize, level: Level) {
        if level != Level::Cached {
            return;
        }
        let mut gone = Vec::new();
        {
            let mut kept = self.lock();
            let target = kept.bytes.saturating_sub(bytes);
            while kept.bytes > target {
                match kept.take_oldest() {
                    Some(old) => {
                        kept.reclaimed += old.bytes as u64;
                        gone.push(old);
                    }
                    None => break,
                }
            }
            kept.tell();
        }
        drop(gone);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::Grant;

    fn stats(entries: usize, bytes: usize, hits: u64, misses: u64) -> MediaCacheStats {
        MediaCacheStats { entries, bytes, hits, misses, reclaimed_bytes: 0 }
    }

    #[test]
    fn the_least_recently_used_goes_first_over_the_bytes() {
        let cache = MediaCache::new(100);
        cache.insert(1, 'a', 40);
        cache.insert(2, 'b', 40);
        assert_eq!(cache.get(&1), Some('a'));
        cache.insert(3, 'c', 40);
        assert_eq!(cache.get(&2), None);
        assert_eq!(cache.get(&1), Some('a'));
        assert_eq!(cache.get(&3), Some('c'));
        // larger than the whole cache: not kept, and nothing is dropped for it
        cache.insert(4, 'd', 101);
        assert_eq!(cache.get(&4), None);
        assert_eq!(cache.stats(), stats(2, 80, 3, 2));
        // the same key again takes the place of what was there
        cache.insert(3, 'e', 60);
        assert_eq!(cache.get(&3), Some('e'));
        assert_eq!(cache.stats(), stats(2, 100, 4, 2));
        cache.clear();
        assert_eq!(cache.stats(), stats(0, 0, 4, 2));
    }

    #[test]
    fn the_entries_are_limited_and_a_limit_of_nothing_keeps_nothing() {
        let cache = MediaCache::new(1 << 20);
        for n in 0..70 {
            cache.insert(n, n, 1);
        }
        assert_eq!((cache.stats().entries, cache.stats().bytes), (64, 64));
        assert_eq!(cache.get(&5), None);
        assert_eq!(cache.get(&6), Some(6));
        let few = MediaCache::new(1 << 20).with_entries(2);
        for n in 0..5 {
            few.insert(n, n, 1);
        }
        assert_eq!(few.stats().entries, 2);
        let off = MediaCache::new(0);
        assert!(!off.enabled() && cache.enabled());
        off.insert(1, 1, 0);
        assert_eq!(off.get(&1), None);
        assert_eq!(off.stats().entries, 0);
    }

    #[test]
    fn a_budget_counts_what_is_kept_and_takes_it_back_oldest_first() {
        let budget = MemoryBudget::new(1000);
        let cache = MediaCache::new(600).with_budget(&budget, "images");
        let other = budget.account("other");
        cache.insert(1, 'a', 200);
        cache.insert(2, 'b', 200);
        cache.insert(3, 'c', 200);
        assert_eq!(cache.get(&1), Some('a'));
        assert_eq!(budget.held(), 600);
        // 300 more than fit: the two least recently used go
        assert!(matches!(other.request(700, Level::Cached), Grant::Wait(_)));
        assert_eq!((cache.stats().entries, cache.stats().bytes, budget.held()), (1, 200, 200));
        assert_eq!(cache.stats().reclaimed_bytes, 400);
        assert_eq!(cache.get(&1), Some('a'));
        assert!(matches!(other.request(700, Level::Cached), Grant::Granted));
        // what is dropped for the cache's own limit, or cleared, is not counted as given back
        cache.insert(4, 'd', 500);
        cache.clear();
        assert_eq!(budget.held(), 700);
        assert_eq!(cache.stats().reclaimed_bytes, 400);
    }

    #[test]
    fn the_cache_gives_back_in_its_order_among_the_holders() {
        let budget = MemoryBudget::new(1000);
        let first = MediaCache::new(400).with_budget(&budget, "images").with_order(1);
        let second = MediaCache::new(400).with_budget(&budget, "sounds");
        first.insert(1, 'a', 400);
        second.insert(1, 'b', 400);
        let other = budget.account("other");
        // 200 more than fit: the cache of the lower order gives them, whichever was opened first
        assert!(matches!(other.request(400, Level::Cached), Grant::Wait(_)));
        assert_eq!((first.stats().bytes, second.stats().bytes), (400, 0));
        assert_eq!((first.stats().reclaimed_bytes, second.stats().reclaimed_bytes), (0, 400));
    }
}
