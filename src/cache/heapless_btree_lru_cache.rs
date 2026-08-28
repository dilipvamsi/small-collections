#![cfg(feature = "lru")]
//! Stack-allocated LRU cache using a sorted index for $O(\log N)$ lookups.

use core::mem::MaybeUninit;
use core::num::NonZeroUsize;
use core::ptr;
use heapless::Vec as HeaplessVec;
use std::borrow::Borrow;
use std::hash::Hash;

use crate::AnyLruCache;
use crate::IndexType;

/// A **stack-allocated LRU cache** using binary search for $O(\log N)$ lookups.
///
/// # Architecture & Pseudocode
/// This cache avoids the overhead of hashing by maintaining a sorted array of
/// physical slot indices based on key comparison. It uses a **Struct-of-Arrays (SoA)**
/// layout combined with an intrusive doubly-linked list and a free list.
///
/// - `sorted_indices`: A `heapless::Vec<I, N>` maintaining indices `idx` sorted by `keys[idx]`.
/// - `keys`, `values`: Storage slots for the actual data (`MaybeUninit`).
/// - `prevs`, `nexts`: Parallel arrays representing the doubly-linked list of LRU order.
///   The `nexts` array also doubles as the singly-linked free list for available slots.
/// - `head`, `tail`: Pointers to the Most Recently Used (MRU) and Least Recently Used (LRU) slots.
/// - `free_head`: Pointer to the first available empty slot.
///
/// ## Put Algorithm
/// ```text
/// 1. Binary search `sorted_indices` for the key.
/// 2. If found at `pos`:
///    a. Let `idx = sorted_indices[pos]`.
///    b. Update `values[idx]`.
///    c. Promote `idx` to `head` (MRU).
/// 3. Else (new key, missing at `err_pos`):
///    a. If cache is logically full (`len >= cap`), call `pop_lru_internal()`:
///       i.   Read `idx = tail`.
///       ii.  Binary search for `keys[idx]` in `sorted_indices` and remove it.
///       iii. Detach `idx` from LRU list, push to `free_head`.
///       iv.  Re-run binary search for the *new* key to update `err_pos` (since removal shifts items).
///    b. If `len == N` (absolute stack capacity), return Err (triggers heap spill in wrapper).
///    c. Pop `idx` from `free_head`.
///    d. Write `key` to `keys[idx]` and `value` to `values[idx]`.
///    e. Insert `idx` into `sorted_indices` at `err_pos`.
///    f. Attach `idx` to `head` (MRU).
/// ```
pub struct HeaplessBTreeLruCache<K, V, const N: usize, I: IndexType = u8> {
    /// Automatically generated documentation for this item.
    pub keys: [MaybeUninit<K>; N],
    /// Automatically generated documentation for this item.
    pub values: [MaybeUninit<V>; N],
    /// Automatically generated documentation for this item.
    pub prevs: [I; N],
    /// Automatically generated documentation for this item.
    pub nexts: [I; N],
    /// Automatically generated documentation for this item.
    pub sorted_indices: HeaplessVec<I, N>,
    /// Automatically generated documentation for this item.
    pub head: I,
    /// Automatically generated documentation for this item.
    pub tail: I,
    /// Automatically generated documentation for this item.
    pub num_entries: I,
    /// Automatically generated documentation for this item.
    pub free_head: I,
}

impl<K, V, const N: usize, I: IndexType> HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
{
    /// Automatically generated documentation for this item.
    pub fn new() -> Self {
        const {
            assert!(
                std::mem::size_of::<Self>() <= 16 * 1024,
                "HeaplessBTreeLruCache is too large! The struct size exceeds the 16KB limit. Reduce N."
            );
        }
        let prevs = [I::NONE; N];
        let mut nexts = [I::NONE; N];
        let mut idx = I::ZERO;
        for slot in nexts.iter_mut() {
            idx = idx.inc();
            *slot = idx;
        }
        if N > 0 {
            nexts[N - 1] = I::NONE;
        }

        Self {
            keys: unsafe { MaybeUninit::uninit().assume_init() },
            values: unsafe { MaybeUninit::uninit().assume_init() },
            prevs,
            nexts,
            sorted_indices: HeaplessVec::new(),
            head: I::NONE,
            tail: I::NONE,
            num_entries: I::ZERO,
            free_head: if N > 0 { I::ZERO } else { I::NONE },
        }
    }

    /// Returns the number of elements.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.num_entries.as_usize()
    }

    /// Returns `true` if the collection is empty.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.num_entries.is_zero()
    }

    /// Returns a reference to the value corresponding to the key.
    pub fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        if let Ok(pos) = self.binary_search(key) {
            let idx = self.sorted_indices[pos];
            self.promote_idx(idx);
            Some(unsafe { &*self.values[idx.as_usize()].as_ptr() })
        } else {
            None
        }
    }

    /// Returns a reference to the value corresponding to the key.
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        if let Ok(pos) = self.binary_search(key) {
            let idx = self.sorted_indices[pos];
            self.promote_idx(idx);
            Some(unsafe { &mut *self.values[idx.as_usize()].as_mut_ptr() })
        } else {
            None
        }
    }

    /// Returns a reference to the next item.
    pub fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        if let Ok(pos) = self.binary_search(key) {
            let idx = self.sorted_indices[pos];
            Some(unsafe { &*self.values[idx.as_usize()].as_ptr() })
        } else {
            None
        }
    }

    /// Returns a reference to the next item.
    pub fn peek_lru(&self) -> Option<(&K, &V)> {
        if self.tail != I::NONE {
            let idx = self.tail.as_usize();
            unsafe { Some((&*self.keys[idx].as_ptr(), &*self.values[idx].as_ptr())) }
        } else {
            None
        }
    }

    /// Returns an iterator over the elements.
    pub fn iter(&self) -> Iter<'_, K, V, N, I> {
        Iter {
            cache: self,
            curr: self.head,
            remaining: self.num_entries.as_usize(),
        }
    }

    /// Returns an iterator over the elements.
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V, N, I> {
        IterMut {
            curr: self.head,
            remaining: self.num_entries.as_usize(),
            keys: &self.keys as *const [MaybeUninit<K>; N],
            values: &mut self.values as *mut [MaybeUninit<V>; N],
            nexts: &self.nexts as *const [I; N],
            _marker: core::marker::PhantomData,
        }
    }

    /// Pushes a key-value pair, updating the LRU list.
    pub fn put(&mut self, key: K, value: V, cap: usize) -> (Option<V>, Result<(), (K, V)>) {
        match self.binary_search(key.borrow()) {
            Ok(pos) => {
                let idx = self.sorted_indices[pos];
                let old = unsafe { ptr::replace(self.values[idx.as_usize()].as_mut_ptr(), value) };
                self.promote_idx(idx);
                (Some(old), Ok(()))
            }
            Err(_insert_pos) => {
                if self.len() >= cap {
                    self.pop_lru_internal();
                }

                if self.len() >= N {
                    return (None, Err((key, value)));
                }

                let idx = self.free_head;
                self.free_head = self.nexts[idx.as_usize()];

                // Re-calculate insert_pos as pop_lru might have changed it
                let final_pos = match self.binary_search(key.borrow()) {
                    Ok(_) => unreachable!(),
                    Err(p) => p,
                };

                self.sorted_indices.insert(final_pos, idx).ok();
                unsafe {
                    ptr::write(self.keys[idx.as_usize()].as_mut_ptr(), key);
                    ptr::write(self.values[idx.as_usize()].as_mut_ptr(), value);
                }
                self.attach_front(idx);
                self.num_entries = self.num_entries.inc();
                (None, Ok(()))
            }
        }
    }

    fn binary_search<Q>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        self.sorted_indices.as_slice().binary_search_by(|&idx| {
            let k = unsafe { &*self.keys[idx.as_usize()].as_ptr() };
            k.borrow().cmp(key)
        })
    }

    fn promote_idx(&mut self, idx: I) {
        if idx != self.head {
            self.detach(idx);
            self.attach_front(idx);
        }
    }

    fn detach(&mut self, idx: I) {
        let (p, n) = (self.prevs[idx.as_usize()], self.nexts[idx.as_usize()]);
        if p != I::NONE {
            self.nexts[p.as_usize()] = n;
        } else {
            self.head = n;
        }
        if n != I::NONE {
            self.prevs[n.as_usize()] = p;
        } else {
            self.tail = p;
        }
    }

    fn attach_front(&mut self, idx: I) {
        self.prevs[idx.as_usize()] = I::NONE;
        self.nexts[idx.as_usize()] = self.head;
        if self.head != I::NONE {
            self.prevs[self.head.as_usize()] = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    fn attach_back(&mut self, idx: I) {
        self.nexts[idx.as_usize()] = I::NONE;
        self.prevs[idx.as_usize()] = self.tail;
        if self.tail != I::NONE {
            self.nexts[self.tail.as_usize()] = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    fn pop_lru_internal(&mut self) -> Option<(K, V)> {
        if self.tail != I::NONE {
            let idx = self.tail;
            let key = unsafe { ptr::read(self.keys[idx.as_usize()].as_ptr()) };
            let val = unsafe { ptr::read(self.values[idx.as_usize()].as_ptr()) };
            self.detach(idx);
            if let Ok(pos) = self.binary_search(key.borrow()) {
                self.sorted_indices.remove(pos);
            }
            self.nexts[idx.as_usize()] = self.free_head;
            self.free_head = idx;
            self.num_entries = self.num_entries.dec();
            Some((key, val))
        } else {
            None
        }
    }

    fn pop_mru_internal(&mut self) -> Option<(K, V)> {
        if self.head != I::NONE {
            let idx = self.head;
            let key = unsafe { ptr::read(self.keys[idx.as_usize()].as_ptr()) };
            let val = unsafe { ptr::read(self.values[idx.as_usize()].as_ptr()) };
            self.detach(idx);
            if let Ok(pos) = self.binary_search(key.borrow()) {
                self.sorted_indices.remove(pos);
            }
            self.nexts[idx.as_usize()] = self.free_head;
            self.free_head = idx;
            self.num_entries = self.num_entries.dec();
            Some((key, val))
        } else {
            None
        }
    }
}

impl<K: Hash + Eq + Ord + Clone, V, const N: usize, I: IndexType> Default
    for HeaplessBTreeLruCache<K, V, N, I>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, const N: usize, I: IndexType> AnyLruCache<K, V> for HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
{
    fn len(&self) -> usize {
        self.num_entries.as_usize()
    }
    fn cap(&self) -> NonZeroUsize {
        NonZeroUsize::new(N.max(1)).unwrap()
    }
    fn put(&mut self, key: K, value: V) -> Option<V> {
        self.put(key, value, N).0
    }
    fn put_with_cap(
        &mut self,
        key: K,
        value: V,
        cap: NonZeroUsize,
    ) -> (Option<V>, Result<(), (K, V)>) {
        self.put(key, value, cap.get())
    }
    fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        self.get(key)
    }
    fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        self.get_mut(key)
    }
    fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        self.peek(key)
    }
    fn clear(&mut self) {
        // `Drop` for this type walks the LRU list from `head`, so unlink each
        // entry before destroying it: a destructor is user-controlled and may
        // unwind, and whatever is left must stay reachable exactly once.
        self.sorted_indices.clear();
        self.tail = I::NONE;
        self.num_entries = I::ZERO;

        while self.head != I::NONE {
            let idx = self.head.as_usize();
            self.head = self.nexts[idx];
            unsafe {
                ptr::drop_in_place(self.keys[idx].as_mut_ptr());
                ptr::drop_in_place(self.values[idx].as_mut_ptr());
            }
        }

        // Rebuild the free list only once the storage is empty: it reuses
        // `nexts`, which the walk above needs intact.
        self.free_head = if N > 0 { I::ZERO } else { I::NONE };
        if N > 0 {
            let mut idx = I::ZERO;
            for slot in self.nexts.iter_mut() {
                idx = idx.inc();
                *slot = idx;
            }
            self.nexts[N - 1] = I::NONE;
        }
    }
    fn pop_lru(&mut self) -> Option<(K, V)> {
        self.pop_lru_internal()
    }
    fn contains<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        self.binary_search(key).is_ok()
    }
    fn push(&mut self, key: K, value: V) -> Option<(K, V)> {
        match self.put(key, value, N) {
            (None, Err(item)) => Some(item),
            _ => None,
        }
    }
    fn pop<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        if let Ok(pos) = self.binary_search(key) {
            let idx = self.sorted_indices.remove(pos);
            unsafe {
                // Move both halves of the entry out and finish unlinking it
                // before running any user code: the key's destructor may
                // unwind, and the cache must already describe its
                // post-removal state by then.
                let removed_key = ptr::read(self.keys[idx.as_usize()].as_ptr());
                let val = ptr::read(self.values[idx.as_usize()].as_ptr());

                self.detach(idx);
                self.nexts[idx.as_usize()] = self.free_head;
                self.free_head = idx;
                self.num_entries = self.num_entries.dec();

                // The cache no longer owns the key, so an unwind here is
                // harmless.
                drop(removed_key);

                Some(val)
            }
        } else {
            None
        }
    }
    fn pop_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        if let Ok(pos) = self.binary_search(key) {
            let idx = self.sorted_indices.remove(pos);
            unsafe {
                let key = ptr::read(self.keys[idx.as_usize()].as_ptr());
                let val = ptr::read(self.values[idx.as_usize()].as_ptr());
                self.detach(idx);
                self.nexts[idx.as_usize()] = self.free_head;
                self.free_head = idx;
                self.num_entries = self.num_entries.dec();
                Some((key, val))
            }
        } else {
            None
        }
    }
    fn promote<Q>(&mut self, key: &Q)
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        if let Ok(pos) = self.binary_search(key) {
            self.promote_idx(self.sorted_indices[pos]);
        }
    }
    fn demote<Q>(&mut self, key: &Q)
    where
        K: Borrow<Q>,
        Q: Hash + Eq + Ord + ?Sized,
    {
        if let Ok(pos) = self.binary_search(key) {
            let idx = self.sorted_indices[pos];
            if idx != self.tail {
                self.detach(idx);
                self.attach_back(idx);
            }
        }
    }
    fn peek_lru(&self) -> Option<(&K, &V)> {
        self.peek_lru()
    }
}

impl<'a, K, V, const N: usize, I: IndexType> crate::cache::lru_cache::LruIteratorSupport<'a, K, V>
    for HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone + 'a,
    V: 'a,
{
    type Iter = Iter<'a, K, V, N, I>;
    type IterMut = IterMut<'a, K, V, N, I>;
    fn iter(&'a self) -> Self::Iter {
        self.iter()
    }
    fn iter_mut(&'a mut self) -> Self::IterMut {
        self.iter_mut()
    }
}

/// A structure representing `Iter`.
#[derive(Debug)]
pub struct Iter<'a, K: 'a, V: 'a, const N: usize, I: IndexType> {
    cache: &'a HeaplessBTreeLruCache<K, V, N, I>,
    curr: I,
    remaining: usize,
}

impl<'a, K, V, const N: usize, I: IndexType> Iterator for Iter<'a, K, V, N, I> {
    type Item = (&'a K, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        if self.curr == I::NONE {
            return None;
        }
        let idx = self.curr.as_usize();
        let (key, val) = unsafe {
            (
                &*self.cache.keys[idx].as_ptr(),
                &*self.cache.values[idx].as_ptr(),
            )
        };
        self.curr = self.cache.nexts[idx];
        self.remaining -= 1;
        Some((key, val))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a, K, V, const N: usize, I: IndexType> ExactSizeIterator for Iter<'a, K, V, N, I> {}

/// A structure representing `IterMut`.
#[derive(Debug)]
pub struct IterMut<'a, K: 'a, V: 'a, const N: usize, I: IndexType> {
    curr: I,
    remaining: usize,
    keys: *const [MaybeUninit<K>; N],
    values: *mut [MaybeUninit<V>; N],
    nexts: *const [I; N],
    _marker: core::marker::PhantomData<&'a mut V>,
}

impl<'a, K, V, const N: usize, I: IndexType> Iterator for IterMut<'a, K, V, N, I> {
    type Item = (&'a K, &'a mut V);
    fn next(&mut self) -> Option<Self::Item> {
        if self.curr == I::NONE {
            return None;
        }
        let idx = self.curr.as_usize();
        unsafe {
            let key = &*(*self.keys)[idx].as_ptr();
            let val = &mut *(*self.values)[idx].as_mut_ptr();
            self.curr = (*self.nexts)[idx];
            self.remaining -= 1;
            Some((key, val))
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a, K, V, const N: usize, I: IndexType> ExactSizeIterator for IterMut<'a, K, V, N, I> {}

/// A structure representing `IntoIter`.
pub struct IntoIter<K, V, const N: usize, I: IndexType> {
    cache: HeaplessBTreeLruCache<K, V, N, I>,
}

impl<K, V, const N: usize, I: IndexType> Iterator for IntoIter<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
{
    type Item = (K, V);
    fn next(&mut self) -> Option<Self::Item> {
        self.cache.pop_mru_internal()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.cache.len();
        (len, Some(len))
    }
}

impl<K, V, const N: usize, I: IndexType> ExactSizeIterator for IntoIter<K, V, N, I> where
    K: Hash + Eq + Ord + Clone
{
}

impl<K, V, const N: usize, I: IndexType> IntoIterator for HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
{
    type Item = (K, V);
    type IntoIter = IntoIter<K, V, N, I>;
    fn into_iter(self) -> Self::IntoIter {
        IntoIter { cache: self }
    }
}

impl<'a, K, V, const N: usize, I: IndexType> IntoIterator for &'a HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
{
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V, N, I>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, K, V, const N: usize, I: IndexType> IntoIterator
    for &'a mut HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
{
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V, N, I>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<K, V, const N: usize, I> FromIterator<(K, V)> for HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
    I: IndexType,
{
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut cache = Self::default();
        for (k, v) in iter {
            let _ = cache.put(k, v, N);
        }
        cache
    }
}

impl<K, V, const N: usize, I> Extend<(K, V)> for HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
    I: IndexType,
{
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        for (k, v) in iter {
            let _ = self.put(k, v, N);
        }
    }
}

impl<K, V, const N: usize, I: IndexType> Clone for HeaplessBTreeLruCache<K, V, N, I>
where
    K: Hash + Eq + Ord + Clone,
    V: Clone,
{
    fn clone(&self) -> Self {
        let mut new_keys: [MaybeUninit<K>; N] = unsafe { MaybeUninit::uninit().assume_init() };
        let mut new_vals: [MaybeUninit<V>; N] = unsafe { MaybeUninit::uninit().assume_init() };
        let mut curr = self.head;
        while curr != I::NONE {
            let idx = curr.as_usize();
            let k = unsafe { &*self.keys[idx].as_ptr() };
            let v = unsafe { &*self.values[idx].as_ptr() };
            unsafe {
                ptr::write(new_keys[idx].as_mut_ptr(), k.clone());
                ptr::write(new_vals[idx].as_mut_ptr(), v.clone());
            }
            curr = self.nexts[idx];
        }
        Self {
            keys: new_keys,
            values: new_vals,
            prevs: self.prevs,
            nexts: self.nexts,
            sorted_indices: self.sorted_indices.clone(),
            head: self.head,
            tail: self.tail,
            num_entries: self.num_entries,
            free_head: self.free_head,
        }
    }
}

impl<K, V, const N: usize, I: IndexType> Drop for HeaplessBTreeLruCache<K, V, N, I> {
    fn drop(&mut self) {
        let mut curr = self.head;
        while curr != I::NONE {
            let idx = curr.as_usize();
            let next = self.nexts[idx];
            unsafe {
                ptr::drop_in_place(self.keys[idx].as_mut_ptr());
                ptr::drop_in_place(self.values[idx].as_mut_ptr());
            }
            curr = next;
        }
    }
}

impl<K, V, const N: usize, I: IndexType> std::fmt::Debug for HeaplessBTreeLruCache<K, V, N, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeaplessBTreeLruCache")
            .field("num_entries", &self.num_entries)
            .field("head", &self.head)
            .field("tail", &self.tail)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sorted_consistency() {
        let mut cache: HeaplessBTreeLruCache<i32, i32, 4> = HeaplessBTreeLruCache::new();
        // Insert in reverse order to test sorted insertion
        let _ = cache.put(4, 40, 4);
        let _ = cache.put(2, 20, 4);
        let _ = cache.put(3, 30, 4);
        let _ = cache.put(1, 10, 4);

        assert_eq!(cache.len(), 4);
        // Verify sorted indices
        let sorted_keys: Vec<_> = cache
            .sorted_indices
            .iter()
            .map(|&idx| unsafe { *cache.keys[idx.as_usize()].as_ptr() })
            .collect();
        assert_eq!(sorted_keys, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_eviction_with_sorted_lookup() {
        let mut cache: HeaplessBTreeLruCache<i32, i32, 2> = HeaplessBTreeLruCache::new();
        let _ = cache.put(1, 10, 2);
        let _ = cache.put(2, 20, 2);

        // Use 1, making 2 the LRU
        cache.get(&1);

        let _ = cache.put(3, 30, 2); // Should evict 2
        assert!(!cache.contains(&2));
        assert!(cache.contains(&1));
        assert!(cache.contains(&3));

        let sorted_keys: Vec<_> = cache
            .sorted_indices
            .iter()
            .map(|&idx| unsafe { *cache.keys[idx.as_usize()].as_ptr() })
            .collect();
        assert_eq!(sorted_keys, vec![1, 3]);
    }

    #[test]
    fn test_clone() {
        let mut cache: HeaplessBTreeLruCache<i32, i32, 4> = HeaplessBTreeLruCache::new();
        let _ = cache.put(1, 10, 4);
        let cloned = cache.clone();
        assert_eq!(cloned.len(), 1);
        assert!(cloned.contains(&1));
    }

    /// `clear` must not leave the cache claiming ownership of entries it has
    /// already destroyed.
    ///
    /// The method walks the LRU list destroying each key and value in place and
    /// resets the list, the sorted index, the entry count and the free list only
    /// afterwards. A destructor is user-controlled and may unwind; if it does,
    /// `head` still points at the entry that was just destroyed, and `Drop`
    /// walks the same list a second time.
    #[test]
    fn clear_is_panic_safe() {
        use std::cell::Cell;
        use std::panic::{catch_unwind, AssertUnwindSafe};

        thread_local! {
            static LIVE: Cell<isize> = const { Cell::new(0) };
        }

        struct Value {
            panic_on_drop: bool,
        }

        impl Value {
            fn new(panic_on_drop: bool) -> Self {
                LIVE.with(|l| l.set(l.get() + 1));
                Value { panic_on_drop }
            }
        }

        impl Drop for Value {
            fn drop(&mut self) {
                LIVE.with(|l| l.set(l.get() - 1));
                if self.panic_on_drop {
                    // Disarm first: a panic escaping a destructor that is
                    // itself running during an unwind aborts the process.
                    self.panic_on_drop = false;
                    panic!("the value's destructor unwound");
                }
            }
        }

        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut cache: HeaplessBTreeLruCache<u32, Value, 4> = HeaplessBTreeLruCache::new();
            cache.push(0, Value::new(false));
            cache.push(1, Value::new(true));
            cache.push(2, Value::new(false));

            cache.clear();
        }));

        assert!(
            result.is_err(),
            "a destructor must have unwound out of `clear`"
        );
        assert_eq!(
            LIVE.with(|l| l.get()),
            0,
            "every value must be destroyed exactly once"
        );
    }

    /// `pop` must not leave the cache claiming ownership of a key it has
    /// already destroyed.
    ///
    /// The method destroys the key in place and only afterwards detaches the
    /// entry, returns its slot to the free list and decrements the count. If
    /// the key's destructor unwinds, the entry is still on the LRU list, and
    /// `Drop` destroys the same key a second time.
    #[test]
    fn pop_is_panic_safe() {
        use std::cell::Cell;
        use std::hash::{Hash, Hasher};
        use std::panic::{catch_unwind, AssertUnwindSafe};

        thread_local! {
            static LIVE: Cell<isize> = const { Cell::new(0) };
        }

        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct Key {
            value: u32,
            panic_on_drop: bool,
        }

        impl Key {
            fn new(value: u32, panic_on_drop: bool) -> Self {
                LIVE.with(|l| l.set(l.get() + 1));
                Key {
                    value,
                    panic_on_drop,
                }
            }
        }

        impl Clone for Key {
            fn clone(&self) -> Self {
                // The clone must not inherit the arming: only the original is
                // meant to unwind, and a clone destroyed during unwinding would
                // abort the process.
                Key::new(self.value, false)
            }
        }

        impl Hash for Key {
            fn hash<H: Hasher>(&self, state: &mut H) {
                self.value.hash(state);
            }
        }

        impl std::borrow::Borrow<u32> for Key {
            fn borrow(&self) -> &u32 {
                &self.value
            }
        }

        impl Drop for Key {
            fn drop(&mut self) {
                LIVE.with(|l| l.set(l.get() - 1));
                if self.panic_on_drop {
                    // Disarm first: a panic escaping a destructor that is
                    // itself running during an unwind aborts the process.
                    self.panic_on_drop = false;
                    panic!("the key's destructor unwound");
                }
            }
        }

        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut cache: HeaplessBTreeLruCache<Key, u32, 4> = HeaplessBTreeLruCache::new();
            cache.push(Key::new(0, false), 0);
            cache.push(Key::new(1, true), 1);
            cache.push(Key::new(2, false), 2);

            cache.pop(&1u32);
        }));

        assert!(
            result.is_err(),
            "the key's destructor must have unwound out of `pop`"
        );
        assert_eq!(
            LIVE.with(|l| l.get()),
            0,
            "every key must be destroyed exactly once"
        );
    }
}
