//! Work on threads where there are threads (rayon: natively, and in the threaded WebAssembly build), one by one
//! otherwise. map keeps the items' order, so both give the same answer.

#[cfg(feature = "threads")]
pub fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    use rayon::prelude::*;
    items.par_iter().map(f).collect()
}

#[cfg(not(feature = "threads"))]
pub fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    items.iter().map(f).collect()
}

/// f(0) .. f(n - 1), on threads where there are threads (in any order: f must only write what no other call writes)
#[cfg(feature = "threads")]
pub fn each(n: usize, f: impl Fn(usize) + Sync + Send) {
    use rayon::prelude::*;
    (0..n).into_par_iter().for_each(f);
}

#[cfg(not(feature = "threads"))]
pub fn each(n: usize, f: impl Fn(usize) + Sync + Send) {
    (0..n).for_each(f);
}

/// the threads work is spread over (1 without threads)
#[cfg(feature = "threads")]
pub fn threads() -> usize {
    rayon::current_num_threads()
}

#[cfg(not(feature = "threads"))]
pub fn threads() -> usize {
    1
}

/// A pointer that threads share to write disjoint parts of what it points to (each user's duty).
pub struct Disjoint<T>(pub *mut T);
unsafe impl<T> Send for Disjoint<T> {}
unsafe impl<T> Sync for Disjoint<T> {}
impl<T> Clone for Disjoint<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Disjoint<T> {}
impl<T> Disjoint<T> {
    /// (a method, so that closures take the whole Disjoint, which is Sync, not its raw pointer)
    #[inline]
    pub fn get(self) -> *mut T {
        self.0
    }
}
