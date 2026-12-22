//! Runtime bridge for `flat_spec_v` inside `verus_kv_harness`.
//!
//! Enables Arm B0/B1's single verified source file (`src/flat_impl_v.rs`) to compile
//! and execute directly inside `cargo test` and `bench` after ghost erasure, closing
//! any split-file gap between Verus verification and executable evaluation.

#![allow(dead_code, non_camel_case_types)]

use std::marker::PhantomData;

pub use crate::flat_kv_trait::{KvError, SetupParams};
use crate::pm_region::PmRegion;

/// Zero-sized runtime stubs for Verus ghost/spec types that may appear in struct fields
/// or `use` statements after ghost erasure.
pub mod verus_shim {
    use std::marker::PhantomData;

    /// Zero-sized runtime representation of Verus `Ghost<T>` (erased at runtime).
    #[derive(Debug)]
    pub struct Ghost<T: ?Sized>(PhantomData<fn() -> T>);

    impl<T: ?Sized> Clone for Ghost<T> {
        fn clone(&self) -> Self {
            Self(PhantomData)
        }
    }

    impl<T: ?Sized> Copy for Ghost<T> {}

    impl<T: ?Sized> Default for Ghost<T> {
        fn default() -> Self {
            Self(PhantomData)
        }
    }

    impl<T: ?Sized> Ghost<T> {
        #[inline(always)]
        pub const fn erased() -> Self {
            Self(PhantomData)
        }
    }

    /// Zero-sized runtime representation of Verus `Tracked<T>`.
    #[derive(Debug)]
    pub struct Tracked<T: ?Sized>(PhantomData<fn() -> T>);

    impl<T: ?Sized> Clone for Tracked<T> {
        fn clone(&self) -> Self {
            Self(PhantomData)
        }
    }

    impl<T: ?Sized> Copy for Tracked<T> {}

    impl<T: ?Sized> Default for Tracked<T> {
        fn default() -> Self {
            Self(PhantomData)
        }
    }

    impl<T: ?Sized> Tracked<T> {
        #[inline(always)]
        pub const fn erased() -> Self {
            Self(PhantomData)
        }
    }

    /// Phantom stubs for Verus mathematical collection and integer types.
    pub struct Seq<T>(PhantomData<T>);
    pub struct Map<K, V>(PhantomData<(K, V)>);
    pub struct Set<T>(PhantomData<T>);
    pub type int = i128;
    pub type nat = u128;

    /// Phantom stub for `vstd::view::View` in case a generic bound mentions `View`.
    pub trait View {
        type V;
    }

    impl<T: ?Sized> View for T {
        type V = ();
    }
}

/// Phantom stub matching `spec/flat_spec_v.rs::PmRegionView` for import resolution.
pub struct PmRegionView;

/// Phantom stub matching `spec/flat_spec_v.rs::FlatKvState` for import resolution.
pub struct FlatKvState<K, V>(PhantomData<(K, V)>);

/// Import-resolution stubs for pure spec helpers in `spec/flat_spec_v.rs`.
pub fn aligned_word_matches() -> bool {
    true
}

pub fn can_result_from_crash() -> bool {
    true
}

pub fn differing_bytes_count() -> usize {
    0
}

/// Runtime counterpart of `spec/flat_spec_v.rs::PersistentMemoryRegion`, blanket-implemented
/// for every harness `PmRegion` (`VolatilePmMock`, `FileBackedPm`, `AdversarialPmRegion`).
pub trait PersistentMemoryRegion: Sized {
    fn len(&self) -> usize;

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, KvError>;

    fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), KvError>;

    fn flush(&mut self) -> Result<(), KvError>;
}

impl<T: PmRegion> PersistentMemoryRegion for T {
    #[inline]
    fn len(&self) -> usize {
        PmRegion::len(self)
    }

    #[inline]
    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, KvError> {
        PmRegion::read_bytes(self, offset, len)
    }

    #[inline]
    fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), KvError> {
        PmRegion::write_bytes(self, offset, data)
    }

    #[inline]
    fn flush(&mut self) -> Result<(), KvError> {
        PmRegion::flush(self)
    }
}

/// Runtime marker trait matching `spec/flat_spec_v.rs::FlatKvSpec<K, V>`.
pub trait FlatKvSpec<K, V> {}

/// Runtime counterpart of `spec/flat_spec_v.rs::FlatKvStore<PM, K, V>`.
pub trait FlatKvStore<PM: PersistentMemoryRegion, K, V>: Sized + FlatKvSpec<K, V> {
    fn space_needed(params: &SetupParams) -> usize;

    fn setup(pm: &mut PM, params: &SetupParams) -> Result<(), KvError>;

    fn start(pm: PM, kvstore_id: u128) -> Result<Self, KvError>;

    fn read_item(&self, key: &K) -> Result<V, KvError>;

    fn create_item(&mut self, key: K, val: V) -> Result<(), KvError>;

    fn update_item(&mut self, key: K, val: V) -> Result<(), KvError>;

    fn delete_item(&mut self, key: &K) -> Result<(), KvError>;

    fn tentatively_create(&mut self, key: K, val: V) -> Result<(), KvError>;

    fn tentatively_update(&mut self, key: K, val: V) -> Result<(), KvError>;

    fn commit(&mut self) -> Result<(), KvError>;

    fn abort(&mut self) -> Result<(), KvError>;

    fn into_pm(self) -> PM;
}
