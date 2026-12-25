//! Zero-dependency byte-slice views for `#[repr(C)]` plain-old-data GPU structs.

/// Safety: implementors must be `#[repr(C)]` (or primitive/array thereof) with no uninitialized padding bytes.
#[allow(dead_code)]
pub(crate) unsafe trait PodBytes: Copy + 'static {}

unsafe impl PodBytes for f32 {}
unsafe impl PodBytes for u32 {}
unsafe impl PodBytes for i32 {}
unsafe impl PodBytes for u16 {}
unsafe impl PodBytes for u8 {}
unsafe impl<T: PodBytes, const N: usize> PodBytes for [T; N] {}

#[allow(dead_code)]
pub(crate) fn as_bytes<T: PodBytes>(val: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }
}

#[allow(dead_code)]
pub(crate) fn slice_as_bytes<T: PodBytes>(slice: &[T]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(
            slice.as_ptr().cast::<u8>(),
            std::mem::size_of_val(slice),
        )
    }
}
